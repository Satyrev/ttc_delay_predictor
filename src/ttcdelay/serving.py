"""Serving snapshot and request rows: the training/serving boundary of the API.

``ttc-export-serving`` copies a promoted model bundle to ``serving/model.joblib`` and writes
the slim delay history it needs to ``serving/history.parquet``. Both files are committed, so
CI and the Docker image can serve without the git-ignored ``data/`` and ``models/``.

``build_request_rows`` turns one request (line, local time, optional weather) into exactly the
feature row the model was trained on, by running the same ``features`` functions the feature
table was built with. It refuses (``NotServable``) any request it can't honestly answer: a
closed hour, an unserved line, a service date outside the history window, or missing history.

This module is imported by the API, so it must not import LightGBM or MLflow.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import joblib
import numpy as np
import pandas as pd

from ttcdelay.features import (
    FEATURE_COLUMNS,
    HISTORY_COLUMNS,
    HISTORY_WINDOWS,
    WEATHER_COLUMNS,
    add_calendar_features,
    add_history_features,
    add_weather_features,
    history_data_end,
    service_dates,
    write_parquet,
)
from ttcdelay.grid import is_service_hour

# Days of history kept before the longest window, so each line's latest >= 30-minute delay
# stays in range and ``days_since_major`` is known.
MAJOR_MARGIN_DAYS = 235
HISTORY_COLUMNS_SLIM = ("line", "hour", "service_date", "hit", "max_delay")
WEATHER_INPUTS = WEATHER_COLUMNS
TORONTO = ZoneInfo("America/Toronto")
MODEL_FILE = "model.joblib"
HISTORY_FILE = "history.parquet"
_LONGEST_WINDOW = max(HISTORY_WINDOWS)


class NotServable(ValueError):
    """A request the snapshot can't answer. ``reason``: closed, line, window or history."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def servable_until(bundle: dict) -> date:
    """Last service date whose history window ends on or before the bundle's ``data_end``."""
    return date.fromisoformat(bundle["data_end"]) + timedelta(days=bundle["gap_days"] + 1)


def servable_from(bundle: dict, history: pd.DataFrame) -> date:
    """First service date whose longest window starts inside the slim history."""
    start = history["service_date"].min()
    return (start + pd.Timedelta(days=bundle["gap_days"] + _LONGEST_WINDOW)).date()


def _slim_history(features: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    data_end = pd.Timestamp(bundle["data_end"])
    days = bundle["gap_days"] + _LONGEST_WINDOW + MAJOR_MARGIN_DAYS
    cutoff = data_end - pd.Timedelta(days=days)
    line = features["line"].astype(str)
    keep = (
        line.isin(bundle["lines"])
        & (features["service_date"] >= cutoff)
        & is_service_hour(features["date"], features["hour"])
    )
    slim = features.loc[keep, list(HISTORY_COLUMNS_SLIM)].copy()
    slim["line"] = slim["line"].astype(str)
    slim["hour"] = slim["hour"].astype("int64")
    return slim.sort_values(["line", "service_date", "hour"], ignore_index=True)


def _copy_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _refuse_unservable_model(bundle: dict) -> None:
    """The image installs only the ``serve`` extra, so the model may not need LightGBM."""
    model = bundle["model"]
    steps = [step for _, step in getattr(model, "steps", [])] or [model]
    for step in steps:
        if type(step).__module__.startswith("lightgbm"):
            raise ValueError(
                f"{type(step).__name__} needs lightgbm, which the serve extra does not install; "
                "refusing to export a model the API image cannot load"
            )


def export_serving(bundle_path: Path, features_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """Write ``out_dir/model.joblib`` and ``out_dir/history.parquet`` for a promoted bundle.

    Refuses (``ValueError``) a bundle whose validate ``diff_low`` is not above 0 (it did not
    beat the baseline), a model that needs LightGBM (not in the serve extra), and a feature
    table whose last complete service day is not the
    bundle's ``data_end`` (the wrong table, or a refreshed one the model was not trained on).
    """
    bundle_path, out_dir = Path(bundle_path), Path(out_dir)
    bundle = joblib.load(bundle_path)
    diff_low = bundle["metrics"]["validate"]["diff_low"]
    if not diff_low > 0:
        raise ValueError(
            f"{bundle['model_name']} (gap {bundle['gap_days']} days) does not beat the baseline "
            f"on validate PR-AUC (diff_low {diff_low:.4f} <= 0); refusing to serve it"
        )
    _refuse_unservable_model(bundle)
    features = duckdb.read_parquet(str(features_path)).df()
    history = _slim_history(features, bundle)
    if history.empty or history_data_end(history).date().isoformat() != bundle["data_end"]:
        found = "none" if history.empty else history_data_end(history).date().isoformat()
        raise ValueError(
            f"{features_path} ends with data_end {found}, but the bundle has data_end "
            f"{bundle['data_end']}; export the table the model was trained on"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path, history_path = out_dir / MODEL_FILE, out_dir / HISTORY_FILE
    write_parquet(history, history_path)
    _copy_atomic(bundle_path, model_path)
    return model_path, history_path


def load_serving(serving_dir: Path) -> tuple[dict, pd.DataFrame]:
    """The serving bundle and slim history (``service_date`` as datetime64[ns])."""
    serving_dir = Path(serving_dir)
    for name in (MODEL_FILE, HISTORY_FILE):
        if not (serving_dir / name).exists():
            raise FileNotFoundError(f"{serving_dir / name} not found - run ttc-export-serving")
    bundle = joblib.load(serving_dir / MODEL_FILE)
    history = duckdb.read_parquet(str(serving_dir / HISTORY_FILE)).df()
    history["line"] = history["line"].astype(str)
    history["hour"] = history["hour"].astype("int64")
    history["service_date"] = history["service_date"].astype("datetime64[ns]")
    return bundle, history[list(HISTORY_COLUMNS_SLIM)]


def _local_hour(when: datetime) -> pd.Timestamp:
    """Toronto wall-clock hour of ``when``: aware values are converted, then floored."""
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TORONTO).tz_localize(None)
    return ts.floor("h").as_unit("ns")


def _line_message(line: str, lines: list[str]) -> str:
    if line == "3":
        return "line 3 closed in 2023"
    return f"line {line} is not served; served lines: {', '.join(lines)}"


def _check_inputs(line: str, weather: dict | None, bundle: dict) -> tuple[str, dict]:
    weather = dict(weather or {})
    unknown = sorted(set(weather) - set(WEATHER_INPUTS))
    if unknown:
        raise ValueError(f"unknown weather input(s) {unknown}; choose from {list(WEATHER_INPUTS)}")
    line = str(line)
    if line not in bundle["lines"]:
        raise NotServable("line", _line_message(line, list(bundle["lines"])))
    return line, weather


def _window_error(service_date: date, first: date, last: date) -> NotServable | None:
    if first <= service_date <= last:
        return None
    return NotServable(
        "window",
        f"service date {service_date} is outside the servable range "
        f"{first.isoformat()} to {last.isoformat()}",
    )


def _stamp(day: pd.Timestamp, hour: int) -> str:
    return f"{day:%Y-%m-%d} {hour:02d}:00"


def _history_error(line: str, day: pd.Timestamp, hour: int) -> NotServable:
    stamp = _stamp(day, hour)
    return NotServable("history", f"delay history is unavailable for line {line} at {stamp}")


def _feature_rows(
    line: str,
    day: pd.Series,
    hour: pd.Series,
    weather: dict[str, float | None],
    bundle: dict,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Feature rows for (``day``, ``hour``) pairs of one line, in one pass of each function.

    Calendar features, weather (the same value on every row, NaN where omitted) with its
    freezing / wet flags, then history features with the bundle's lag and ``data_end``.
    """
    rows = add_calendar_features(pd.DataFrame({"line": line, "date": day, "hour": hour}))
    for col in WEATHER_COLUMNS:
        value = weather.get(col)
        rows[col] = np.nan if value is None else float(value)
    rows = add_weather_features(rows)
    rows = add_history_features(
        rows,
        history,
        gap_days=bundle["gap_days"],
        data_end=date.fromisoformat(bundle["data_end"]),
    )
    return rows[[*FEATURE_COLUMNS, "date", "service_date"]]


def build_request_rows(
    line: str,
    when: datetime,
    weather: dict[str, float | None],
    bundle: dict,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """One feature row for ``line`` at local time ``when``, or ``NotServable``.

    The row is built like the feature table: service date, calendar features, weather (NaN
    where omitted) with its freezing / wet flags, then history features with the bundle's lag
    and ``data_end``. Columns: ``FEATURE_COLUMNS``, ``date`` and ``service_date``.
    """
    line, weather = _check_inputs(line, weather, bundle)
    ts = _local_hour(when)
    day = pd.Series([ts.normalize()])
    hour = pd.Series([ts.hour], dtype="int64")
    if not is_service_hour(day, hour).iloc[0]:
        raise NotServable("closed", f"the subway is closed at {_stamp(day.iloc[0], ts.hour)}")

    service_date = service_dates(day, hour).iloc[0].date()
    error = _window_error(service_date, servable_from(bundle, history), servable_until(bundle))
    if error is not None:
        raise error

    rows = _feature_rows(line, day, hour, weather, bundle, history)
    if rows[list(HISTORY_COLUMNS)].isna().any(axis=None):
        raise _history_error(line, day.iloc[0], ts.hour)
    return rows


def build_day_rows(
    line: str,
    day: date,
    weather: dict[str, float | None],
    bundle: dict,
    history: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Feature rows for every servable in-service hour of calendar ``day``, built at once.

    Returns the rows (hour order, index 0..n-1, the columns and dtypes of
    ``build_request_rows``; join back on ``hour``) and ``{hour: reason}`` for every other hour
    of 0-23: ``"closed"``, or ``"unavailable: <message>"`` with the message
    ``build_request_rows`` would refuse that hour with (window or history). Each row equals
    ``build_request_rows`` for its hour. Raises ``NotServable`` for an unserved line ("line"),
    and when no hour is servable: "window" if no hour's service date is in the window, else
    "history".
    """
    line, weather = _check_inputs(line, weather, bundle)
    stamp = pd.Timestamp(day).as_unit("ns").normalize()
    hours = pd.Series(range(24), dtype="int64")
    days = pd.Series([stamp] * 24, dtype="datetime64[ns]")
    first, last = servable_from(bundle, history), servable_until(bundle)

    reasons: dict[int, str] = {}
    window_errors: list[NotServable] = []
    open_hours = is_service_hour(days, hours).to_numpy()
    for hour, is_open, sdate in zip(hours, open_hours, service_dates(days, hours), strict=True):
        if not is_open:
            reasons[int(hour)] = "closed"
        elif (error := _window_error(sdate.date(), first, last)) is not None:
            reasons[int(hour)] = f"unavailable: {error}"
            window_errors.append(error)
    keep = ~hours.isin(list(reasons))
    if not keep.any():
        raise window_errors[-1]

    rows = _feature_rows(line, days[keep], hours[keep], weather, bundle, history)
    rows = rows.reset_index(drop=True)
    missing = rows[list(HISTORY_COLUMNS)].isna().any(axis=1).to_numpy()
    for hour in rows.loc[missing, "hour"]:
        reasons[int(hour)] = f"unavailable: {_history_error(line, stamp, int(hour))}"
    if missing.all():
        if window_errors:
            raise window_errors[-1]
        raise _history_error(line, stamp, int(rows["hour"].iloc[0]))
    return rows[~missing].reset_index(drop=True), dict(sorted(reasons.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttc-export-serving", description=__doc__)
    parser.add_argument("--gap-days", type=int, required=True, help="lag of the served model")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("serving"))
    args = parser.parse_args(argv)

    # Same naming as ttc-features / ttc-train (ttcdelay.train imports LightGBM, so not here).
    name = f"features_gap{args.gap_days}d.parquet" if args.gap_days > 0 else "features.parquet"
    features = args.data_dir / name
    bundle_path = args.models_dir / f"model_gap{args.gap_days}d.joblib"
    for path, step in ((bundle_path, "ttc-train"), (features, "ttc-features")):
        if not path.exists():
            print(f"ERROR: {path} not found - run {step} --gap-days {args.gap_days} first")
            return 1
    try:
        model_path, history_path = export_serving(bundle_path, features, args.out)
    except (ValueError, KeyError, duckdb.Error) as exc:
        print(f"ERROR: {exc}")
        return 1

    bundle, history = load_serving(args.out)
    first, last = servable_from(bundle, history), servable_until(bundle)
    size_kb = history_path.stat().st_size / 1024
    print(f"model: {model_path} ({bundle['model_name']}, gap {bundle['gap_days']} days)")
    print(
        f"history: {history_path} ({len(history)} rows, {size_kb:.0f} KB, "
        f"{history['service_date'].min().date()}..{history['service_date'].max().date()})"
    )
    print(f"data_end {bundle['data_end']}")
    print(f"servable_from {first.isoformat()}")
    print(f"servable_until {last.isoformat()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
