"""Feature table for the TTC delay predictor: one row per line per in-service hour.

The table is the line x hour grid from ``grid.py`` with closed hours dropped. Each row gets
calendar and time features (this section), weather features, and delay-history features that
only look at the past, and ``hit`` (a delay of at least 10 minutes) as the target.

Calendar features follow the *service day*: the subway's day runs past midnight, so the
00:00 and 01:00 hours belong to the previous calendar date. Weekday, weekend, holiday and
rush-hour flags use ``service_date``; month and joins use the calendar ``date``.

History features also follow the service day, and only look at whole service days before the
row's own, minus a publication lag ``gap_days``: the TTC publishes delay data in batches, one to
two months late, so the live API can only compute features from history that old, and training
uses the same lag to avoid train/serve skew.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

import duckdb
import holidays
import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from ttcdelay.config import load_config
from ttcdelay.eda import connect
from ttcdelay.grid import (
    LINES,
    MAJOR_MINUTES,
    hits_outside_grid,
    is_service_hour,
    line_hours_sql,
)

RUSH_HOURS = frozenset({7, 8, 9, 16, 17, 18})
# ISO service weekday -> first hour of service (from the EDA).
FIRST_SERVICE_HOUR = {1: 5, 2: 5, 3: 5, 4: 5, 5: 5, 6: 6, 7: 8}
_AFTER_MIDNIGHT_HOURS = (0, 1)
WEATHER_COLUMNS = ("temp_c", "precip_mm", "rel_hum_pct", "pressure_kpa")
WEATHER_FFILL_HOURS = 3
HISTORY_WINDOWS = (7, 30, 90)
HISTORY_COLUMNS = (
    *(f"line_hour_rate_{n}d" for n in HISTORY_WINDOWS),
    *(f"line_rate_{n}d" for n in HISTORY_WINDOWS),
    "days_since_major",
)


def service_dates(date: pd.Series, hour: pd.Series) -> pd.Series:
    """Service day of each row: hours 0 and 1 belong to the previous calendar date."""
    shift = pd.to_timedelta(hour.isin(_AFTER_MIDNIGHT_HOURS).astype("int64"), unit="D")
    return date - shift


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with service-day, holiday, rush-hour and first-hour flags."""
    out = df.copy()
    sdate = service_dates(out["date"], out["hour"])
    out["service_date"] = sdate
    out["weekday"] = sdate.dt.isocalendar().day.astype("int64")
    out["month"] = out["date"].dt.month

    years = range(int(sdate.dt.year.min()) - 1, int(sdate.dt.year.max()) + 2)
    holiday_days = pd.DatetimeIndex(
        pd.to_datetime(list(holidays.country_holidays("CA", subdiv="ON", years=years)))
    )
    one_day = pd.Timedelta(days=1)
    is_holiday = sdate.isin(holiday_days)
    is_weekend = out["weekday"] >= 6
    hour = out["hour"]

    out["is_weekend"] = is_weekend.astype("int8")
    out["is_holiday"] = is_holiday.astype("int8")
    out["is_day_before_holiday"] = (sdate + one_day).isin(holiday_days).astype("int8")
    out["is_day_after_holiday"] = (sdate - one_day).isin(holiday_days).astype("int8")
    out["is_rush_hour"] = (hour.isin(RUSH_HOURS) & ~is_weekend & ~is_holiday).astype("int8")
    out["is_first_service_hour"] = (out["weekday"].map(FIRST_SERVICE_HOUR) == hour).astype("int8")
    return out


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with gap-filled weather and freezing / wet flags.

    Each weather column is forward-filled within its line, in (line, date, hour) order, for at
    most ``WEATHER_FFILL_HOURS`` consecutive rows; longer gaps stay NaN. Run this on the full
    grid, before closed hours are dropped, so the limit counts real hours. Rows keep the input's
    order. ``freezing`` (temp < 0), ``wet`` (precip > 0) and ``freezing_wet`` are 1.0 / 0.0, NaN
    where an input is NaN. The cut-offs match ``eda.DIMENSIONS``.
    """
    out = df.copy()
    ordered = out.reset_index(drop=True).sort_values(["line", "date", "hour"])
    filled = ordered.groupby("line")[list(WEATHER_COLUMNS)].ffill(limit=WEATHER_FFILL_HOURS)
    filled = filled.sort_index()
    for col in WEATHER_COLUMNS:
        out[col] = filled[col].to_numpy()

    def flag(cond: pd.Series, source: pd.Series) -> pd.Series:
        return cond.astype("float64").where(source.notna())

    out["freezing"] = flag(out["temp_c"] < 0, out["temp_c"])
    out["wet"] = flag(out["precip_mm"] > 0, out["precip_mm"])
    out["freezing_wet"] = out["freezing"] * out["wet"]
    return out


def _daily_by_key(history: pd.DataFrame, keys: list[str], calendar: pd.DatetimeIndex):
    """Daily hits, rows and worst delay per key: three (calendar day x key) frames, 0-filled."""
    daily = history.groupby([*keys, "service_date"]).agg(
        hits=("hit", "sum"), rows=("hit", "size"), max_delay=("max_delay", "max")
    )
    wide = daily.unstack(keys, fill_value=0).reindex(calendar, fill_value=0)
    return wide["hits"], wide["rows"], wide["max_delay"]


def _lookup(matrix: np.ndarray, day_pos: np.ndarray, key_pos: np.ndarray) -> np.ndarray:
    """``matrix[day_pos, key_pos]`` as float, NaN where either position is -1 (unknown)."""
    out = np.full(len(day_pos), np.nan)
    ok = (day_pos >= 0) & (key_pos >= 0)
    out[ok] = matrix[day_pos[ok], key_pos[ok]]
    return out


def history_data_end(history: pd.DataFrame) -> pd.Timestamp:
    """Default ``data_end``: the last complete service day (``service_date.max() - 1 day``)."""
    return history["service_date"].max() - pd.Timedelta(days=1)


def add_history_features(
    rows: pd.DataFrame,
    history: pd.DataFrame,
    gap_days: int = 0,
    data_end: date | None = None,
) -> pd.DataFrame:
    """Return a copy of ``rows`` with ``HISTORY_COLUMNS`` computed from ``history``.

    A row on service date ``s`` sees only ``history`` rows of its line with ``service_date`` in
    ``[s - gap_days - N, s - gap_days - 1]`` for an N-day window. Windows count calendar days;
    a rate is the mean ``hit`` over the history rows that exist in the window (NaN if none).
    ``days_since_major`` is ``s`` minus the latest service date up to the window end on which
    the line had a delay of at least ``MAJOR_MINUTES``. ``data_end`` (default: the last
    complete service day, ``history.service_date.max() - 1 day``) caps what is known: history
    after it is ignored, and a row whose window end passes it gets NaN in every history column.
    An explicit ``data_end`` after ``history_data_end(history)`` raises ``ValueError``: the last
    service date is incomplete (its 00:00-01:59 hours fall on the next calendar date).

    How: aggregate history to a dense (day x key) table, take N-day rolling sums, and read each
    row's value at its window-end day ``s - gap_days - 1``.
    """
    if gap_days < 0:
        raise ValueError(f"gap_days must be >= 0, got {gap_days}")
    last_complete = history_data_end(history)
    end = last_complete if data_end is None else pd.Timestamp(data_end)
    if end > last_complete:
        # Days past the complete history would count as 0-row days and shrink the windows.
        raise ValueError(
            f"data_end {end.date()} is after the last complete service day {last_complete.date()}"
        )
    known = history[history["service_date"] <= end]
    out = rows.copy()
    if known.empty:
        for col in HISTORY_COLUMNS:
            out[col] = np.nan
        return out

    calendar = pd.date_range(known["service_date"].min(), end, freq="D")
    window_end = rows["service_date"] - pd.Timedelta(days=gap_days + 1)
    # -1 (-> NaN) when the window ends before history starts or after data_end.
    day_pos = calendar.get_indexer(window_end)

    line_hits, line_rows, line_max = _daily_by_key(known, ["line"], calendar)
    lh_hits, lh_rows, _ = _daily_by_key(known, ["line", "hour"], calendar)
    line_pos = line_hits.columns.get_indexer(rows["line"])
    lh_pos = lh_hits.columns.get_indexer(pd.MultiIndex.from_arrays([rows["line"], rows["hour"]]))

    for prefix, hits, n_rows, key_pos in (
        ("line_hour_rate", lh_hits, lh_rows, lh_pos),
        ("line_rate", line_hits, line_rows, line_pos),
    ):
        for n in HISTORY_WINDOWS:
            h = hits.rolling(n, min_periods=1).sum().to_numpy(dtype="float64")
            r = n_rows.rolling(n, min_periods=1).sum().to_numpy(dtype="float64")
            rate = np.divide(h, r, out=np.full_like(h, np.nan), where=r > 0)
            out[f"{prefix}_{n}d"] = _lookup(rate, day_pos, key_pos)

    # Day index of each line's latest major delay up to and including each calendar day.
    major = line_max.to_numpy() >= MAJOR_MINUTES
    day_index = np.arange(len(calendar), dtype="float64")[:, None]
    last_major = pd.DataFrame(np.where(major, day_index, np.nan)).ffill().to_numpy()
    s_index = ((rows["service_date"] - calendar[0]) / pd.Timedelta(days=1)).to_numpy("float64")
    out["days_since_major"] = s_index - _lookup(last_major, day_pos, line_pos)
    return out


KEY_COLUMNS = ("line", "date", "hour", "ts_local", "service_date")
TARGET_COLUMNS = ("hit", "max_delay")
_CALENDAR_FLAGS = (
    "is_weekend",
    "is_holiday",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_rush_hour",
    "is_first_service_hour",
)
_WEATHER_FLAGS = ("freezing", "wet", "freezing_wet")
FEATURE_COLUMNS = (
    "line",
    "hour",
    "weekday",
    "month",
    *_CALENDAR_FLAGS,
    *WEATHER_COLUMNS,
    *_WEATHER_FLAGS,
    *HISTORY_COLUMNS,
)
OUTPUT_COLUMNS = (
    *KEY_COLUMNS,
    *(c for c in FEATURE_COLUMNS if c not in ("line", "hour")),
    *TARGET_COLUMNS,
)
SPLITS = (("train", 2018, 2023), ("validate", 2024, 2024), ("test", 2025, 9999))


def load_grid(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The full line-hour grid (closed hours included), sorted by (line, ts_local)."""
    df = con.execute(line_hours_sql(WEATHER_COLUMNS)).df()
    df["date"] = pd.to_datetime(df["date"])
    df["ts_local"] = pd.to_datetime(df["ts_local"])
    return df.sort_values(["line", "ts_local"], ignore_index=True)


def features_schema(gap_days: int) -> pa.DataFrameSchema:
    """Strict schema for the feature table, one column per ``OUTPUT_COLUMNS`` entry."""
    flag = pa.Column(checks=pa.Check.isin([0, 1]))
    rate = pa.Column(float, pa.Check.in_range(0, 1), nullable=True)
    columns: dict[str, pa.Column] = {
        "line": pa.Column(str, pa.Check.isin(LINES)),
        "date": pa.Column("datetime64[ns]"),
        "hour": pa.Column(checks=pa.Check.in_range(0, 23)),
        "ts_local": pa.Column("datetime64[ns]"),
        "service_date": pa.Column("datetime64[ns]"),
        "weekday": pa.Column(checks=pa.Check.in_range(1, 7)),
        "month": pa.Column(checks=pa.Check.in_range(1, 12)),
        **{c: flag for c in _CALENDAR_FLAGS},
        **{c: pa.Column(float, nullable=True) for c in WEATHER_COLUMNS},
        **{c: pa.Column(float, pa.Check.isin([0.0, 1.0]), nullable=True) for c in _WEATHER_FLAGS},
        **{c: rate for c in HISTORY_COLUMNS if c != "days_since_major"},
        "days_since_major": pa.Column(float, pa.Check.ge(gap_days + 1), nullable=True),
        "hit": flag,
        "max_delay": pa.Column(checks=pa.Check.ge(0)),
    }
    return pa.DataFrameSchema(
        columns,
        strict=True,
        unique=["line", "ts_local"],
        checks=pa.Check(
            lambda df: is_service_hour(df["date"], df["hour"]),
            error="closed-hour rows must be dropped",
        ),
    )


def build_features(con: duckdb.DuckDBPyConnection, gap_days: int = 0) -> pd.DataFrame:
    """Feature table: one row per line per in-service hour, validated. ``con`` stays open."""
    missed = hits_outside_grid(con)
    if missed > 0:
        raise ValueError(
            f"{missed} significant delay hour(s) fall outside the grid "
            "(weather_hourly lacks those hours)"
        )
    grid = add_weather_features(
        load_grid(con)
    )  # fill on the full grid: the limit counts real hours
    df = grid[is_service_hour(grid["date"], grid["hour"])].reset_index(drop=True)
    df = add_calendar_features(df)
    df = add_history_features(df, df, gap_days)
    df = df[list(OUTPUT_COLUMNS)]
    return features_schema(gap_days).validate(df, lazy=True)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to ``path`` via a temp file; ``date`` and ``service_date`` become DATE.

    Either date column may be absent (the serving history has only ``service_date``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    casts = [f"CAST({c} AS DATE) AS {c}" for c in ("date", "service_date") if c in df.columns]
    select = f"* REPLACE ({', '.join(casts)})" if casts else "*"
    con = duckdb.connect(":memory:")
    try:
        con.register("features", df)
        con.execute(f"COPY (SELECT {select} FROM features) TO '{tmp.as_posix()}' (FORMAT parquet)")
        con.close()
        try:
            os.replace(tmp, path)
        except OSError as exc:
            raise RuntimeError(
                f"cannot write {path}: is it open in a notebook or another program?"
            ) from exc
    except BaseException:
        try:
            con.close()
        except duckdb.Error:
            pass
        tmp.unlink(missing_ok=True)
        raise


def _base_rates(df: pd.DataFrame) -> list[str]:
    year = df["date"].dt.year
    lines = []
    for name, first, last in SPLITS:
        part = df.loc[year.between(first, last), "hit"]
        rate = f"{part.mean():.4f}" if len(part) else "n/a"
        lines.append(f"base rate {name}: {rate} ({len(part)} rows)")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttc-features", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--gap-days", type=int, default=0, help="history publication lag in days")
    parser.add_argument("--out", type=Path, default=None, help="output Parquet path")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        out = args.out
        if out is None:
            name = (
                f"features_gap{args.gap_days}d.parquet" if args.gap_days > 0 else "features.parquet"
            )
            out = cfg.db_path.parent / name
        con = connect(cfg.db_path)
        try:
            df = build_features(con, args.gap_days)
        finally:
            con.close()
        write_parquet(df, out)
    except SchemaErrors as exc:
        print("validation failed; first failure cases:")
        print(exc.failure_cases.head(20).to_string())
        return 1
    except (FileNotFoundError, RuntimeError, ValueError, duckdb.Error) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"rows: {len(df)}")
    print(f"columns: {len(df.columns)}")
    print(f"date range: {df['date'].min().date()} to {df['date'].max().date()}")
    for line in _base_rates(df):
        print(line)
    print(f"output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
