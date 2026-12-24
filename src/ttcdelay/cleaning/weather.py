"""Hourly weather: monthly ECCC CSVs -> one table in Toronto wall-clock time."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from ttcdelay.cleaning.report import CleanReport
from ttcdelay.cleaning.schemas import WEATHER_SCHEMA

WEATHER_COLUMNS = {
    "Temp (°C)": "temp_c",
    "Dew Point Temp (°C)": "dew_point_c",
    "Rel Hum (%)": "rel_hum_pct",
    "Precip. Amount (mm)": "precip_mm",
    "Wind Spd (km/h)": "wind_kmh",
    "Visibility (km)": "visibility_km",
    "Stn Press (kPa)": "pressure_kpa",
    "Weather": "weather_text",
}
TIME_COLUMN = "Date/Time (LST)"
TEXT_COLUMNS = {"weather_text"}


def lst_to_local(lst: pd.Series) -> pd.Series:
    """Local Standard Time strings -> naive America/Toronto wall-clock time."""
    # "Etc/GMT+5" is UTC-5: POSIX zone names invert the sign.
    parsed = pd.to_datetime(lst, format="%Y-%m-%d %H:%M")
    return parsed.dt.tz_localize("Etc/GMT+5").dt.tz_convert("America/Toronto").dt.tz_localize(None)


def load_weather(
    weather_dir: Path,
    station_id: int,
    now: datetime | None = None,
    expected_start: datetime | None = None,
) -> tuple[pd.DataFrame, CleanReport]:
    """Load station weather.

    `now` is naive local wall-clock time (default: now). Missing hours are counted
    from `expected_start` (default: the first hour in the files) up to `now`, so a
    month that failed to download at either end is reported, not just gaps between
    files.
    """
    now = now or datetime.now()
    station_dir = Path(weather_dir) / str(station_id)
    files = sorted(station_dir.glob("*.csv")) if station_dir.is_dir() else []
    if not files:
        raise FileNotFoundError(f"no weather CSVs in {station_dir}")

    report = CleanReport()
    frames = [
        pd.read_csv(f, encoding="utf-8-sig", usecols=[TIME_COLUMN, *WEATHER_COLUMNS]) for f in files
    ]
    df = pd.concat(frames, ignore_index=True).rename(columns=WEATHER_COLUMNS)
    df = df.rename(columns={TIME_COLUMN: "ts_lst"})
    df["ts_lst"] = pd.to_datetime(df["ts_lst"], format="%Y-%m-%d %H:%M")
    for col in WEATHER_COLUMNS.values():
        if col not in TEXT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    df["ts_local"] = lst_to_local(df["ts_lst"].dt.strftime("%Y-%m-%d %H:%M"))

    # The current month's file lists future hours with empty values. `now` is
    # naive local wall-clock time, so compare against ts_local, not ts_lst.
    future = df["ts_local"] > pd.Timestamp(now)
    report.add("weather_future_rows_dropped", int(future.sum()))
    df = df[~future].sort_values("ts_lst", kind="stable").reset_index(drop=True)

    # Count gaps in LST before the DST dedupe, which drops real LST hours. The
    # range ends at `now` expressed in LST (same cutoff as the future filter) and
    # starts at `expected_start` when given, so leading/trailing gaps count too.
    now_lst = (
        pd.Timestamp(now)
        .tz_localize("America/Toronto", ambiguous=True, nonexistent="shift_forward")
        .tz_convert("Etc/GMT+5")
        .tz_localize(None)
        .floor("h")
    )
    if df.empty:
        raise ValueError(f"no weather rows at or before {now} in {station_dir}")
    start = df["ts_lst"].min()
    if expected_start is not None:
        start = min(start, pd.Timestamp(expected_start))
    expected = pd.date_range(start, now_lst, freq="h")
    missing = expected.difference(pd.DatetimeIndex(df["ts_lst"]))
    months = sorted({m.strftime("%Y-%m") for m in missing})
    report.add("weather_missing_hours", len(missing), months)

    dup = df.duplicated("ts_local", keep="first")
    report.add("weather_dst_duplicates_dropped", int(dup.sum()))
    df = df[~dup].sort_values("ts_local").reset_index(drop=True)

    df["date"] = df["ts_local"].dt.date
    df["hour"] = df["ts_local"].dt.hour.astype("int8")
    value_cols = list(WEATHER_COLUMNS.values())
    df = df[["ts_local", "ts_lst", "date", "hour", *value_cols]]
    for col in value_cols:
        report.add(f"weather_null_share_{col}", float(df[col].isna().mean()))
    report.add("weather_rows", len(df))

    return WEATHER_SCHEMA.validate(df), report
