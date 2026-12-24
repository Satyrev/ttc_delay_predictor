"""Download monthly hourly weather CSVs from the ECCC bulk data service."""

import time
from collections.abc import Callable
from datetime import date

import requests

from ttcdelay.config import Config
from ttcdelay.http import DownloadError, download
from ttcdelay.ingest_ttc import IngestReport

WEATHER_URL = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"


def weather_params(station_id: int, year: int, month: int) -> dict:
    """Query parameters for one month of hourly data (``timeframe=1`` is hourly)."""
    return {
        "format": "csv",
        "stationID": station_id,
        "Year": year,
        "Month": month,
        "Day": 14,
        "timeframe": 1,
        "submit": "Download Data",
    }


def months_between(start: str, end: date) -> list[tuple[int, int]]:
    """(year, month) pairs from the ``"YYYY-MM"`` start through ``end``'s month, inclusive."""
    year, month = (int(part) for part in start.split("-"))
    months = []
    while (year, month) <= (end.year, end.month):
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def ingest_weather(
    session: requests.Session,
    cfg: Config,
    today: date,
    sleep: Callable[[float], None] = time.sleep,
) -> IngestReport:
    """Download each month's CSV into ``raw_dir/weather/<station_id>``.

    Existing files are skipped, except for today's month and the previous one, which are
    always fetched again because ECCC data can arrive late. Per-month failures are collected
    in ``report.failed``.
    """
    station_id = cfg.weather.station_id
    if station_id == 0:
        raise ValueError("set weather.station_id in config.toml (see the station inventory)")

    out_dir = cfg.raw_dir / "weather" / str(station_id)
    previous = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
    always_fetch = {(today.year, today.month), previous}

    report = IngestReport()
    requested = False
    for year, month in months_between(cfg.weather.start, today):
        label = f"{year}-{month:02d}"
        dest = out_dir / f"{label}.csv"
        if dest.exists() and (year, month) not in always_fetch:
            report.skipped.append(dest)
            continue
        if requested:
            sleep(cfg.weather.request_delay_seconds)
        requested = True
        try:
            download(
                session,
                WEATHER_URL,
                dest,
                expect="csv",
                params=weather_params(station_id, year, month),
            )
        except DownloadError as err:
            report.failed.append((f"weather {station_id} {label}", str(err)))
            continue
        report.downloaded.append(dest)
    return report
