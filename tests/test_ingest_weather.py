from dataclasses import replace
from datetime import date

import pytest
import responses
from responses import matchers

from ttcdelay.http import make_session
from ttcdelay.ingest_weather import (
    WEATHER_URL,
    ingest_weather,
    months_between,
    weather_params,
)

TODAY = date(2025, 2, 3)
CSV_BODY = "Longitude (x),Latitude (y)\n-79.4,43.7\n"
HTML_OUTAGE = "<html><body>The database is currently unavailable</body></html>"


@pytest.fixture
def cfg4(cfg):
    return replace(cfg, weather=replace(cfg.weather, start="2024-11"))


@pytest.fixture
def cfg_station_zero(cfg):
    return replace(cfg, weather=replace(cfg.weather, station_id=0))


def _month_dir(cfg):
    return cfg.raw_dir / "weather" / str(cfg.weather.station_id)


def _add(cfg, year, month, body=CSV_BODY):
    params = {k: str(v) for k, v in weather_params(cfg.weather.station_id, year, month).items()}
    responses.add(
        responses.GET,
        WEATHER_URL,
        body=body,
        content_type="text/csv" if body is CSV_BODY else "text/html",
        match=[matchers.query_param_matcher(params)],
    )


def _precreate(cfg, *months):
    d = _month_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    for m in months:
        (d / f"{m}.csv").write_text("old\n")


def _run(cfg, today=TODAY, sleeps=None):
    sleeps = [] if sleeps is None else sleeps
    return ingest_weather(make_session(), cfg, today, sleep=sleeps.append)


def test_months_between_inclusive():
    expected = [(2024, 11), (2024, 12), (2025, 1), (2025, 2)]
    assert months_between("2024-11", date(2025, 2, 3)) == expected


def test_weather_params_hourly():
    p = weather_params(12345, 2024, 1)
    assert p["timeframe"] == 1 and p["stationID"] == 12345 and p["format"] == "csv"


def test_ingest_weather_requires_station(cfg_station_zero):
    with pytest.raises(ValueError, match="station_id"):
        _run(cfg_station_zero)


@responses.activate
def test_ingest_weather_downloads_each_month(cfg4):
    for y, m in [(2024, 11), (2024, 12), (2025, 1), (2025, 2)]:
        _add(cfg4, y, m)
    sleeps = []
    report = _run(cfg4, sleeps=sleeps)
    assert len(report.downloaded) == 4 and not report.failed
    for name in ["2024-11", "2024-12", "2025-01", "2025-02"]:
        assert (_month_dir(cfg4) / f"{name}.csv").read_text() == CSV_BODY
    assert len(sleeps) == 3  # between requests only


@responses.activate
def test_ingest_weather_skips_complete_past_months(cfg4):
    _precreate(cfg4, "2024-11", "2024-12")
    _add(cfg4, 2025, 1)
    _add(cfg4, 2025, 2)
    sleeps = []
    report = _run(cfg4, sleeps=sleeps)
    assert len(report.downloaded) == 2 and len(report.skipped) == 2
    assert len(responses.calls) == 2
    assert len(sleeps) == 1


@responses.activate
def test_ingest_weather_always_refetches_current_month(cfg4):
    _precreate(cfg4, "2024-11", "2024-12", "2025-01", "2025-02")
    _add(cfg4, 2025, 1)
    _add(cfg4, 2025, 2)
    report = _run(cfg4)
    assert len(responses.calls) == 2
    assert len(report.skipped) == 2
    assert (_month_dir(cfg4) / "2025-02.csv").read_text() == CSV_BODY


@responses.activate
def test_ingest_weather_previous_month_across_year_boundary(cfg4):
    _precreate(cfg4, "2024-11", "2024-12", "2025-01")
    _add(cfg4, 2024, 12)
    _add(cfg4, 2025, 1)
    report = _run(cfg4, today=date(2025, 1, 10))
    assert len(responses.calls) == 2
    assert [p.stem for p in report.skipped] == ["2024-11"]


@responses.activate
def test_ingest_weather_continues_after_failed_month(cfg4):
    _add(cfg4, 2024, 11)
    _add(cfg4, 2024, 12, body=HTML_OUTAGE)
    _add(cfg4, 2025, 1)
    _add(cfg4, 2025, 2)
    report = _run(cfg4)
    assert len(report.failed) == 1 and "2024-12" in report.failed[0][0]
    assert len(report.downloaded) == 3
    assert not (_month_dir(cfg4) / "2024-12.csv").exists()
    assert (_month_dir(cfg4) / "2025-02.csv").exists()


def test_ingest_weather_start_after_today_is_empty(cfg):
    cfg = replace(cfg, weather=replace(cfg.weather, start="2030-01"))
    report = _run(cfg)
    assert not (report.downloaded or report.skipped or report.failed)
