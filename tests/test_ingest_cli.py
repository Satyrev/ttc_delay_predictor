from pathlib import Path

import pytest

from ttcdelay import ingest
from ttcdelay.http import DownloadError
from ttcdelay.ingest_ttc import IngestReport


@pytest.fixture
def calls(monkeypatch):
    log = []

    def fake_ttc(session, cfg):
        log.append("ttc")
        return IngestReport(downloaded=[Path("a.xlsx")], skipped=[Path("b.xlsx")])

    def fake_weather(session, cfg, today):
        log.append("weather")
        return IngestReport(downloaded=[Path("2026-12.csv")])

    monkeypatch.setattr(ingest, "ingest_ttc", fake_ttc)
    monkeypatch.setattr(ingest, "ingest_weather", fake_weather)
    return log


def test_main_runs_both_and_returns_0(tmp_config, calls, capsys):
    assert ingest.main(["--config", str(tmp_config)]) == 0
    out = capsys.readouterr().out
    assert calls == ["ttc", "weather"]
    assert "ttc: 1 downloaded, 1 skipped, 0 failed" in out
    assert "weather: 1 downloaded, 0 skipped, 0 failed" in out


def test_main_only_ttc(tmp_config, calls):
    assert ingest.main(["--config", str(tmp_config), "--only", "ttc"]) == 0
    assert calls == ["ttc"]


def test_main_returns_1_when_any_failure(tmp_config, calls, monkeypatch, capsys):
    monkeypatch.setattr(
        ingest,
        "ingest_weather",
        lambda session, cfg, today: IngestReport(failed=[("2020-03", "HTML page")]),
    )
    assert ingest.main(["--config", str(tmp_config)]) == 1
    out = capsys.readouterr().out
    assert "weather: 0 downloaded, 0 skipped, 1 failed" in out
    assert "FAILED 2020-03: HTML page" in out


def test_main_returns_1_when_station_unset(tmp_config, calls, monkeypatch, capsys):
    def no_station(session, cfg, today):
        raise ValueError("set weather.station_id in config.toml")

    monkeypatch.setattr(ingest, "ingest_weather", no_station)
    assert ingest.main(["--config", str(tmp_config)]) == 1
    assert calls == ["ttc"]
    assert "set weather.station_id" in capsys.readouterr().out


def test_main_returns_1_when_ttc_listing_fails_but_weather_runs(
    tmp_config, calls, monkeypatch, capsys
):
    def broken(session, cfg):
        raise DownloadError("CKAN down")

    monkeypatch.setattr(ingest, "ingest_ttc", broken)
    assert ingest.main(["--config", str(tmp_config)]) == 1
    assert calls == ["weather"]
    assert "FAILED ttc: CKAN down" in capsys.readouterr().out
