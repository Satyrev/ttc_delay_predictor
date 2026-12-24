import pandas as pd
import pytest

from ttcdelay.cleaning.stations import StationMatcher, _read_reference, clean_station_text


@pytest.mark.parametrize(
    "raw,clean",
    [
        ("BLOOR STATION", "BLOOR"),
        ("  kennedy bd station ", "KENNEDY"),
        ("YONGE BD STATION", "YONGE"),
        ("ST GEORGE (YUS) STATIO", "ST GEORGE"),
        ("BLOOR STATION TO ST. C", "BLOOR"),
        ("JANE TO ST GEORGE", "JANE"),
        ("ST. CLAIR STATION", "ST CLAIR"),
        ("BLOOR STATON", "BLOOR"),
        ("FINCH STN", "FINCH"),
    ],
)
def test_clean_station_text(raw, clean):
    assert clean_station_text(raw) == clean


def test_clean_station_text_nan_and_none():
    assert clean_station_text(float("nan")) == ""
    assert clean_station_text(None) == ""


@pytest.mark.parametrize(
    "raw,station",
    [
        ("BLOOR STATION", "BLOOR-YONGE"),
        ("YONGE BD STATION", "BLOOR-YONGE"),
        ("KENNEDY BD STATION", "KENNEDY"),
        ("VAUGHAN MC STATION", "VAUGHAN METROPOLITAN CENTRE"),
        ("FINCH STATION", "FINCH"),
        ("BLOOR SATION", "BLOOR-YONGE"),
        ("KIPLLING STATION", "KIPLING"),  # typo -> fuzzy
        ("YONGE SHP STATION", "SHEPPARD-YONGE"),
        ("YONGE SHEP STATION", "SHEPPARD-YONGE"),
        ("YONGE STATION", "BLOOR-YONGE"),
        ("EGLINTON WEST STATION", "CEDARVALE"),  # renamed
        ("DUNDAS STATION", "TMU"),  # renamed
    ],
)
def test_matcher_maps_variants(raw, station):
    assert StationMatcher.default().match(raw) == station


@pytest.mark.parametrize(
    "raw", [None, "", "250 BLOOR ST E", "BLOOR DANFORTH SUBWAY", "GREENWOOD YARD"]
)
def test_matcher_returns_none_for_non_stations(raw):
    assert StationMatcher.default().match(raw) is None


def test_reference_csvs_consistent():
    stations = _read_reference("stations.csv")
    aliases = _read_reference("station_aliases.csv")
    assert stations["station"].is_unique
    assert set(aliases["station"]) <= set(stations["station"])
    for lines in stations["lines"]:
        assert set(lines.split(";")) <= {"1", "2", "3", "4"}


def test_matcher_uses_given_frames():
    m = StationMatcher(
        pd.DataFrame({"station": ["AAAA"], "lines": ["1"]}),
        pd.DataFrame({"alias": ["BBBB"], "station": ["AAAA"]}),
    )
    assert m.match("BBBB STATION") == "AAAA"
    assert m.match("ZZZZ") is None
