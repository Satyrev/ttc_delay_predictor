from pathlib import Path

import pandas as pd

from ttcdelay.stations import load_inventory, toronto_hourly_candidates

FIXTURE = Path(__file__).parent / "fixtures" / "station_inventory_sample.csv"


def test_load_inventory_skips_preamble():
    inv = load_inventory(FIXTURE)
    assert len(inv) == 5
    assert pd.api.types.is_integer_dtype(inv["Station ID"])


def test_candidates_filters_province_name_and_coverage():
    c = toronto_hourly_candidates(load_inventory(FIXTURE), 2014, 2025)
    assert list(c["Name"]) == ["TORONTO FULLCOVERAGE"]
    assert list(c.columns) == [
        "Name",
        "Station ID",
        "Climate ID",
        "HLY First Year",
        "HLY Last Year",
    ]


def test_candidates_handles_missing_hourly_years():
    inv = load_inventory(FIXTURE)
    assert inv["HLY First Year"].isna().any()
    c = toronto_hourly_candidates(inv, 1900, 1900)
    assert "TORONTO NOHOURLY" not in list(c["Name"])
