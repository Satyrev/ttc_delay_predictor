import pandas as pd
import pytest

from ttcdelay.cleaning.delays import (
    _keys,
    _parse_ts,
    clean_delays,
    incident_id_from_key,
    incident_key,
)
from ttcdelay.cleaning.load_raw import RAW_COLUMNS
from ttcdelay.cleaning.stations import StationMatcher


@pytest.fixture(scope="module")
def matcher():
    return StationMatcher.default()


@pytest.fixture
def lookup():
    return pd.DataFrame(
        {
            "code": ["EUAC", "MUIS"],
            "description": ["AIR CONDITIONING", "INJURED CUSTOMER"],
            "source": ["xlsx_subway", "csv"],
        }
    )


def row(
    date="2025-01-01",
    time="10:00",
    day="Wednesday",
    station="KENNEDY STATION",
    code="EUAC",
    delay=5,
    gap=0,
    bound="E",
    line="BD",
    vehicle=1000,
    source="b.csv",
):
    return dict(
        zip(
            RAW_COLUMNS + ["source"],
            [date, time, day, station, code, delay, gap, bound, line, vehicle, source],
            strict=True,
        )
    )


def raw_of(*rows):
    return pd.DataFrame(list(rows))


def test_clean_delays_drops_out_of_range_timestamps_and_counts(lookup, matcher):
    raw = raw_of(
        row(), row(date="2205-01-01", day="Monday"), row(date="2004-01-01", day="Thursday")
    )
    out, rep = clean_delays(raw, lookup, matcher)
    assert len(out) == 1
    assert rep.counts["ts_out_of_range"] == 2
    assert "2205-01-01 10:00" in rep.examples["ts_out_of_range"]


def test_clean_delays_drops_out_of_range_minutes_and_counts(lookup, matcher):
    raw = raw_of(row(), row(time="11:00", delay=2000), row(time="12:00", gap=1500))
    out, rep = clean_delays(raw, lookup, matcher)
    assert len(out) == 1
    assert rep.counts["minutes_out_of_range"] == 2
    assert out["min_delay"].max() <= 1440


def test_clean_delays_drops_exact_duplicates_and_counts(lookup, matcher):
    out, rep = clean_delays(raw_of(row(), row()), lookup, matcher)
    assert len(out) == 1
    assert rep.counts["duplicates_dropped"] == 1


def test_clean_delays_drops_duplicate_across_xlsx_and_csv_sources(lookup, matcher):
    r = raw_of(row(date=pd.Timestamp("2025-01-01"), source="a.xlsx#S"), row(source="b.csv"))
    out, rep = clean_delays(r, lookup, matcher)
    assert len(out) == 1
    assert rep.counts["duplicates_dropped"] == 1
    assert out["source"].iloc[0] == "a.xlsx#S"


def test_incident_id_stable_across_runs_and_row_order(lookup, matcher):
    raw = raw_of(
        row(time="10:00"),
        row(time="11:00", line="YU"),
        row(time="12:00", code="MUIS"),
        row(time="13:00", delay=0),
    )
    extra = raw_of(
        row(date="2025-02-01", day="Saturday"),  # later than every old row
        row(date="2024-12-15", day="Sunday"),  # earlier: shifts every old row's rank
    )
    a, _ = clean_delays(raw, lookup, matcher)
    b, _ = clean_delays(raw.sample(frac=1, random_state=0), lookup, matcher)
    c, _ = clean_delays(pd.concat([raw, extra], ignore_index=True), lookup, matcher)
    key = ["ts", "line", "station_raw", "code"]
    assert a.set_index(key)["incident_id"].equals(
        b.set_index(key)["incident_id"].loc[a.set_index(key).index]
    )
    assert set(a["incident_id"]) <= set(c["incident_id"])
    assert len(c) == len(a) + 2
    old = c[c["incident_id"].isin(a["incident_id"])].set_index(key)["incident_id"]
    assert old.loc[a.set_index(key).index].equals(a.set_index(key)["incident_id"])


def test_incident_id_from_key_is_int64_and_deterministic():
    assert incident_id_from_key("x") == incident_id_from_key("x")
    assert -(2**63) <= incident_id_from_key("x") < 2**63
    assert incident_id_from_key("x") != incident_id_from_key("y")


def test_clean_delays_parses_ts_from_timestamp_and_string_dates(lookup, matcher):
    r = raw_of(
        row(date=pd.Timestamp("2025-01-01"), time="07:05", source="a.xlsx#S"),
        row(date="2025-01-02", time="23:59", day="Thursday"),
    )
    out, rep = clean_delays(r, lookup, matcher)
    assert list(out["ts"]) == [pd.Timestamp("2025-01-01 07:05"), pd.Timestamp("2025-01-02 23:59")]
    assert list(out["hour"]) == [7, 23]
    assert out["date"].iloc[0] == pd.Timestamp("2025-01-01").date()
    assert rep.counts["unparseable_timestamp"] == 0


def test_clean_delays_drops_unparseable_timestamp(lookup, matcher):
    out, rep = clean_delays(raw_of(row(), row(time="xx:yy", code="MUIS")), lookup, matcher)
    assert len(out) == 1
    assert rep.counts["unparseable_timestamp"] == 1


def test_clean_delays_explodes_multi_line(lookup, matcher):
    out, rep = clean_delays(raw_of(row(line="YU/BD")), lookup, matcher)
    assert sorted(out["line"]) == ["1", "2"]
    assert out["incident_id"].nunique() == 1
    assert out["multi_line"].all()
    assert rep.counts["multi_line_incidents"] == 1


def test_clean_delays_drops_unmappable_line_and_counts(lookup, matcher):
    out, rep = clean_delays(raw_of(row(line="29 DUFFERIN"), row(time="11:00")), lookup, matcher)
    assert len(out) == 1
    assert rep.counts["unmappable_line"] == 1
    assert "29 DUFFERIN" in rep.examples["unmappable_line"]


def test_clean_delays_keeps_zero_minute_rows(lookup, matcher):
    out, rep = clean_delays(raw_of(row(delay=0), row(time="11:00", delay=600)), lookup, matcher)
    assert len(out) == 2
    assert rep.counts["zero_minute_rows"] == 1
    assert rep.counts["share_zero_minute"] == 0.5
    assert rep.counts["min_delay_ge_500"] == 1


def test_clean_delays_code_not_in_lookup_gets_prefix_group(lookup, matcher):
    out, rep = clean_delays(
        raw_of(row(code="SUL"), row(time="11:00", code="EUAC")), lookup, matcher
    )
    sul = out[out["code"] == "SUL"].iloc[0]
    assert sul["code_group"] == "security"
    assert not sul["code_in_lookup"]
    assert pd.isna(sul["code_description"])
    assert rep.counts["code_not_in_lookup_rows"] == 1
    assert rep.counts["code_not_in_lookup_distinct"] == 1
    ok = out[out["code"] == "EUAC"].iloc[0]
    assert ok["code_in_lookup"] and ok["code_description"] == "AIR CONDITIONING"


def test_clean_delays_missing_code_is_unknown_and_not_in_lookup(lookup, matcher):
    out, _ = clean_delays(raw_of(row(code=None)), lookup, matcher)
    assert pd.isna(out["code"].iloc[0])
    assert out["code_group"].iloc[0] == "unknown"
    assert not out["code_in_lookup"].iloc[0]


def test_clean_delays_invalid_bound_and_zero_vehicle_become_null(lookup, matcher):
    out, rep = clean_delays(raw_of(row(bound="Y", vehicle=0)), lookup, matcher)
    assert pd.isna(out["bound"].iloc[0])
    assert pd.isna(out["vehicle"].iloc[0])
    assert rep.counts["bound_invalid"] == 1


def test_clean_delays_day_mismatch_counted_not_dropped(lookup, matcher):
    out, rep = clean_delays(raw_of(row(day="Monday")), lookup, matcher)
    assert len(out) == 1
    assert rep.counts["day_mismatch"] == 1


def test_clean_delays_drops_srt_after_closure(lookup, matcher):
    r = raw_of(
        row(date="2025-03-01", day="Saturday", line="SRT"),
        row(date="2023-07-01", day="Saturday", line="SRT"),
    )
    out, rep = clean_delays(r, lookup, matcher)
    assert list(out["line"]) == ["3"]
    assert out["ts"].iloc[0].year == 2023
    assert rep.counts["line3_after_closure"] == 1


def test_clean_delays_output_columns_sorted_and_reported(lookup, matcher):
    out, rep = clean_delays(
        raw_of(row(time="12:00"), row(time="09:00", code="MUIS")), lookup, matcher
    )
    assert out["ts"].is_monotonic_increasing
    assert list(out.index) == [0, 1]
    assert rep.counts["raw_rows"] == 2 and rep.counts["delays_rows"] == 2


KEY_LITERAL = "2025-01-01 10:00|KENNEDY STATION|EUAC|E|BD|5|0|1000"


def test_incident_id_pinned_to_literal():
    assert incident_id_from_key(KEY_LITERAL) == 6380185756665246488


def test_clean_delays_uses_pinned_key_format(lookup, matcher):
    out, _ = clean_delays(raw_of(row()), lookup, matcher)
    assert out["incident_id"].iloc[0] == incident_id_from_key(KEY_LITERAL)


def test_vectorised_keys_match_incident_key():
    df = raw_of(
        row(),
        row(station=None, code=None, bound=None, vehicle=None, time="11:00"),
        row(vehicle=1000.0, station=" kennedy station ", code="euac ", time="12:00"),
        row(line=None, delay=7, gap=3, time="13:00"),
    )
    df["ts"] = _parse_ts(df)
    assert list(_keys(df)) == list(df.apply(incident_key, axis=1))
    assert _keys(df).iloc[0] == KEY_LITERAL
