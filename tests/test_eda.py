from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from ttcdelay.eda import (
    DIMENSIONS,
    LINE_LAST_DAY,
    base_rate_by_split,
    cause_counts,
    causes_by_year,
    connect,
    create_grid,
    rate_by,
    wilson_interval,
)

FREEZING = "below 0 °C"


def _make_con(weather: pd.DataFrame, delays: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.register("w_df", weather)
    con.register("d_df", delays)
    con.execute(
        "CREATE TABLE weather_hourly AS SELECT CAST(date AS DATE) AS date, "
        "CAST(hour AS INTEGER) AS hour, CAST(ts_local AS TIMESTAMP) AS ts_local, "
        "CAST(temp_c AS DOUBLE) AS temp_c, CAST(precip_mm AS DOUBLE) AS precip_mm FROM w_df"
    )
    con.execute(
        "CREATE TABLE delays AS SELECT CAST(incident_id AS VARCHAR) AS incident_id, "
        "CAST(line AS VARCHAR) AS line, CAST(date AS DATE) AS date, CAST(hour AS INTEGER) AS hour, "
        "CAST(min_delay AS INTEGER) AS min_delay, CAST(code_group AS VARCHAR) AS code_group "
        "FROM d_df"
    )
    return con


def _weather(rows):
    df = pd.DataFrame(rows, columns=["date", "hour", "temp_c", "precip_mm"])
    df["ts_local"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    return df


def _delays(rows):
    return pd.DataFrame(
        rows, columns=["incident_id", "line", "date", "hour", "min_delay", "code_group"]
    )


@pytest.fixture
def con():
    rows = []
    for day in ("2023-07-24", "2023-07-25"):
        for h in range(24):
            rows.append((day, h, 15.0, 0.0))
    over = {
        ("2023-07-24", 0): (-15.0, 0.5),
        ("2023-07-24", 1): (-5.0, 2.0),  # freezing and wet
        ("2023-07-24", 2): (5.0, 5.0),
        ("2023-07-24", 3): (25.0, 0.0),
        ("2023-07-24", 4): (35.0, 0.0),
        ("2023-07-24", 5): (None, 0.0),
    }
    rows = [(d, h, *over.get((d, h), (t, p))) for d, h, t, p in rows]
    delays = _delays(
        [
            ("1", "1", "2023-07-24", 8, 15, "security"),
            ("2", "1", "2023-07-24", 8, 12, "security"),  # same line-hour, counts once
            ("3", "2", "2023-07-24", 9, 9, "infrastructure"),  # short, not a hit
            ("10", "2", "2023-07-24", 10, 12, "security"),  # one incident, two lines
            ("10", "3", "2023-07-24", 10, 12, "security"),
            ("20", "4", "2023-07-24", 1, 3, "unknown"),
            ("30", "4", "2023-07-25", 12, 20, "infrastructure"),
        ]
    )
    c = _make_con(_weather(rows), delays)
    yield c
    c.close()


@pytest.fixture
def split_con():
    wx = []
    for d in ("2017-06-01", "2023-06-01", "2024-06-01", "2025-06-01"):
        for h in (8, 9):
            wx.append((d, h, 10.0, 0.0))
    delays = _delays(
        [
            ("a", "1", "2017-06-01", 8, 30, "security"),
            ("b", "1", "2023-06-01", 8, 7, "security"),
            ("c", "1", "2024-06-01", 8, 15, "infrastructure"),
            ("d", "1", "2025-06-01", 8, 25, "security"),
            ("e", "2", "2025-06-01", 9, 15, "security"),
        ]
    )
    c = _make_con(_weather(wx), delays)
    yield c
    c.close()


def test_rate_by_counts_hours_without_delays_as_zero(con):
    r = rate_by(con, ["line"]).set_index("line")
    assert r.loc["1", "line_hours"] == 48 and r.loc["1", "hits"] == 1
    assert r.loc["1", "rate"] == pytest.approx(1 / 48)
    assert 0 <= r.loc["1", "ci_low"] < r.loc["1", "rate"] < r.loc["1", "ci_high"]


def test_rate_by_ignores_short_delays(con):
    r = rate_by(con, ["line"]).set_index("line")
    assert r.loc["2", "hits"] == 1  # only the 12-min delay at 10:00, not the 9-min one


def test_rate_by_counts_a_line_hour_once(con):
    r = rate_by(con, ["line", "hour"]).set_index(["line", "hour"])
    assert r.loc[("1", 8), "hits"] == 1


def test_grid_stops_line_3_at_closure(con):
    assert LINE_LAST_DAY["3"] == date(2023, 7, 24)
    r = rate_by(con, ["line"]).set_index("line")
    assert r.loc["3", "line_hours"] == 24 and r.loc["1", "line_hours"] == 48


def test_create_grid_is_idempotent(con):
    create_grid(con)
    create_grid(con)
    assert con.execute("SELECT count(*) FROM line_hours").fetchone()[0] == 48 * 3 + 24


def test_rate_by_weekday_is_iso(con):
    r = rate_by(con, ["weekday"])
    assert list(r["weekday"]) == [1, 2]  # 2023-07-24 is a Monday


def test_rate_by_bins_ordered_and_null_excluded(con):
    r = rate_by(con, ["temp_bin"])
    cats = list(r["temp_bin"].cat.categories)
    assert cats == ["< -10", "-10 to 0", "0 to 10", "10 to 20", "20 to 30", "30+"]
    assert r["temp_bin"].cat.ordered
    assert list(r["temp_bin"]) == cats  # every bin hit, in label order
    # the NULL-temperature hour (x4 lines, minus line 3's second day) is in no bin
    assert r["line_hours"].sum() == (48 * 3 + 24) - 4
    p = rate_by(con, ["precip_bin"])
    assert list(p["precip_bin"].cat.categories) == ["0", "< 1", "1 to 4", "4+"]
    assert list(p["precip_bin"]) == ["0", "< 1", "1 to 4", "4+"]


def test_rate_by_where_filters(con):
    r = rate_by(con, ["line"], where="date >= DATE '2023-07-25'").set_index("line")
    assert r.loc["1", "line_hours"] == 24
    assert "3" not in r.index
    assert r.loc["4", "hits"] == 1


def test_rate_by_unknown_dimension_raises(con):
    with pytest.raises(ValueError, match="nope"):
        rate_by(con, ["nope"])


def test_rate_by_lines_filter(con):
    r = rate_by(con, ["line"], lines=("1", "2"))
    assert list(r["line"]) == ["1", "2"]
    t = rate_by(con, ["hour"], lines=("1", "2"))
    assert t["line_hours"].sum() == 96


def test_rate_by_freezing_and_wet(con):
    r = rate_by(con, ["freezing", "wet"]).set_index(["freezing", "wet"])
    assert (
        r.loc[(FREEZING, "wet"), "line_hours"] == 8
    )  # hours 0 and 1 on 2023-07-24, four lines each
    assert r["line_hours"].sum() == (48 * 3 + 24) - 4  # NULL temperature excluded


def test_cause_counts_use_distinct_incidents(con):
    c = cause_counts(con).set_index("code_group")
    assert c.loc["security", "incidents"] == 3  # incident 10 spans two lines, counts once
    assert c.loc["security", "incidents_all"] == 3
    assert c.loc["unknown", "incidents"] == 0 and c.loc["unknown", "incidents_all"] == 1
    assert c.loc["infrastructure", "share_significant"] == pytest.approx(1 / 2)
    assert list(cause_counts(con)["incidents"]) == sorted(c["incidents"], reverse=True)


def test_cause_counts_includes_unknown_when_absent(split_con):
    c = cause_counts(split_con).set_index("code_group")
    assert c.loc["unknown", "incidents"] == 0


def test_causes_by_year_folds_rest_into_other(split_con):
    r = causes_by_year(split_con, top=1)
    assert list(r.columns) == ["year", "cause", "incidents"]
    assert list(r["cause"].cat.categories) == ["security", "other causes"]
    assert r["cause"].cat.ordered
    assert len(r) == 8  # 4 years x 2 causes, zero-filled
    got = {(y, str(c)): n for y, c, n in r.itertuples(index=False)}
    assert got[(2017, "security")] == 1 and got[(2017, "other causes")] == 0
    assert got[(2023, "security")] == 0 and got[(2023, "other causes")] == 0
    assert got[(2024, "other causes")] == 1
    assert got[(2025, "security")] == 2


def test_causes_by_year_counts_distinct_incidents(con):
    r = causes_by_year(con, top=1)
    got = {str(c): n for c, n in zip(r["cause"], r["incidents"], strict=True)}
    assert got == {"security": 3, "other causes": 1}


def test_rate_by_split_dimension(split_con):
    r = rate_by(split_con, ["split"]).set_index("split")
    assert list(r.index) == ["train", "validate", "test"]  # 2017 excluded
    assert list(r.index.categories) == ["train", "validate", "test"]
    # train: 2 hours x 4 lines (line 3 still open on 2023-06-01); later years: 3 lines
    assert list(r["line_hours"]) == [8, 6, 6]
    assert list(r["hits"]) == [0, 1, 2]


def test_base_rate_by_split_thresholds(split_con):
    r = base_rate_by_split(split_con).set_index("split")
    assert list(r.index) == ["train", "validate", "test"]
    assert list(r.columns) == ["line_hours", "rate_5", "rate_10", "rate_20"]
    assert r.loc["train", "rate_5"] == pytest.approx(1 / 8)  # 7-min delay
    assert r.loc["train", "rate_10"] == 0
    assert r.loc["validate", "rate_10"] == pytest.approx(1 / 6)  # 15-min delay
    assert r.loc["validate", "rate_20"] == 0
    assert r.loc["test", "rate_20"] == pytest.approx(1 / 6)  # 25-min delay
    assert r.loc["test", "rate_10"] == pytest.approx(2 / 6)
    r2 = base_rate_by_split(split_con, thresholds=(15,))
    assert list(r2.columns) == ["split", "line_hours", "rate_15"]


def test_dimensions_mapping_has_expected_names():
    assert {
        "line", "hour", "weekday", "month", "year", "temp_bin", "precip_bin",
        "freezing", "wet", "split",
    } <= set(DIMENSIONS)  # fmt: skip


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(np.array([5]), np.array([100]))
    assert lo[0] == pytest.approx(0.0215, abs=1e-3) and hi[0] == pytest.approx(0.1118, abs=1e-3)
    lo0, hi0 = wilson_interval(0, 0)
    assert float(lo0) == 0.0 and float(hi0) == 0.0


def test_connect_missing_db_raises_with_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="ttc-clean"):
        connect(tmp_path / "missing.duckdb")


def test_connect_is_read_only(tmp_path):
    path = tmp_path / "x.duckdb"
    duckdb.connect(str(path)).close()
    c = connect(Path(path))
    with pytest.raises(duckdb.Error):
        c.execute("CREATE TABLE t(i INTEGER)")
    c.close()


def test_causes_by_year_never_ranks_other_or_unknown_as_top():
    delays = _delays(
        [
            ("a", "1", "2024-01-01", 8, 15, "other"),
            ("b", "1", "2024-01-01", 9, 15, "other"),
            ("c", "1", "2024-01-01", 10, 15, "unknown"),
            ("d", "2", "2024-01-01", 8, 15, "security"),
        ]
    )
    r = causes_by_year(_make_con(_weather([("2024-01-01", 8, 0.0, 0.0)]), delays), top=1)
    assert list(r["cause"].cat.categories) == ["security", "other causes"]
    assert dict(zip(r["cause"].astype(str), r["incidents"], strict=True)) == {
        "security": 1,
        "other causes": 3,
    }
