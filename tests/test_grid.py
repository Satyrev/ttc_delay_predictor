"""Tests for the shared line-hour grid module."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from ttcdelay.grid import hits_outside_grid, is_service_hour, line_hours_sql


def _make_con(
    weather_hours: list[tuple[str, int]], delays: list[tuple]
) -> duckdb.DuckDBPyConnection:
    w = pd.DataFrame(weather_hours, columns=["date", "hour"])
    w["ts_local"] = pd.to_datetime(w["date"]) + pd.to_timedelta(w["hour"], unit="h")
    w["temp_c"] = 10.0
    w["precip_mm"] = 0.0
    w["rel_hum_pct"] = 50.0
    w["pressure_kpa"] = 101.0
    d = pd.DataFrame(delays, columns=["incident_id", "line", "date", "hour", "min_delay"])
    d["code_group"] = "other"
    con = duckdb.connect(":memory:")
    con.register("w_df", w)
    con.register("d_df", d)
    con.execute(
        "CREATE TABLE weather_hourly AS SELECT CAST(date AS DATE) AS date, "
        "CAST(hour AS INTEGER) AS hour, CAST(ts_local AS TIMESTAMP) AS ts_local, "
        "CAST(temp_c AS DOUBLE) AS temp_c, CAST(precip_mm AS DOUBLE) AS precip_mm, "
        "CAST(rel_hum_pct AS DOUBLE) AS rel_hum_pct, "
        "CAST(pressure_kpa AS DOUBLE) AS pressure_kpa FROM w_df"
    )
    con.execute(
        "CREATE TABLE delays AS SELECT CAST(incident_id AS VARCHAR) AS incident_id, "
        "CAST(line AS VARCHAR) AS line, CAST(date AS DATE) AS date, CAST(hour AS INTEGER) AS hour, "
        "CAST(min_delay AS INTEGER) AS min_delay, CAST(code_group AS VARCHAR) AS code_group "
        "FROM d_df"
    )
    return con


def test_line_hours_sql_max_delay_and_hit():
    hours = [("2024-01-01", h) for h in (8, 9, 10)]
    delays = [
        ("a", "1", "2024-01-01", 8, 7),
        ("b", "1", "2024-01-01", 8, 12),
        ("c", "1", "2024-01-01", 9, 9),
    ]
    con = _make_con(hours, delays)
    df = con.execute(line_hours_sql()).df()
    assert list(df.columns) == [
        "line",
        "date",
        "hour",
        "ts_local",
        "temp_c",
        "precip_mm",
        "max_delay",
        "hit",
    ]
    got = df[df["line"] == "1"].set_index("hour")
    assert (got.loc[8, "max_delay"], got.loc[8, "hit"]) == (12, 1)
    assert (got.loc[9, "max_delay"], got.loc[9, "hit"]) == (9, 0)
    assert (got.loc[10, "max_delay"], got.loc[10, "hit"]) == (0, 0)


def test_line_hours_sql_rejects_unknown_weather_column():
    with pytest.raises(ValueError):
        line_hours_sql(("wind_kmh",))


def test_is_service_hour():
    def check(day: str, hours: list[int]) -> list[bool]:
        date = pd.Series(pd.to_datetime([day] * len(hours)))
        return is_service_hour(date, pd.Series(hours)).tolist()

    assert check("2024-12-23", [1, 2, 4, 5]) == [True, False, False, True]
    assert check("2024-12-22", [5, 6, 7]) == [False, False, True]
    assert check("2024-12-21", [5]) == [True]


def test_hits_outside_grid_counts_only_in_service_misses():
    hours = [("2024-01-01", h) for h in (9, 10)]
    delays = [
        ("a", "1", "2024-01-01", 8, 15),
        ("b", "1", "2024-01-01", 3, 15),
        ("c", "1", "2024-01-01", 9, 15),
    ]
    con = _make_con(hours, delays)
    assert hits_outside_grid(con) == 1
