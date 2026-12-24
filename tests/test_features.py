from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from ttcdelay.features import (
    FEATURE_COLUMNS,
    HISTORY_COLUMNS,
    KEY_COLUMNS,
    TARGET_COLUMNS,
    add_calendar_features,
    add_history_features,
    add_weather_features,
    build_features,
    history_data_end,
    main,
    service_dates,
    write_parquet,
)


def _rows(pairs):
    return pd.DataFrame(
        {
            "line": "1",
            "date": pd.to_datetime([d for d, _ in pairs]),
            "hour": [h for _, h in pairs],
        }
    )


def _one(date, hour):
    return add_calendar_features(_rows([(date, hour)])).iloc[0]


def test_after_midnight_belongs_to_previous_service_day():
    out = _one("2024-12-26", 0)
    assert out["service_date"] == pd.Timestamp("2024-12-25")
    assert out["weekday"] == 3
    assert out["is_holiday"] == 1
    mon = _one("2024-12-23", 0)
    assert mon["weekday"] == 7
    assert mon["is_weekend"] == 1


def test_holiday_flags():
    eve = _one("2024-12-24", 8)
    assert eve["is_day_before_holiday"] == 1
    assert eve["is_holiday"] == 0
    assert _one("2024-12-27", 8)["is_day_after_holiday"] == 1
    assert _one("2024-02-19", 8)["is_holiday"] == 1
    assert _one("2024-03-29", 8)["is_holiday"] == 1
    plain = _one("2024-03-05", 8)
    assert plain[["is_holiday", "is_day_before_holiday", "is_day_after_holiday"]].sum() == 0


def test_rush_hour_only_on_working_days():
    assert _one("2024-12-24", 8)["is_rush_hour"] == 1
    assert _one("2024-12-24", 12)["is_rush_hour"] == 0
    assert _one("2024-12-25", 8)["is_rush_hour"] == 0
    assert _one("2024-12-21", 17)["is_rush_hour"] == 0


def test_first_service_hour_by_day_type():
    assert _one("2024-12-23", 5)["is_first_service_hour"] == 1
    assert _one("2024-12-23", 6)["is_first_service_hour"] == 0
    assert _one("2024-12-21", 6)["is_first_service_hour"] == 1
    assert _one("2024-12-22", 8)["is_first_service_hour"] == 1
    assert _one("2024-12-22", 7)["is_first_service_hour"] == 0


def test_returns_copy_with_int8_flags():
    df = _rows([("2024-12-23", 5)])
    out = add_calendar_features(df)
    assert "service_date" not in df.columns
    assert out["is_weekend"].dtype == "int8"


def _weather(line_temps):
    frames = []
    for line, temps in line_temps.items():
        n = len(temps)
        frames.append(
            pd.DataFrame(
                {
                    "line": line,
                    "date": pd.Timestamp("2024-03-05"),
                    "hour": range(8, 8 + n),
                    "temp_c": temps,
                    "precip_mm": 0.0,
                    "rel_hum_pct": 50.0,
                    "pressure_kpa": 101.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_weather_ffill_is_limited_and_per_line():
    nan = np.nan
    df = _weather({"1": [1, nan, nan, nan, nan, 5.0], "2": [nan, 2.0]})
    out = add_weather_features(df)
    line1 = out[out["line"] == "1"]["temp_c"].tolist()
    assert line1[:4] == [1, 1, 1, 1]
    assert np.isnan(line1[4])
    assert line1[5] == 5.0
    assert np.isnan(out[out["line"] == "2"]["temp_c"].iloc[0])
    assert df["temp_c"].isna().sum() == 5  # input untouched


def test_weather_ffill_ignores_input_order():
    nan = np.nan
    df = _weather({"1": [1.0, nan, 3.0], "2": [9.0, nan]})
    shuffled = df.iloc[[4, 1, 0, 3, 2]]
    out = add_weather_features(shuffled)
    assert out.index.tolist() == shuffled.index.tolist()
    assert out.loc[1, "temp_c"] == 1.0
    assert out.loc[4, "temp_c"] == 9.0


def test_freezing_wet_interaction():
    df = _weather({"1": [np.nan, -1.0, -1.0, 0.0]})
    df["precip_mm"] = [1.0, 0.2, 0.0, 1.0]
    out = add_weather_features(df)
    assert out["freezing_wet"].tolist()[1:] == [1.0, 0.0, 0.0]
    assert out["freezing"].iloc[3] == 0.0
    assert out["wet"].iloc[3] == 1.0
    assert np.isnan(out["freezing_wet"].iloc[0])
    assert out["freezing_wet"].dtype == "float64"


SERVICE_HOURS = (0, 1, *range(5, 24))


def _grid(days, hours, lines=("1",), hits=None):
    """In-service frame over ``days`` x ``hours`` x ``lines``.

    ``hits`` maps ``(line, date_str, hour)`` to ``max_delay``; every other row has 0.
    """
    index = pd.MultiIndex.from_product(
        [list(lines), pd.to_datetime(list(days)), list(hours)], names=["line", "date", "hour"]
    )
    df = index.to_frame(index=False)
    df["service_date"] = service_dates(df["date"], df["hour"])
    df["max_delay"] = 0
    for (line, day, hour), minutes in (hits or {}).items():
        at = (df["line"] == line) & (df["date"] == pd.Timestamp(day)) & (df["hour"] == hour)
        assert at.sum() == 1
        df.loc[at, "max_delay"] = minutes
    df["hit"] = (df["max_delay"] >= 10).astype("int64")
    return df


def _days(start, end):
    return pd.date_range(start, end, freq="D")


def _at(out, day, hour, line="1"):
    at = (out["line"] == line) & (out["date"] == pd.Timestamp(day)) & (out["hour"] == hour)
    assert at.sum() == 1
    return out[at].iloc[0]


def _ten_days(lines=("1",)):
    hits = {("1", "2024-01-01", 8): 12, ("1", "2024-01-02", 8): 12}
    return _grid(_days("2024-01-01", "2024-01-10"), (8, 9), lines=lines, hits=hits)


def _future_rows(days, hours=(8,)):
    return _grid(days, hours).drop(columns=["hit", "max_delay"])


def test_line_hour_rate_counts_prior_days_only():
    g = _ten_days()
    out = add_history_features(g, g)
    assert np.isnan(_at(out, "2024-01-01", 8)["line_hour_rate_7d"])
    jan3 = _at(out, "2024-01-03", 8)
    assert jan3["line_hour_rate_7d"] == 1.0
    assert jan3["line_rate_7d"] == 0.5
    assert _at(out, "2024-01-08", 8)["line_hour_rate_7d"] == pytest.approx(2 / 7)
    assert _at(out, "2024-01-09", 8)["line_hour_rate_7d"] == pytest.approx(1 / 7)
    assert _at(out, "2024-01-03", 9)["line_hour_rate_7d"] == 0.0


def test_window_counts_calendar_days_not_rows():
    g = _ten_days()
    g = g[g["date"] != pd.Timestamp("2024-01-05")]
    out = add_history_features(g, g)
    assert _at(out, "2024-01-10", 8)["line_hour_rate_7d"] == 0 / 6


def test_gap_days_shifts_the_window():
    g = _ten_days()
    out = add_history_features(g, g, gap_days=2)
    assert _at(out, "2024-01-05", 8)["line_hour_rate_7d"] == 1.0
    assert np.isnan(_at(out, "2024-01-03", 8)["line_hour_rate_7d"])


def test_days_since_major():
    hits = {("1", "2024-01-02", 15): 35, ("1", "2024-01-04", 15): 12}
    g = _grid(_days("2024-01-01", "2024-01-10"), (8, 15), hits=hits)
    out = add_history_features(g, g)
    assert np.isnan(_at(out, "2024-01-02", 8)["days_since_major"])
    assert _at(out, "2024-01-03", 8)["days_since_major"] == 1
    assert _at(out, "2024-01-06", 8)["days_since_major"] == 4
    lagged = add_history_features(g, g, gap_days=2)
    assert np.isnan(_at(lagged, "2024-01-04", 8)["days_since_major"])
    assert _at(lagged, "2024-01-05", 8)["days_since_major"] == 3


def test_history_ignores_other_lines():
    hits = {("2", "2024-01-01", 8): 40, ("2", "2024-01-02", 9): 12}
    g = _grid(_days("2024-01-01", "2024-01-10"), (8, 9), lines=("1", "2"), hits=hits)
    out = add_history_features(g, g)
    row = _at(out, "2024-01-05", 8, line="1")
    assert row["line_hour_rate_7d"] == 0.0
    assert row["line_rate_7d"] == 0.0
    assert np.isnan(row["days_since_major"])
    assert _at(out, "2024-01-05", 8, line="2")["line_hour_rate_7d"] == 0.25


def test_after_midnight_row_does_not_see_its_own_service_day():
    hits = {("1", "2024-01-05", 20): 35}
    g = _grid(_days("2024-01-01", "2024-01-07"), SERVICE_HOURS, hits=hits)
    out = add_history_features(g, g)
    after_midnight = _at(out, "2024-01-06", 0)
    assert after_midnight["service_date"] == pd.Timestamp("2024-01-05")
    assert after_midnight["line_rate_7d"] == 0.0
    assert np.isnan(after_midnight["days_since_major"])
    assert _at(out, "2024-01-06", 8)["days_since_major"] == 1


def test_window_past_data_end_is_nan():
    g = _ten_days()
    g.loc[g["max_delay"] > 0, "max_delay"] = 40  # majors, so days_since_major has a value
    cols = list(HISTORY_COLUMNS)
    out = add_history_features(_future_rows(_days("2024-01-10", "2024-01-12")), g)
    assert _at(out, "2024-01-12", 8)[cols].isna().all()
    assert _at(out, "2024-01-11", 8)[cols].isna().all()
    assert _at(out, "2024-01-10", 8)[cols].notna().all()

    fixed = add_history_features(g, g, data_end=date(2024, 1, 5))
    assert _at(fixed, "2024-01-08", 8)[cols].isna().all()
    assert _at(fixed, "2024-01-06", 8)["line_hour_rate_7d"] == pytest.approx(2 / 5)


def test_history_after_explicit_data_end_is_ignored():
    hits = {("1", "2024-01-02", 8): 40, ("1", "2024-01-08", 8): 40}
    g = _grid(_days("2024-01-01", "2024-01-10"), (8,), hits=hits)
    out = add_history_features(g, g, data_end=date(2024, 1, 7))
    row = _at(out, "2024-01-08", 8)  # window end 01-07 == data_end
    assert row["days_since_major"] == 6
    assert row["line_hour_rate_7d"] == pytest.approx(1 / 7)
    assert _at(out, "2024-01-10", 8)[list(HISTORY_COLUMNS)].isna().all()


def test_history_keeps_rows_order_index_and_handles_unknown_keys():
    g = _ten_days(lines=("1", "2"))
    rows = g.sample(frac=1, random_state=1)
    rows.index = rows.index + 100
    unknown = _future_rows(_days("2024-01-04", "2024-01-04"), (23,)).assign(line="9")
    rows = pd.concat([rows, unknown])
    rows_before, history_before = rows.copy(), g.copy()
    out = add_history_features(rows, g)
    pd.testing.assert_frame_equal(rows, rows_before)
    pd.testing.assert_frame_equal(g, history_before)
    assert out.index.equals(rows.index)
    pd.testing.assert_frame_equal(out[rows.columns], rows)
    assert all(out[c].dtype == "float64" for c in HISTORY_COLUMNS)
    cols = list(HISTORY_COLUMNS)
    expected = add_history_features(g, g)[cols]
    shuffled = out.iloc[:-1][cols]
    shuffled.index = shuffled.index - 100
    pd.testing.assert_frame_equal(shuffled.sort_index(), expected)
    assert out.iloc[-1][cols].isna().all()


def _random_grid():
    rng = np.random.default_rng(0)
    g = _grid(_days("2024-01-01", "2024-04-29"), SERVICE_HOURS, lines=("1", "2"))
    is_hit = rng.random(len(g)) < 0.05
    g["max_delay"] = np.where(is_hit, rng.choice([12, 40], size=len(g)), 0)
    g["hit"] = is_hit.astype("int64")
    return g


def test_history_unchanged_when_same_day_and_future_hits_change():
    g = _random_grid()
    cut = pd.Timestamp("2024-01-01") + pd.Timedelta(days=60)
    data_end = date(2024, 4, 28)
    cols = list(HISTORY_COLUMNS)
    past = g["service_date"] <= cut
    for gap in (0, 5):
        before = add_history_features(g, g, gap_days=gap, data_end=data_end)
        flipped = g.copy()
        late = flipped["service_date"] >= cut - pd.Timedelta(days=gap)
        flipped.loc[late, "hit"] = 1 - flipped.loc[late, "hit"]
        flipped.loc[late, "max_delay"] = np.where(flipped.loc[late, "hit"] == 1, 40, 0)
        after = add_history_features(flipped, flipped, gap_days=gap, data_end=data_end)
        pd.testing.assert_frame_equal(before.loc[past, cols], after.loc[past, cols])
        changed = before.loc[~past, cols].fillna(-1) != after.loc[~past, cols].fillna(-1)
        assert changed.any().any()


def test_history_matches_brute_force():
    g = _random_grid()
    data_end = pd.Timestamp("2024-04-10")
    out = add_history_features(g, g, data_end=data_end.date())
    past_end = out["service_date"] - pd.Timedelta(days=1) > data_end
    sample = pd.concat(
        [out[~past_end].sample(40, random_state=0), out[past_end].sample(10, random_state=0)]
    )
    for _, row in sample.iterrows():
        s = row["service_date"]
        window = g[
            (g["line"] == row["line"])
            & (g["hour"] == row["hour"])
            & (g["service_date"] >= s - pd.Timedelta(days=30))
            & (g["service_date"] <= s - pd.Timedelta(days=1))
        ]
        if s - pd.Timedelta(days=1) > data_end or window.empty:
            expected = np.nan
        else:
            expected = window["hit"].mean()
        assert row["line_hour_rate_30d"] == pytest.approx(expected, nan_ok=True)


def test_data_end_after_history_rejected():
    g = _ten_days()
    with pytest.raises(ValueError, match="data_end"):
        add_history_features(g, g, data_end=date(2024, 1, 10))  # max: the day is incomplete
    out = add_history_features(g, g, data_end=date(2024, 1, 9))  # max - 1 day is allowed
    assert _at(out, "2024-01-10", 8)["line_hour_rate_7d"] == 0.0  # window 01-03..01-09


def test_history_data_end_is_last_complete_service_day():
    g = _ten_days()
    assert history_data_end(g) == g["service_date"].max() - pd.Timedelta(days=1)


def test_negative_gap_days_rejected():
    g = _ten_days()
    with pytest.raises(ValueError):
        add_history_features(g, g, gap_days=-1)


def _make_con(weather_hours, delays, temps=None):
    """In-memory DB. ``temps`` maps ``(date, hour)`` to a temp_c value (None -> NaN)."""
    w = pd.DataFrame(weather_hours, columns=["date", "hour"])
    w["ts_local"] = pd.to_datetime(w["date"]) + pd.to_timedelta(w["hour"], unit="h")
    w["temp_c"] = 10.0
    for key, value in (temps or {}).items():
        w.loc[(w["date"] == key[0]) & (w["hour"] == key[1]), "temp_c"] = (
            np.nan if value is None else value
        )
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


def _all_hours(days):
    return [(d, h) for d in days for h in range(24)]


def test_build_features_drops_closed_hours_and_orders_columns():
    days = [f"2024-01-0{n}" for n in range(1, 9)]  # Mon 2024-01-01 .. Mon 2024-01-08
    con = _make_con(_all_hours(days), [("a", "1", "2024-01-08", 12, 15)])
    df = build_features(con)
    assert not df["hour"].isin([2, 3, 4]).any()
    sunday = df["date"].dt.day_of_week == 6
    assert not (sunday & df["hour"].isin([5, 6])).any()
    assert (sunday & df["hour"].isin([7, 8])).any()
    feature_rest = [c for c in FEATURE_COLUMNS if c not in ("line", "hour")]
    assert list(df.columns) == [*KEY_COLUMNS, *feature_rest, *TARGET_COLUMNS]
    assert set(TARGET_COLUMNS) | {"date", "ts_local", "service_date"} <= set(df.columns)
    assert not (set(TARGET_COLUMNS) | {"date", "ts_local", "service_date"}) & set(FEATURE_COLUMNS)
    assert FEATURE_COLUMNS[0] == "line"
    assert FEATURE_COLUMNS[-len(HISTORY_COLUMNS) :] == HISTORY_COLUMNS


def test_grid_ends_at_last_delay_date_and_line_3_closure():
    hours = [
        (d, h) for d in ("2023-07-24", "2023-07-25", "2023-07-26", "2023-07-27") for h in (8, 9)
    ]
    delays = [("a", "1", "2023-07-25", 8, 5), ("b", "3", "2023-07-24", 8, 5)]
    df = build_features(_make_con(hours, delays))
    last = df.groupby("line")["date"].max()
    assert last["1"] == pd.Timestamp("2023-07-25")
    assert last["3"] == pd.Timestamp("2023-07-24")


def _temp_at_five(temps):
    hours = [("2024-01-01", h) for h in range(1, 6)]
    con = _make_con(
        hours,
        [("a", "1", "2024-01-01", 1, 5)],
        temps={("2024-01-01", h): t for h, t in zip(range(1, 6), temps, strict=True)},
    )
    df = build_features(con)
    return df[(df["line"] == "1") & (df["hour"] == 5)]["temp_c"].iloc[0]


def test_build_fills_weather_before_dropping_closed_hours():
    assert _temp_at_five([1.0, 2.0, 3.0, 4.0, None]) == 4.0
    # Four missing hours in a row exceed the limit; filling after the drop would give 1.0.
    assert np.isnan(_temp_at_five([1.0, None, None, None, None]))


def test_build_raises_when_a_hit_falls_outside_the_grid():
    hours = [("2024-01-01", h) for h in (9, 10)]
    with pytest.raises(ValueError, match="outside the grid"):
        build_features(_make_con(hours, [("a", "1", "2024-01-01", 8, 15)]))


def test_build_ignores_closed_hour_hits_missing_from_weather():
    # 2024-01-07 is a Sunday: 05:00 is closed, so a hit there needs no grid row.
    hours = [("2024-01-07", h) for h in (7, 8)]
    sunday = [("a", "1", "2024-01-07", 5, 15), ("b", "1", "2024-01-07", 3, 15)]
    assert len(build_features(_make_con(hours, sunday))) > 0
    # The same hour on a Monday is in service, so the miss raises.
    monday = [("a", "1", "2024-01-08", 5, 15)]
    with pytest.raises(ValueError, match="outside the grid"):
        build_features(_make_con([("2024-01-08", 8)], monday))


def _write_small_db(db_path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    days = [f"2024-01-0{n}" for n in range(1, 6)]
    delays = [("a", "1", d, 8, 20) for d in days]
    mem = _make_con(_all_hours(days), delays)
    mem.execute(f"ATTACH '{db_path}' AS out")
    for table in ("weather_hourly", "delays"):
        mem.execute(f"CREATE TABLE out.{table} AS SELECT * FROM {table}")
    mem.execute("DETACH out")
    mem.close()


def test_cli_writes_parquet(tmp_config, capsys):
    db_path = tmp_config.parent / "data" / "ttc.duckdb"
    _write_small_db(db_path)
    assert main(["--config", str(tmp_config)]) == 0
    out_path = db_path.parent / "features.parquet"
    got = duckdb.sql(f"SELECT count(*) FROM read_parquet('{out_path.as_posix()}')").fetchall()[0][0]
    con = duckdb.connect(str(db_path), read_only=True)
    assert got == len(build_features(con))
    con.close()
    printed = capsys.readouterr().out
    assert "rows" in printed and str(out_path) in printed
    types = dict(
        duckdb.sql(f"DESCRIBE SELECT date, service_date FROM read_parquet('{out_path.as_posix()}')")
        .df()[["column_name", "column_type"]]
        .values
    )
    assert types == {"date": "DATE", "service_date": "DATE"}

    assert main(["--config", str(tmp_config), "--gap-days", "45"]) == 0
    assert (db_path.parent / "features_gap45d.parquet").exists()


def test_cli_missing_db_returns_1(tmp_config, capsys):
    assert main(["--config", str(tmp_config)]) == 1
    assert "ERROR" in capsys.readouterr().out


def test_write_parquet_cleans_up_tmp_on_failure(tmp_path):
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "service_date": pd.NaT})
    target = tmp_path / "out" / "f.parquet"
    target.parent.mkdir()
    target.mkdir(parents=True, exist_ok=True)  # a directory cannot be replaced by a file
    with pytest.raises(RuntimeError):
        write_parquet(df, target)
    assert not list(target.parent.glob("*.tmp"))
