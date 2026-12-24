from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ttcdelay import serving
from ttcdelay.features import (
    FEATURE_COLUMNS,
    HISTORY_COLUMNS,
    WEATHER_COLUMNS,
    history_data_end,
    write_parquet,
)
from ttcdelay.grid import is_service_hour
from ttcdelay.modeling import bundle_predict
from ttcdelay.serving import (
    HISTORY_COLUMNS_SLIM,
    MAJOR_MARGIN_DAYS,
    NotServable,
    build_day_rows,
    build_request_rows,
    export_serving,
    load_serving,
    servable_until,
)

GAP = 0
INT_COLUMNS = (
    "hour",
    "weekday",
    "month",
    "is_weekend",
    "is_holiday",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_rush_hour",
    "is_first_service_hour",
)


@pytest.fixture
def snapshot(sample_snapshot):
    sn = sample_snapshot
    return sn.root, sn.model_path, sn.history_path, sn.table


def _servable_rows(table: pd.DataFrame, bundle: dict, history: pd.DataFrame) -> pd.DataFrame:
    first = history["service_date"].min() + pd.Timedelta(days=bundle["gap_days"] + 90)
    last = pd.Timestamp(servable_until(bundle))
    keep = (
        table["service_date"].between(first, last)
        & is_service_hour(table["date"], table["hour"])
        & table["line"].astype(str).isin(bundle["lines"])
    )
    return table[keep]


def _assert_rows_match(built: pd.DataFrame, expected: pd.Series) -> None:
    row = built.iloc[0]
    for col in FEATURE_COLUMNS:
        got, want = row[col], expected[col]
        if col == "line":
            assert str(got) == str(want), col
        elif col in INT_COLUMNS:
            assert int(got) == int(want), col
        elif pd.isna(want):
            assert pd.isna(got), col
        else:
            assert float(got) == pytest.approx(float(want), rel=1e-9, abs=1e-12), col


def _weather(row: pd.Series) -> dict:
    return {c: (None if pd.isna(row[c]) else float(row[c])) for c in WEATHER_COLUMNS}


def test_export_serving_writes_slim_snapshot(snapshot):
    root, model_path, history_path, table = snapshot
    assert model_path == root / "serving" / "model.joblib" and model_path.exists()
    assert history_path == root / "serving" / "history.parquet" and history_path.exists()
    assert not list((root / "serving").glob("*.tmp"))
    bundle, history = load_serving(root / "serving")
    assert tuple(history.columns) == HISTORY_COLUMNS_SLIM
    assert set(history["line"].astype(str)) <= {"1", "2", "4"}
    data_end = pd.Timestamp(bundle["data_end"])
    cutoff = data_end - pd.Timedelta(days=GAP + 90 + MAJOR_MARGIN_DAYS)
    expected = table[(table["service_date"] >= cutoff) & table["line"].isin(bundle["lines"])]
    assert history["service_date"].min() == expected["service_date"].min()
    assert history["service_date"].max() == table["service_date"].max()
    assert history_data_end(history) == data_end
    assert len(history) == len(expected)


def test_export_refuses_model_that_did_not_beat_baseline(snapshot, tmp_path):
    root, model_path, _, _ = snapshot
    bundle = joblib.load(model_path)
    bundle["metrics"]["validate"]["diff_low"] = -0.01
    bad = tmp_path / "model_gap0d.joblib"
    joblib.dump(bundle, bad)
    with pytest.raises(ValueError, match="baseline"):
        export_serving(bad, root / "data" / "features.parquet", tmp_path / "out")
    assert not (tmp_path / "out" / "model.joblib").exists()


def test_export_refuses_table_that_does_not_match_bundle(snapshot, tmp_path):
    root, model_path, _, table = snapshot
    short = tmp_path / "short.parquet"
    write_parquet(table[table["service_date"] < table["service_date"].max()], short)
    with pytest.raises(ValueError, match="data_end"):
        export_serving(model_path, short, tmp_path / "out")


def test_request_rows_match_feature_table(snapshot):
    root, _, _, table = snapshot
    bundle, history = load_serving(root / "serving")
    rows = _servable_rows(table, bundle, history).sample(30, random_state=0)
    for _, expected in rows.iterrows():
        when = (expected["date"] + pd.Timedelta(hours=int(expected["hour"]))).to_pydatetime()
        built = build_request_rows(str(expected["line"]), when, _weather(expected), bundle, history)
        assert len(built) == 1
        assert built.iloc[0]["service_date"] == expected["service_date"]
        _assert_rows_match(built, expected)


def test_request_rows_dtypes_and_no_mutation(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    before = history.copy()
    s = servable_until(bundle)
    built = build_request_rows("1", datetime(s.year, s.month, s.day, 12), {}, bundle, history)
    pd.testing.assert_frame_equal(history, before)
    assert set(FEATURE_COLUMNS) | {"date", "service_date"} <= set(built.columns)
    assert built["hour"].dtype == "int64"
    assert built["is_rush_hour"].dtype == "int8"
    assert built["temp_c"].dtype == "float64"
    assert built["line_rate_7d"].dtype == "float64"
    assert built["date"].iloc[0] == pd.Timestamp(s)


def test_slim_history_refuses_beyond_window(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    last = servable_until(bundle)
    assert last == date.fromisoformat(bundle["data_end"]) + timedelta(days=GAP + 1)
    after = last + timedelta(days=1)
    with pytest.raises(NotServable, match=after.isoformat()) as exc:
        build_request_rows(
            "1", datetime(after.year, after.month, after.day, 12), {}, bundle, history
        )
    assert exc.value.reason == "window"
    assert last.isoformat() in str(exc.value)
    built = build_request_rows(
        "1", datetime(last.year, last.month, last.day, 12), {}, bundle, history
    )
    assert built[list(HISTORY_COLUMNS)].notna().all(axis=None)


def test_refuses_before_slim_history_window(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    first = (history["service_date"].min() + pd.Timedelta(days=GAP + 90)).date()
    before = first - timedelta(days=1)
    with pytest.raises(NotServable, match=first.isoformat()) as exc:
        build_request_rows(
            "2", datetime(before.year, before.month, before.day, 12), {}, bundle, history
        )
    assert exc.value.reason == "window"
    build_request_rows("2", datetime(first.year, first.month, first.day, 12), {}, bundle, history)


def test_after_midnight_hour_uses_previous_service_day(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    last = servable_until(bundle)
    nxt = last + timedelta(days=1)
    # 01:00 on the day after servable_until belongs to servable_until's service day, so it
    # passes the window check; the sample has no 00-01 hours, so line-hour history is missing.
    with pytest.raises(NotServable) as exc:
        build_request_rows("4", datetime(nxt.year, nxt.month, nxt.day, 1), {}, bundle, history)
    assert exc.value.reason == "history"
    later = nxt + timedelta(days=1)
    with pytest.raises(NotServable) as exc:
        build_request_rows(
            "4", datetime(later.year, later.month, later.day, 1), {}, bundle, history
        )
    assert exc.value.reason == "window"


def test_build_request_rows_closed_and_line_3(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    s = servable_until(bundle)
    with pytest.raises(NotServable) as exc:
        build_request_rows("1", datetime(s.year, s.month, s.day, 3), {}, bundle, history)
    assert exc.value.reason == "closed"
    sunday = s - timedelta(days=(s.weekday() + 1) % 7)
    with pytest.raises(NotServable) as exc:
        build_request_rows(
            "1", datetime(sunday.year, sunday.month, sunday.day, 6), {}, bundle, history
        )
    assert exc.value.reason == "closed"
    with pytest.raises(NotServable, match="line 3 closed in 2023") as exc:
        build_request_rows("3", datetime(s.year, s.month, s.day, 12), {}, bundle, history)
    assert exc.value.reason == "line"
    with pytest.raises(NotServable, match="1, 2, 4") as exc:
        build_request_rows("5", datetime(s.year, s.month, s.day, 12), {}, bundle, history)
    assert exc.value.reason == "line"


def test_line_is_validated_before_closed_hour(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    s = servable_until(bundle)
    for line in ("999", "3"):
        with pytest.raises(NotServable) as exc:
            build_request_rows(line, datetime(s.year, s.month, s.day, 3), {}, bundle, history)
        assert exc.value.reason == "line"


def test_export_refuses_lightgbm_model(snapshot, tmp_path):
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import make_pipeline

    root, model_path, _, _ = snapshot
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 2)), np.arange(40) % 2
    for model in (
        LGBMClassifier(n_estimators=2, verbose=-1).fit(X, y),
        make_pipeline(LGBMClassifier(n_estimators=2, verbose=-1)).fit(X, y),
    ):
        bundle = joblib.load(model_path)
        bundle["model"] = model
        bad = tmp_path / "model_gap0d.joblib"
        joblib.dump(bundle, bad)
        with pytest.raises(ValueError, match="lightgbm"):
            export_serving(bad, root / "data" / "features.parquet", tmp_path / "out")
        assert not (tmp_path / "out" / "model.joblib").exists()


def test_history_nan_is_refused(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    s = servable_until(bundle)
    no_majors = history.assign(max_delay=0)
    with pytest.raises(NotServable, match="history") as exc:
        build_request_rows("1", datetime(s.year, s.month, s.day, 12), {}, bundle, no_majors)
    assert exc.value.reason == "history"


def test_request_time_normalised(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    s = servable_until(bundle)
    naive = build_request_rows("1", datetime(s.year, s.month, s.day, 12), {}, bundle, history)
    floored = build_request_rows(
        "1", datetime(s.year, s.month, s.day, 12, 59, 30), {}, bundle, history
    )
    # 17:15 UTC is 12:15 (EST) or 13:15 (EDT) in Toronto.
    utc = datetime(s.year, s.month, s.day, 17, 15, tzinfo=UTC)
    aware = build_request_rows("1", utc, {}, bundle, history)
    local_hour = utc.astimezone(serving.TORONTO).hour
    pd.testing.assert_frame_equal(naive, floored)
    assert aware["hour"].iloc[0] == local_hour
    assert aware["date"].iloc[0] == pd.Timestamp(s)


def test_weather_optional(snapshot):
    root, _, _, _ = snapshot
    bundle, history = load_serving(root / "serving")
    s = servable_until(bundle)
    when = datetime(s.year, s.month, s.day, 8)
    weather = {c: None for c in serving.WEATHER_INPUTS}
    built = build_request_rows("1", when, weather, bundle, history)
    for col in (*WEATHER_COLUMNS, "freezing", "wet", "freezing_wet"):
        assert np.isnan(built[col].iloc[0]), col
    p, _ = bundle_predict(bundle, built, calibrated=False)
    assert np.isfinite(p).all()
    given = build_request_rows("1", when, {"temp_c": -5.0, "precip_mm": 1.2}, bundle, history)
    assert given["freezing"].iloc[0] == 1.0 and given["freezing_wet"].iloc[0] == 1.0
    assert np.isnan(given["rel_hum_pct"].iloc[0])
    with pytest.raises(ValueError, match="wind"):
        build_request_rows("1", when, {"wind": 3.0}, bundle, history)


def test_load_serving_names_missing_file(snapshot, tmp_path):
    with pytest.raises(FileNotFoundError, match="model.joblib"):
        load_serving(tmp_path)
    root, model_path, _, _ = snapshot
    (tmp_path / "model.joblib").write_bytes(model_path.read_bytes())
    with pytest.raises(FileNotFoundError, match="history.parquet"):
        load_serving(tmp_path)


def test_cli_exports_and_prints_servable_until(snapshot, tmp_path, capsys):
    root, model_path, _, _ = snapshot
    models = tmp_path / "models"
    models.mkdir()
    (models / "model_gap0d.joblib").write_bytes(model_path.read_bytes())
    out = tmp_path / "serving"
    code = serving.main(
        [
            "--gap-days", "0",
            "--data-dir", str(root / "data"),
            "--models-dir", str(models),
            "--out", str(out),
        ]
    )  # fmt: skip
    printed = capsys.readouterr().out
    assert code == 0, printed
    bundle = joblib.load(model_path)
    assert f"servable_until {servable_until(bundle).isoformat()}" in printed
    assert (out / "model.joblib").exists() and (out / "history.parquet").exists()


def test_cli_missing_bundle_returns_1(tmp_path, capsys):
    code = serving.main(["--gap-days", "75", "--models-dir", str(tmp_path), "--out", str(tmp_path)])
    assert code == 1
    assert "ERROR" in capsys.readouterr().out


def test_cli_refused_bundle_returns_1(snapshot, tmp_path, capsys):
    root, model_path, _, _ = snapshot
    bundle = joblib.load(model_path)
    bundle["metrics"]["validate"]["diff_low"] = -0.01
    models = tmp_path / "models"
    models.mkdir()
    joblib.dump(bundle, models / "model_gap0d.joblib")
    code = serving.main(
        [
            "--gap-days", "0",
            "--data-dir", str(root / "data"),
            "--models-dir", str(models),
            "--out", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    assert code == 1
    printed = capsys.readouterr().out
    assert "ERROR" in printed and "baseline" in printed


@pytest.fixture(scope="module")
def committed():
    return load_serving(Path(__file__).resolve().parents[1] / "serving")


@pytest.mark.parametrize("weather", [{}, {"temp_c": -3.5, "precip_mm": 1.5}])
def test_day_rows_match_request_rows(committed, weather):
    bundle, history = committed
    first = serving.servable_from(bundle, history)
    for day in (date(2027, 1, 5), first):
        rows, reasons = build_day_rows("1", day, weather, bundle, history)
        assert list(rows["hour"]) == sorted(rows["hour"])
        assert set(rows["hour"]).isdisjoint(reasons)
        assert set(rows["hour"]) | set(reasons) == set(range(24))
        assert list(rows.index) == list(range(len(rows)))
        for _, row in rows.iterrows():
            hour = int(row["hour"])
            when = datetime(day.year, day.month, day.day, hour)
            single = build_request_rows("1", when, weather, bundle, history)
            assert list(rows.columns) == list(single.columns)
            assert row["service_date"] == single.iloc[0]["service_date"]
            assert row["date"] == single.iloc[0]["date"]
            _assert_rows_match(rows.iloc[[row.name]], single.iloc[0])
        for hour, reason in reasons.items():
            when = datetime(day.year, day.month, day.day, hour)
            with pytest.raises(NotServable) as exc:
                build_request_rows("1", when, weather, bundle, history)
            if exc.value.reason == "closed":
                assert reason == "closed"
            else:
                assert reason == f"unavailable: {exc.value}"
        single = build_request_rows("1", datetime(day.year, day.month, day.day, 12), weather,
                                    bundle, history)  # fmt: skip
        pd.testing.assert_series_equal(rows.dtypes, single.dtypes)
    # 2027-01-05: only the nightly closure; servable_from: 00-01 belong to the day before.
    _, reasons = build_day_rows("1", date(2027, 1, 5), weather, bundle, history)
    assert reasons == {2: "closed", 3: "closed", 4: "closed"}
    _, reasons = build_day_rows("1", first, weather, bundle, history)
    assert {h for h, r in reasons.items() if r == "closed"} == {2, 3, 4}
    assert {h for h, r in reasons.items() if r.startswith("unavailable: ")} == {0, 1}
    assert first.isoformat() in reasons[0]


def test_day_rows_refusals(committed):
    bundle, history = committed
    with pytest.raises(NotServable, match="2023") as exc:
        build_day_rows("3", date(2027, 1, 5), {}, bundle, history)
    assert exc.value.reason == "line"
    with pytest.raises(NotServable) as exc:
        build_day_rows("1", date(2027, 3, 1), {}, bundle, history)
    assert exc.value.reason == "window"
    with pytest.raises(ValueError, match="wind"):
        build_day_rows("1", date(2027, 1, 5), {"wind": 1.0}, bundle, history)
    # The day after servable_until: only 00-01 (servable_until's service day) remain.
    after = servable_until(bundle) + timedelta(days=1)
    rows, reasons = build_day_rows("1", after, {}, bundle, history)
    assert list(rows["hour"]) == [0, 1]
    assert after.weekday() == 6  # Sunday: 02-06 closed
    assert all(r.startswith("unavailable: ") for h, r in reasons.items() if h > 6)
    assert all(type(h) is int for h in reasons)


def test_day_rows_sunday_closures(committed):
    bundle, history = committed
    _, reasons = build_day_rows("2", date(2027, 1, 3), {}, bundle, history)
    assert reasons == {h: "closed" for h in (2, 3, 4, 5, 6)}
