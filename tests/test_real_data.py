from dataclasses import replace
from datetime import datetime
from pathlib import Path

import duckdb
import pytest

from ttcdelay.clean import run_clean
from ttcdelay.config import load_config
from ttcdelay.features import FEATURE_COLUMNS, HISTORY_COLUMNS, WEATHER_COLUMNS, build_features
from ttcdelay.grid import hits_outside_grid


@pytest.mark.skipif(not Path("raw/ttc_subway").exists(), reason="raw data not downloaded")
def test_real_delays_clean_end_to_end(tmp_path):
    cfg = load_config(Path("config.toml"))
    cfg = replace(cfg, db_path=tmp_path / "ttc.duckdb")
    run_clean(cfg)
    con = duckdb.connect(str(cfg.db_path), read_only=True)
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    assert q("SELECT count(*) FROM delays") >= 260_000
    assert {r[0] for r in con.execute("SELECT DISTINCT line FROM delays").fetchall()} == {
        "1",
        "2",
        "3",
        "4",
    }
    assert q("SELECT max(ts) FROM delays") >= datetime(2026, 10, 1)
    assert (
        q("SELECT count(*) FROM delays WHERE line = '3' AND ts > TIMESTAMP '2023-07-24 23:59'") == 0
    )
    assert q("SELECT avg((station IS NOT NULL)::INT) FROM delays") >= 0.90
    assert q("SELECT count(*) FROM weather_hourly") >= 100_000
    assert q("SELECT count(*) FROM delay_codes") >= 200
    assert q("SELECT count(*) FROM delay_codes WHERE source = 'data_only'") > 0
    assert (
        q(
            "SELECT count(*) FROM delays d LEFT JOIN delay_codes c USING (code) "
            "WHERE d.code IS NOT NULL AND c.code IS NULL"
        )
        == 0
    )
    checks = {r[0] for r in con.execute("SELECT check_name FROM data_quality").fetchall()}
    assert {"raw_rows", "delays_rows", "delay_codes_rows", "weather_rows"} <= checks


@pytest.mark.skipif(not Path("data/ttc.duckdb").exists(), reason="data/ttc.duckdb not built")
def test_real_features():
    con = duckdb.connect("data/ttc.duckdb", read_only=True)
    try:
        assert hits_outside_grid(con) == 0
        df = build_features(con)
    finally:
        con.close()
    assert len(df) >= 363_601
    year = df["date"].dt.year
    for name, mask, expected in (
        ("train", year.between(2018, 2023), 0.0371),
        ("validate", year == 2024, 0.0711),
        ("test", year >= 2025, 0.0620),
    ):
        assert abs(df.loc[mask, "hit"].mean() - expected) <= 0.003, name
    weather_derived = {*WEATHER_COLUMNS, "freezing", "wet", "freezing_wet"}
    for col in FEATURE_COLUMNS:
        if col in HISTORY_COLUMNS:
            continue
        nulls = df[col].isna().mean()
        if col in weather_derived:
            assert nulls < 0.015, col
        else:
            assert nulls == 0, col


@pytest.mark.skipif(
    not (
        Path("models/model_gap75d.joblib").exists()
        and Path("data/features_gap75d.parquet").exists()
    ),
    reason="gap-75 serving bundle or features not built",
)
def test_real_raw_probability_calibration():
    import joblib
    import numpy as np

    from ttcdelay.evaluate import reliability_table
    from ttcdelay.modeling import bundle_predict

    bundle = joblib.load("models/model_gap75d.joblib")
    df = duckdb.sql("FROM 'data/features_gap75d.parquet'").df()
    df = df[(df["date"].dt.year >= 2025) & df["line"].astype(str).isin(("1", "2", "4"))]
    df = df.reset_index(drop=True)
    p, _ = bundle_predict(bundle, df, calibrated=False)
    kept = np.isfinite(p)
    p, y = p[kept], df.loc[kept, "hit"].to_numpy()
    print(f"\nn={len(p)} mean raw={p.mean():.4f} base rate={y.mean():.4f}")
    table = reliability_table(y, p)
    print(table.to_string())
    assert abs(p.mean() - y.mean()) <= 0.01
    assert ((table["frac_pos"] - table["mean_pred"]).abs() < 0.03).all()


@pytest.mark.skipif(not Path("data/features.parquet").exists(), reason="features not built")
def test_real_training(tmp_path):
    from ttcdelay.train import run_training

    features = duckdb.sql("FROM 'data/features.parquet'").df()
    result = run_training(
        features,
        gap_days=0,
        reports_dir=tmp_path / "reports",
        models_dir=tmp_path / "models",
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    t = result.table.set_index(["model", "split"])
    assert abs(t.loc[("baseline", "validate"), "pr_auc"] - 0.125) <= 0.005
    assert abs(t.loc[("baseline", "test"), "pr_auc"] - 0.112) <= 0.005
    for name in ("logistic", "lightgbm"):
        assert t.loc[(name, "validate"), "pr_auc"] > t.loc[("baseline", "validate"), "pr_auc"]
    sel = t.loc[(result.selected, "validate")]
    print(
        f"\nselected={result.selected} beats_baseline={result.beats_baseline} "
        f"validate diff interval=[{sel['diff_low']:.4f}, {sel['diff_high']:.4f}]"
    )


SERVING_GAP = 75


@pytest.mark.skipif(
    not (
        Path("serving/model.joblib").exists()
        and Path("serving/history.parquet").exists()
        and Path(f"data/features_gap{SERVING_GAP}d.parquet").exists()
    ),
    reason="serving snapshot or gap-75 features not built",
)
def test_real_snapshot_matches_feature_table():
    import pandas as pd

    from ttcdelay.grid import is_service_hour
    from ttcdelay.serving import build_request_rows, load_serving, servable_until

    bundle, history = load_serving(Path("serving"))
    assert bundle["gap_days"] == SERVING_GAP
    table = duckdb.read_parquet(f"data/features_gap{SERVING_GAP}d.parquet").df()
    first = history["service_date"].min() + pd.Timedelta(days=SERVING_GAP + 90)
    last = pd.Timestamp(servable_until(bundle))
    keep = (
        table["service_date"].between(first, last)
        & is_service_hour(table["date"], table["hour"])
        & table["line"].astype(str).isin(bundle["lines"])
    )
    expected = table[keep].sample(200, random_state=0).reset_index(drop=True)
    built = []
    for _, row in expected.iterrows():
        when = (row["date"] + pd.Timedelta(hours=int(row["hour"]))).to_pydatetime()
        weather = {c: (None if pd.isna(row[c]) else float(row[c])) for c in WEATHER_COLUMNS}
        built.append(build_request_rows(str(row["line"]), when, weather, bundle, history))
    got = pd.concat(built, ignore_index=True)
    print(f"\ncompared {len(got)} rows, service dates {first.date()}..{last.date()}")
    assert (got["service_date"] == expected["service_date"]).all()
    for col in FEATURE_COLUMNS:
        g, e = got[col], expected[col]
        if col == "line":
            assert (g.astype(str) == e.astype(str)).all(), col
        elif g.dtype.kind in "iu" or col in ("hour", "weekday", "month"):
            pd.testing.assert_series_equal(g.astype("int64"), e.astype("int64"), check_names=True)
        else:
            pd.testing.assert_series_equal(
                g.astype("float64"), e.astype("float64"), check_exact=False, rtol=1e-9
            )
