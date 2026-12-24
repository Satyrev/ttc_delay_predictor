from dataclasses import replace

import duckdb
import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from conftest import _synthetic_features

from ttcdelay import train
from ttcdelay.features import FEATURE_COLUMNS
from ttcdelay.modeling import MODEL_LINES, bundle_predict, feature_matrix, model_rows

CANDIDATES = ("baseline", "logistic", "lightgbm")
BUNDLE_KEYS = {
    "model", "calibrator", "model_name", "gap_days", "data_end", "feature_columns",
    "threshold", "alert_rate", "train_years", "metrics", "created_at", "lines", "versions",
}  # fmt: skip


def _uri(path) -> str:
    return f"sqlite:///{(path / 'mlflow.db').as_posix()}"


def _run(features, root):
    return train.run_training(
        features,
        gap_days=0,
        reports_dir=root / "reports",
        models_dir=root / "models",
        tracking_uri=_uri(root),
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    return root, _run(_synthetic_features().copy(), root)


def test_features_path():
    from pathlib import Path

    assert train.features_path(Path("data"), 0) == Path("data/features.parquet")
    assert train.features_path(Path("data"), 75) == Path("data/features_gap75d.parquet")


def test_run_training_writes_outputs_and_selects_by_validate(trained):
    root, result = trained
    reports = root / "reports"
    assert result.results_md == reports / "results_gap0d.md"
    assert result.results_md.exists()
    assert (reports / "results_gap0d.csv").exists()
    assert result.figure == reports / "figures" / "calibration_gap0d.png"
    assert result.figure.exists()
    assert result.bundle_path == root / "models" / "model_gap0d.joblib"
    assert result.bundle_path.exists()

    t = result.table
    val = t[t["split"] == "validate"].set_index("model")
    assert result.selected == val["pr_auc"].idxmax()
    pairs = set(zip(t["model"], t["split"], strict=True))
    for name in CANDIDATES:
        assert (name, "validate") in pairs and (name, "test") in pairs
        assert (f"{name} + isotonic", "test") in pairs
        assert (f"{name} + isotonic", "validate") not in pairs
    assert len(t) == 3 * len(CANDIDATES)
    csv = pd.read_csv(reports / "results_gap0d.csv", encoding="utf-8")
    assert list(csv["model"]) == list(t["model"])
    md = result.results_md.read_text(encoding="utf-8")
    assert md.startswith("# Model results, gap 0 days")
    assert result.summary in md
    assert set(result.models) == set(CANDIDATES) == set(result.calibrators)
    sel = val.loc[result.selected]
    assert result.beats_baseline == (result.selected != "baseline" and sel["diff_low"] > 0)


def test_raw_rows_have_intervals_and_isotonic_rows_alert_on_raw_threshold(trained):
    _, result = trained
    t = result.table.set_index(["model", "split"])
    for name in CANDIDATES:
        for split in ("validate", "test"):
            row = t.loc[(name, split)]
            assert row[["pr_auc_low", "pr_auc_high", "diff_low", "diff_high"]].notna().all()
            assert row["pr_auc_low"] <= row["pr_auc"] <= row["pr_auc_high"]
        iso = t.loc[(f"{name} + isotonic", "test")]
        raw = t.loc[(name, "test")]
        for col in ("alert_rate", "precision", "recall"):
            assert iso[col] == raw[col]
    assert t.loc[("baseline", "validate"), "diff_low"] == 0.0


def test_bundle_predict_uses_raw_threshold_and_refuses_stale_rows(trained):
    _, result = trained
    bundle = joblib.load(result.bundle_path)
    rows = model_rows(_synthetic_features())
    val = rows[rows["split"] == "validate"].drop(columns="split").reset_index(drop=True)
    probability, alert = bundle_predict(bundle, val)
    assert probability.dtype == np.float64 and alert.dtype == bool
    assert 0.09 <= alert.mean() <= 0.11
    raw = bundle["model"].predict_proba(feature_matrix(val))[:, 1]
    np.testing.assert_array_equal(probability, bundle["calibrator"].predict(raw))
    np.testing.assert_array_equal(alert, raw >= bundle["threshold"])

    bad = val.head(4).copy()
    bad.loc[0, "line_rate_30d"] = np.nan
    bad.loc[1, "line"] = "3"
    probability, alert = bundle_predict(bundle, bad)
    assert np.isnan(probability[:2]).all() and not alert[:2].any()
    assert np.isfinite(probability[2:]).all()


def test_bundle_predict_normalises_int_line(trained):
    _, result = trained
    bundle = joblib.load(result.bundle_path)
    rows = model_rows(_synthetic_features())
    val = rows[rows["split"] == "validate"].drop(columns="split").reset_index(drop=True)
    sample = val.groupby("line").head(20).reset_index(drop=True)
    as_int = sample.copy()
    as_int["line"] = as_int["line"].astype(int)
    before = as_int.copy()
    p_str, a_str = bundle_predict(bundle, sample)
    p_int, a_int = bundle_predict(bundle, as_int)
    assert np.isfinite(p_str).all()
    np.testing.assert_array_equal(p_int, p_str)
    np.testing.assert_array_equal(a_int, a_str)
    pd.testing.assert_frame_equal(as_int, before)


def test_bundle_predict_raw_probability_agrees_with_alert(trained):
    _, result = trained
    bundle = joblib.load(result.bundle_path)
    rows = model_rows(_synthetic_features())
    val = rows[rows["split"] == "validate"].drop(columns="split").reset_index(drop=True)
    probability, alert = bundle_predict(bundle, val, calibrated=False)
    kept = np.isfinite(probability)
    assert kept.all()
    np.testing.assert_array_equal(
        probability, bundle["model"].predict_proba(feature_matrix(val))[:, 1]
    )
    np.testing.assert_array_equal(alert[kept], probability[kept] >= bundle["threshold"])
    _, alert_cal = bundle_predict(bundle, val)
    np.testing.assert_array_equal(alert, alert_cal)


def test_bundle_contents(trained):
    _, result = trained
    bundle = joblib.load(result.bundle_path)
    assert set(bundle) == BUNDLE_KEYS
    assert bundle["feature_columns"] == list(FEATURE_COLUMNS)
    assert bundle["gap_days"] == 0
    assert bundle["model_name"] == result.selected
    assert bundle["threshold"] == result.threshold
    assert bundle["alert_rate"] == 0.10
    assert bundle["train_years"] == "2018-2023"
    assert bundle["lines"] == list(MODEL_LINES)
    last_day = _synthetic_features()["service_date"].max()  # every 5th day: 2026-06-28
    assert bundle["data_end"] == (last_day - pd.Timedelta(days=1)).date().isoformat()
    assert set(bundle["metrics"]) == {"validate", "test"}
    assert bundle["metrics"]["validate"]["split"] == "validate"
    assert set(bundle["versions"]) == {"python", "scikit-learn", "lightgbm", "pandas", "numpy"}
    pd.Timestamp(bundle["created_at"])
    rows = model_rows(_synthetic_features())
    test_rows = rows[rows["split"] == "test"]
    p = bundle["model"].predict_proba(feature_matrix(test_rows))
    assert p.shape == (len(test_rows), 2)


def test_run_training_does_not_mutate_input(tmp_path):
    features = _synthetic_features().copy()
    before = features.copy()
    train.run_training(
        features,
        gap_days=0,
        reports_dir=tmp_path / "reports",
        models_dir=tmp_path / "models",
        tracking_uri=_uri(tmp_path),
        candidates=("baseline", "logistic"),
    )
    pd.testing.assert_frame_equal(features, before)


def test_selection_threshold_and_calibration_ignore_test_labels(tmp_path, trained):
    _, first = trained
    features = _synthetic_features().copy()
    test = features["date"].dt.year >= 2025
    rng = np.random.default_rng(1)
    features.loc[test, "hit"] = rng.permutation(features.loc[test, "hit"].to_numpy())
    second = _run(features, tmp_path)

    assert second.selected == first.selected
    assert second.threshold == first.threshold
    stops = [r.models["lightgbm"].stopping_iteration_ for r in (first, second)]
    assert stops[0] == stops[1]
    grid = np.linspace(0, 1, 101)
    for name in CANDIDATES:
        np.testing.assert_array_equal(
            second.calibrators[name].predict(grid), first.calibrators[name].predict(grid)
        )
    v1 = first.table[first.table["split"] == "validate"].reset_index(drop=True)
    v2 = second.table[second.table["split"] == "validate"].reset_index(drop=True)
    pd.testing.assert_frame_equal(v1, v2)
    assert not second.table[second.table["split"] == "test"].equals(
        first.table[first.table["split"] == "test"]
    )


def test_mlflow_runs_logged(trained):
    root, result = trained
    mlflow.set_tracking_uri(_uri(root))
    runs = mlflow.search_runs(experiment_names=["ttc-delay"])
    parent_col = "tags.mlflow.parentRunId"
    parents = runs[runs[parent_col].isna()]
    nested = runs[runs[parent_col].notna()]
    assert len(parents) == 1 and len(nested) == len(CANDIDATES)
    parent = parents.iloc[0]
    assert parent["tags.mlflow.runName"] == "train-gap0d"
    assert parent["params.selected"] == result.selected
    assert parent["params.gap_days"] == "0"
    assert set(nested[parent_col]) == {parent["run_id"]}
    assert set(nested["tags.mlflow.runName"]) == {f"{m}-gap0d" for m in CANDIDATES}
    assert nested["metrics.validate_pr_auc"].notna().all()
    assert nested["metrics.test_brier"].notna().all()
    lgbm = nested[nested["tags.mlflow.runName"] == "lightgbm-gap0d"].iloc[0]
    stop = result.models["lightgbm"].stopping_iteration_
    assert lgbm["params.stopping_iteration_"] == str(stop)
    assert lgbm["params.n_estimators"] == str(result.models["lightgbm"].n_estimators)
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(parent["run_id"])}
    assert {"results_gap0d.md", "results_gap0d.csv", "model_gap0d.joblib"} <= artifacts
    assert "calibration_gap0d.png" in artifacts


def test_cli_missing_features_returns_1(tmp_path, capsys):
    code = train.main(["--data-dir", str(tmp_path), "--gap-days", "75"])
    out = capsys.readouterr().out
    assert code == 1
    missing = tmp_path / "features_gap75d.parquet"
    assert f"ERROR: {missing} not found - run ttc-features --gap-days 75 first" in out


def test_cli_returns_3_when_model_does_not_beat_baseline(tmp_path, capsys, monkeypatch, trained):
    _, result = trained
    duckdb.sql("SELECT 1 AS x").write_parquet(str(tmp_path / "features.parquet"))
    seen = {}

    def fake(features, **kwargs):
        seen.update(kwargs)
        return replace(result, beats_baseline=False)

    monkeypatch.setattr(train, "run_training", fake)
    code = train.main(["--data-dir", str(tmp_path), "--tracking-uri", _uri(tmp_path)])
    out = capsys.readouterr().out
    assert code == 3
    assert f"ERROR: {result.selected} does not beat the baseline on validate PR-AUC" in out
    assert result.summary in out
    assert seen["candidates"] == CANDIDATES


def test_cli_returns_0_when_model_beats_baseline(tmp_path, capsys, monkeypatch, trained):
    _, result = trained
    duckdb.sql("SELECT 1 AS x").write_parquet(str(tmp_path / "features.parquet"))
    monkeypatch.setattr(train, "run_training", lambda f, **k: replace(result, beats_baseline=True))
    assert train.main(["--data-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "ERROR" not in out
    assert f"selected: {result.selected}" in out


def test_run_training_with_recency_candidate(tmp_path):
    cands = (*CANDIDATES, "lightgbm_recent")
    result = train.run_training(
        _synthetic_features().copy(),
        gap_days=0,
        reports_dir=tmp_path / "reports",
        models_dir=tmp_path / "models",
        tracking_uri=_uri(tmp_path),
        candidates=cands,
    )
    t = result.table
    for split in ("validate", "test"):
        assert ((t["model"] == "lightgbm_recent") & (t["split"] == split)).sum() == 1
    val = t[(t["split"] == "validate") & ~t["model"].str.contains("isotonic")]
    best = val.sort_values("pr_auc", ascending=False)["model"].iloc[0]
    assert result.selected == best or val["pr_auc"].nunique() < len(val)
    mlflow.set_tracking_uri(_uri(tmp_path))
    runs = mlflow.search_runs(experiment_names=["ttc-delay"])
    nested = runs[runs["tags.mlflow.parentRunId"].notna()]
    assert set(nested["tags.mlflow.runName"]) == {f"{m}-gap0d" for m in cands}
    rec = nested[nested["tags.mlflow.runName"] == "lightgbm_recent-gap0d"].iloc[0]
    assert rec["params.recency_half_life_years"] == "2"
