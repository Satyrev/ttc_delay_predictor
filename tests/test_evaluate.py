import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from ttcdelay.evaluate import (
    alert_threshold,
    bootstrap_intervals,
    fit_isotonic,
    reliability_table,
    results_markdown,
    results_table,
    rider_summary,
    score,
)


def test_alert_threshold_flags_top_share():
    p = np.arange(100) / 100
    thr = alert_threshold(p, 0.10)
    assert thr == 0.90
    assert (p >= thr).sum() == 10


def test_score_known_values():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.3, 0.1])
    s = score(y, p, 0.85)
    assert s["n"] == 4
    assert s["base_rate"] == 0.5
    assert s["alert_rate"] == 0.25
    assert s["precision"] == 1.0
    assert s["recall"] == 0.5
    assert s["brier"] == pytest.approx((0.01 + 0.64 + 0.49 + 0.01) / 4)
    assert s["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert s["lift"] == pytest.approx(s["pr_auc"] / 0.5)


def test_score_precision_nan_when_nothing_flagged():
    s = score(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.3, 0.1]), 2.0)
    assert s["alert_rate"] == 0
    assert np.isnan(s["precision"])


def test_reliability_table_bins():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.9, 1000)
    y = (rng.uniform(size=1000) < p).astype(int)
    t = reliability_table(y, p)
    assert len(t) == 10
    assert t["n"].sum() == 1000
    assert t["mean_pred"].is_monotonic_increasing
    assert ((t["frac_pos"] - t["mean_pred"]).abs() < 0.15).all()


def test_fit_isotonic_raises_underpredicted_scores():
    rng = np.random.default_rng(0)
    p = np.full(5000, 0.04)
    y = (rng.uniform(size=5000) < 0.08).astype(int)
    iso = fit_isotonic(p, y)
    assert abs(iso.predict(p).mean() - 0.08) < 0.01


def _rows():
    base = {
        "n": 10,
        "base_rate": 0.1,
        "pr_auc": 0.2,
        "lift": 2.0,
        "roc_auc": 0.6,
        "brier": 0.05,
        "log_loss": 0.2,
        "mean_pred": 0.1,
        "alert_rate": 0.1,
        "precision": 0.2,
        "recall": 0.3,
        "pr_auc_low": 0.1,
        "pr_auc_high": 0.3,
        "diff_low": 0.0,
        "diff_high": 0.0,
    }
    names = ["lightgbm", "baseline", "logistic"]
    rows = [{"model": m, "split": s, **base} for s in ("test", "validate") for m in names]
    iso = {k: v for k, v in base.items() if not k.startswith(("pr_auc_", "diff_"))}
    iso.update(alert_rate=np.nan, precision=np.nan, recall=np.nan)
    rows.append({"model": "baseline + isotonic", "split": "test", **iso})
    return rows


def test_results_table_has_base_rate_and_lift_per_row():
    t = results_table(_rows())
    assert np.isfinite(t["base_rate"]).all() and np.isfinite(t["lift"]).all()
    assert list(t["split"][:3]) == ["validate"] * 3
    assert list(t["model"][:3]) == ["baseline", "logistic", "lightgbm"]
    test = t[t["split"] == "test"]
    assert list(test["model"]) == ["baseline", "baseline + isotonic", "logistic", "lightgbm"]
    iso = t[t["model"].str.endswith("isotonic")].iloc[0]
    assert np.isnan(iso["pr_auc_low"]) and np.isnan(iso["precision"])
    assert list(t.index) == list(range(len(t)))


def _groups_data(seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(200), 50)
    p_base = rng.uniform(size=g.size)
    y = (rng.uniform(size=g.size) < 0.1 + 0.2 * p_base).astype(int)
    return g, y, p_base


def test_bootstrap_intervals_by_group():
    g, y, pb = _groups_data()
    same = bootstrap_intervals(y, pb, pb, groups=g)
    assert same["diff_low"] <= 0 <= same["diff_high"]
    est = average_precision_score(y, pb)
    assert same["pr_auc_low"] <= est <= same["pr_auc_high"]
    rng = np.random.default_rng(1)
    better = np.clip(y * 0.5 + rng.uniform(size=y.size) * 0.5, 0, 1)
    out = bootstrap_intervals(y, better, pb, groups=g)
    assert out["diff_low"] > 0
    assert out == bootstrap_intervals(y, better, pb, groups=g)


def test_bootstrap_baseline_diff_is_zero():
    g, y, pb = _groups_data()
    out = bootstrap_intervals(y, pb, pb, groups=g)
    assert (out["diff_low"], out["diff_high"]) == (0.0, 0.0)


def test_rider_summary_copy():
    s = rider_summary(
        "lightgbm",
        {"alert_rate": 0.1, "precision": 0.21, "base_rate": 0.062, "recall": 0.34},
    )
    assert s == (
        "Warning on the riskiest 10% of line-hours in 2025–26, 21% of warnings were "
        "followed by a 10+ minute delay (the base rate is 6.2%), and the warnings "
        "caught 34% of all line-hours with such a delay. Model: lightgbm."
    )


def test_results_markdown_formats():
    t = results_table(_rows())
    md = results_markdown(t, "Summary text.", title="Model results (gap 0 days)")
    assert md.startswith("# Model results (gap 0 days)\n\nSummary text.\n\n| model |")
    assert "10.0%" in md and "0.2000" in md and "2.00" in md
    row = [ln for ln in md.splitlines() if "isotonic" in ln][0]
    assert "|  |" in row
    assert isinstance(t, pd.DataFrame)
