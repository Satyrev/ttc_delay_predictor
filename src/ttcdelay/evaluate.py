"""Metrics, alert threshold, calibration and the results table for the delay models."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from ttcdelay.modeling import MODEL_ORDER

ALERT_RATE = 0.10
N_BINS = 10
N_BOOT = 500

COLUMNS = [
    "model", "split", "n", "base_rate", "pr_auc", "pr_auc_low", "pr_auc_high",
    "diff_low", "diff_high", "lift", "roc_auc", "brier", "log_loss", "mean_pred",
    "alert_rate", "precision", "recall",
]  # fmt: skip
_PERCENT = ("base_rate", "mean_pred", "alert_rate", "precision", "recall")
_FOUR = ("pr_auc", "pr_auc_low", "pr_auc_high", "diff_low", "diff_high", "roc_auc",
         "brier", "log_loss")  # fmt: skip
_ISOTONIC = " + isotonic"


def alert_threshold(p_validate: np.ndarray, rate: float = ALERT_RATE) -> float:
    """Score of the k-th highest prediction, k = ceil(rate x n); ``p >= threshold`` flags them."""
    p = np.asarray(p_validate, dtype=float)
    k = min(max(1, math.ceil(round(rate * len(p), 9))), len(p))
    return float(np.sort(p)[::-1][k - 1])


def score(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    n = len(y)
    positives = int((y == 1).sum())
    base_rate = positives / n
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    flagged = p >= threshold
    n_flagged = int(flagged.sum())
    hits = int((flagged & (y == 1)).sum())
    pr_auc = float(average_precision_score(y, p)) if positives else math.nan
    return {
        "n": n,
        "base_rate": float(base_rate),
        "mean_pred": float(p.mean()),
        "pr_auc": pr_auc,
        "lift": pr_auc / base_rate if positives else math.nan,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < positives < n else math.nan,
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "alert_rate": n_flagged / n,
        "precision": hits / n_flagged if n_flagged else math.nan,
        "recall": hits / positives if positives else math.nan,
    }


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"], n_bins, duplicates="drop", labels=False)
    out = df.groupby("bin", as_index=False).agg(
        n=("y", "size"), mean_pred=("p", "mean"), frac_pos=("y", "mean")
    )
    out["bin"] = out["bin"].astype(int)
    return out


def fit_isotonic(p_validate: np.ndarray, y_validate: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    iso.fit(np.asarray(p_validate, dtype=float), np.asarray(y_validate))
    return iso


def bootstrap_intervals(
    y: np.ndarray,
    p: np.ndarray,
    p_baseline: np.ndarray,
    groups,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, float]:
    """95% intervals for PR-AUC and for its difference from the baseline, resampling groups."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    p_baseline = np.asarray(p_baseline, dtype=float)
    codes, _ = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes))[:-1]
    members = np.split(order, bounds)
    same = p is p_baseline or np.array_equal(p, p_baseline)
    rng = np.random.default_rng(seed)
    aps, diffs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        yb = y[idx]
        if not yb.any():
            continue
        ap = average_precision_score(yb, p[idx])
        aps.append(ap)
        diffs.append(0.0 if same else ap - average_precision_score(yb, p_baseline[idx]))
    if len(aps) < n_boot / 2:
        return dict.fromkeys(("pr_auc_low", "pr_auc_high", "diff_low", "diff_high"), math.nan)
    lo, hi = np.percentile(aps, [2.5, 97.5])
    dlo, dhi = np.percentile(diffs, [2.5, 97.5])
    return {
        "pr_auc_low": float(lo),
        "pr_auc_high": float(hi),
        "diff_low": float(dlo),
        "diff_high": float(dhi),
    }


def _sort_key(row: pd.Series) -> tuple:
    base = row["model"].removesuffix(_ISOTONIC)
    pos = MODEL_ORDER.index(base) if base in MODEL_ORDER else len(MODEL_ORDER)
    return (0 if row["split"] == "validate" else 1, pos, base, row["model"] != base)


def results_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    keys = df.apply(_sort_key, axis=1)
    df = df.iloc[sorted(range(len(df)), key=keys.__getitem__)]
    return df.reset_index(drop=True)


def _cell(col: str, v) -> str:
    if col in ("model", "split"):
        return str(v)
    if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
        return ""
    if col == "n":
        return f"{int(v):,}"
    if col in _PERCENT:
        return f"{v * 100:.1f}%"
    if col == "lift":
        return f"{v:.2f}"
    return f"{v:.4f}"


def results_markdown(table: pd.DataFrame, summary: str, title: str = "Model results") -> str:
    head = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    body = [
        "| " + " | ".join(_cell(c, v) for c, v in row.items()) + " |" for _, row in table.iterrows()
    ]
    return f"# {title}\n\n{summary}\n\n" + "\n".join([head, rule, *body]) + "\n"


def rider_summary(model: str, test_row: dict) -> str:
    return (
        f"Warning on the riskiest {test_row['alert_rate']:.0%} of line-hours in 2025–26, "
        f"{test_row['precision']:.0%} of warnings were followed by a 10+ minute delay "
        f"(the base rate is {test_row['base_rate']:.1%}), and the warnings caught "
        f"{test_row['recall']:.0%} of all line-hours with such a delay. Model: {model}."
    )
