"""Train the delay models on 2018-2023, compare them on 2024, report 2025+, save the winner.

Everything that is chosen (alert threshold, isotonic calibration, the deployed model, and
LightGBM's tree count, which stops on 2023) uses training or validate data only; test labels
are scored, never used to choose.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression

from ttcdelay.evaluate import (
    ALERT_RATE,
    alert_threshold,
    bootstrap_intervals,
    fit_isotonic,
    reliability_table,
    results_markdown,
    results_table,
    rider_summary,
    score,
)
from ttcdelay.features import FEATURE_COLUMNS, SPLITS, history_data_end
from ttcdelay.modeling import (
    LGBM_PARAMS,
    MODEL_LINES,
    MODEL_ORDER,
    RECENCY_HALF_LIFE_YEARS,
    BaselineRate,
    feature_matrix,
    fit_lightgbm,
    make_logistic,
    model_rows,
    recency_weights,
)
from ttcdelay.plots import plot_calibration

EXPERIMENT = "ttc-delay"
EXIT_NOT_BETTER = 3
DEFAULT_CANDIDATES = ("baseline", "logistic", "lightgbm")
RECENCY_CANDIDATE = "lightgbm_recent"
EVAL_SPLITS = ("validate", "test")
_ALERT_KEYS = ("alert_rate", "precision", "recall")
_INTERVAL_KEYS = ("pr_auc_low", "pr_auc_high", "diff_low", "diff_high")
_TRAIN_YEARS = next(f"{first}-{last}" for name, first, last in SPLITS if name == "train")


def features_path(data_dir: Path, gap_days: int) -> Path:
    """Feature table written by ``ttc-features`` for this publication lag."""
    name = f"features_gap{gap_days}d.parquet" if gap_days > 0 else "features.parquet"
    return Path(data_dir) / name


@dataclass
class TrainingResult:
    table: pd.DataFrame
    selected: str
    threshold: float
    summary: str
    models: dict[str, object]
    calibrators: dict[str, IsotonicRegression]
    beats_baseline: bool
    bundle_path: Path
    results_md: Path
    figure: Path


def _fit(name: str, X: pd.DataFrame, y: np.ndarray, dates: pd.Series):
    if name == "baseline":
        return BaselineRate().fit(X, y)
    if name == "logistic":
        return make_logistic().fit(X, y)
    if name == "lightgbm":
        return fit_lightgbm(X, y, dates.dt.year)
    if name == "lightgbm_recent":
        return fit_lightgbm(X, y, dates.dt.year, sample_weight=recency_weights(dates))
    raise ValueError(f"unknown candidate {name!r}; known: {list(DEFAULT_CANDIDATES)}")


def _model_params(name: str, model) -> dict:
    """Parameters worth recording for a fitted candidate (scalars only)."""
    if name == "baseline":
        return {"cells": len(model.cell_rate_), "grouping": "line x hour x weekday"}
    if name == "logistic":
        params = model.named_steps["clf"].get_params()
        return {k: v for k, v in params.items() if isinstance(v, str | int | float | bool)}
    params = {
        **LGBM_PARAMS,
        "n_estimators": int(model.n_estimators),
        "stopping_iteration_": int(model.stopping_iteration_),
    }
    if name == "lightgbm_recent":
        params["recency_half_life_years"] = RECENCY_HALF_LIFE_YEARS
    return params


def _select(validate_rows: list[dict]) -> str:
    """Highest validate PR-AUC; ties go to the simpler model (earlier in ``MODEL_ORDER``)."""
    scored = [r for r in validate_rows if not math.isnan(r["pr_auc"])]
    best = min(scored, key=lambda r: (-r["pr_auc"], MODEL_ORDER.index(r["model"])))
    return best["model"]


def _calibration_title(selected: str, test_row: dict) -> str:
    ratio = test_row["mean_pred"] / test_row["base_rate"]
    if ratio < 0.9:
        return f"{selected} under-predicts delays in 2025–26 before recalibration"
    if ratio > 1.1:
        return f"{selected} over-predicts delays in 2025–26 before recalibration"
    return f"{selected} is well calibrated on 2025–26"


def save_bundle(path: Path, bundle: dict) -> Path:
    """Write ``bundle`` with joblib to a temp file, then atomically replace ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(bundle, tmp)
    os.replace(tmp, path)
    return path


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def _artifact_location(tracking_uri: str) -> str | None:
    """Keep artifacts beside a SQLite tracking DB (MLflow would otherwise use ./mlruns)."""
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    db = Path(tracking_uri[len(prefix) :]).resolve()
    return (db.parent / "mlartifacts").as_uri()


def _finite_metrics(prefix: str, row: dict) -> dict[str, float]:
    out = {}
    for k, v in row.items():
        if k in ("model", "split") or v is None:
            continue
        v = float(v)
        if math.isfinite(v):
            out[f"{prefix}_{k}"] = v
    return out


def _log_mlflow(
    tracking_uri: str,
    gap_days: int,
    parent_params: dict,
    artifacts: list[Path],
    children: dict[str, tuple[dict, list[dict]]],
) -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=_artifact_location(tracking_uri))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"train-gap{gap_days}d"):
        mlflow.log_params(parent_params)
        for path in artifacts:
            mlflow.log_artifact(str(path))
        for name, (params, rows) in children.items():
            with mlflow.start_run(run_name=f"{name}-gap{gap_days}d", nested=True):
                mlflow.log_params(params)
                metrics: dict[str, float] = {}
                for row in rows:
                    metrics.update(_finite_metrics(row["split"], row))
                mlflow.log_metrics(metrics)


def run_training(
    features: pd.DataFrame,
    gap_days: int,
    reports_dir: Path,
    models_dir: Path,
    tracking_uri: str,
    candidates: tuple[str, ...] = DEFAULT_CANDIDATES,
) -> TrainingResult:
    """Fit, score, select, write reports, save the bundle and log to MLflow."""
    if "baseline" not in candidates:
        raise ValueError("candidates must include 'baseline' (every model is compared with it)")
    reports_dir, models_dir = Path(reports_dir), Path(models_dir)
    rows = model_rows(features)
    parts = {name: rows[rows["split"] == name] for name in ("train", *EVAL_SPLITS)}
    train = parts["train"]
    X_train, y_train = feature_matrix(train), train["hit"].to_numpy()
    X = {s: feature_matrix(parts[s]) for s in EVAL_SPLITS}
    y = {s: parts[s]["hit"].to_numpy() for s in EVAL_SPLITS}
    days = {s: parts[s]["service_date"].to_numpy() for s in EVAL_SPLITS}

    models: dict[str, object] = {}
    preds: dict[str, dict[str, np.ndarray]] = {}
    for name in candidates:
        models[name] = _fit(name, X_train, y_train, train["date"])
        preds[name] = {s: models[name].predict_proba(X[s])[:, 1] for s in EVAL_SPLITS}

    thresholds: dict[str, float] = {}
    calibrators: dict[str, IsotonicRegression] = {}
    raw_rows: dict[str, list[dict]] = {}
    table_rows: list[dict] = []
    for name in candidates:
        thr = alert_threshold(preds[name]["validate"])
        thresholds[name] = thr
        raw_rows[name] = []
        for s in EVAL_SPLITS:
            row = {
                "model": name,
                "split": s,
                **score(y[s], preds[name][s], thr),
                **bootstrap_intervals(y[s], preds[name][s], preds["baseline"][s], days[s]),
            }
            raw_rows[name].append(row)
        calibrators[name] = fit_isotonic(preds[name]["validate"], y["validate"])
        p_iso = calibrators[name].predict(preds[name]["test"])
        iso_row = {"model": f"{name} + isotonic", "split": "test", **score(y["test"], p_iso, thr)}
        # Deployed alerts compare the raw score with the raw threshold (see bundle_predict),
        # so the alert metrics are the raw model's; isotonic changes the probabilities only.
        raw_test = raw_rows[name][1]
        iso_row.update({k: raw_test[k] for k in _ALERT_KEYS})
        table_rows += [*raw_rows[name], iso_row]

    table = results_table(table_rows)
    selected = _select([raw_rows[n][0] for n in candidates])
    sel_val, sel_test = raw_rows[selected]
    beats_baseline = selected != "baseline" and sel_val["diff_low"] > 0
    summary = rider_summary(selected, sel_test)

    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / f"results_gap{gap_days}d.csv"
    md_path = reports_dir / f"results_gap{gap_days}d.md"
    table.to_csv(csv_path, index=False, encoding="utf-8")
    md_path.write_text(
        results_markdown(table, summary, title=f"Model results, gap {gap_days} days"),
        encoding="utf-8",
    )
    tables = {s: {n: reliability_table(y[s], preds[n][s]) for n in candidates} for s in EVAL_SPLITS}
    figure = reports_dir / "figures" / f"calibration_gap{gap_days}d.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    plot_calibration(tables, figure, _calibration_title(selected, sel_test))

    data_end = history_data_end(features).date().isoformat()
    bundle_path = save_bundle(
        models_dir / f"model_gap{gap_days}d.joblib",
        {
            "model": models[selected],
            "calibrator": calibrators[selected],
            "model_name": selected,
            "gap_days": gap_days,
            "data_end": data_end,
            "feature_columns": list(FEATURE_COLUMNS),
            "threshold": thresholds[selected],
            "alert_rate": ALERT_RATE,
            "train_years": _TRAIN_YEARS,
            "metrics": {"validate": dict(sel_val), "test": dict(sel_test)},
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "lines": list(MODEL_LINES),
            "versions": _versions(),
        },
    )

    _log_mlflow(
        tracking_uri,
        gap_days,
        {
            "gap_days": gap_days,
            "data_end": data_end,
            "alert_rate": ALERT_RATE,
            "selected": selected,
        },
        [md_path, csv_path, figure, bundle_path],
        {n: (_model_params(n, models[n]), raw_rows[n]) for n in candidates},
    )

    return TrainingResult(
        table=table,
        selected=selected,
        threshold=thresholds[selected],
        summary=summary,
        models=models,
        calibrators=calibrators,
        beats_baseline=bool(beats_baseline),
        bundle_path=bundle_path,
        results_md=md_path,
        figure=figure,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttc-train", description=__doc__)
    parser.add_argument("--gap-days", type=int, default=0, help="history publication lag in days")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument(
        "--recency", action="store_true", help="add the recency-weighted LightGBM candidate"
    )
    args = parser.parse_args(argv)

    path = features_path(args.data_dir, args.gap_days)
    if not path.exists():
        print(f"ERROR: {path} not found - run ttc-features --gap-days {args.gap_days} first")
        return 1
    candidates = DEFAULT_CANDIDATES + ((RECENCY_CANDIDATE,) if args.recency else ())
    try:
        features = duckdb.read_parquet(str(path)).df()
        result = run_training(
            features,
            gap_days=args.gap_days,
            reports_dir=args.reports_dir,
            models_dir=args.models_dir,
            tracking_uri=args.tracking_uri,
            candidates=candidates,
        )
    except (ValueError, KeyError, duckdb.Error) as exc:
        print(f"ERROR: {exc}")
        return 1

    title = f"Model results, gap {args.gap_days} days"
    print(results_markdown(result.table, result.summary, title))
    print(f"selected: {result.selected}")
    print(f"alert threshold (raw score, top {ALERT_RATE:.0%} of 2024): {result.threshold:.4f}")
    print(f"beats baseline: {result.beats_baseline}")
    print(f"results: {result.results_md}")
    print(f"figure: {result.figure}")
    print(f"bundle: {result.bundle_path}")
    print(f"mlflow: {args.tracking_uri} (experiment {EXPERIMENT})")
    if not result.beats_baseline:
        print(f"ERROR: {result.selected} does not beat the baseline on validate PR-AUC")
        return EXIT_NOT_BETTER
    return 0


if __name__ == "__main__":
    sys.exit(main())
