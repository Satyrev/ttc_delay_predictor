"""Modelling helpers for the TTC delay predictor: splits, feature matrix and the baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ttcdelay.features import FEATURE_COLUMNS, HISTORY_COLUMNS, SPLITS
from ttcdelay.grid import LINES

RANDOM_STATE = 0
# Simplicity order, used to break ties when picking the deployed model.
MODEL_ORDER = ("baseline", "logistic", "lightgbm", "lightgbm_recent")
# Line 3 closed in 2023 and is never served, so it is neither fitted nor scored.
MODEL_LINES = ("1", "2", "4")


def assign_split(date: pd.Series) -> pd.Series:
    """Split name by calendar year of ``date``; ``None`` for years outside ``SPLITS``."""
    year = date.dt.year
    names = np.full(len(date), None, dtype=object)
    for name, first, last in SPLITS:
        names[year.between(first, last).to_numpy()] = name
    return pd.Series(names, index=date.index, dtype=object)


def model_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` with only rows that have a split and a line in ``MODEL_LINES``."""
    out = df.copy()
    out["split"] = assign_split(out["date"])
    keep = out["split"].notna() & out["line"].isin(MODEL_LINES)
    return out[keep]


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Exactly ``FEATURE_COLUMNS``, in order, with ``line`` categories fixed to ``LINES``."""
    X = df[list(FEATURE_COLUMNS)].copy()
    X["line"] = X["line"].astype(pd.CategoricalDtype(categories=list(LINES)))
    return X


class BaselineRate(ClassifierMixin, BaseEstimator):
    """Historical hit rate per (line, hour, weekday), falling back to line, then global."""

    def fit(self, X: pd.DataFrame, y) -> BaselineRate:
        d = pd.DataFrame(
            {
                "line": np.asarray(X["line"].astype(str)),
                "hour": np.asarray(X["hour"]),
                "weekday": np.asarray(X["weekday"]),
                "y": np.asarray(y, dtype="float64"),
            }
        )
        self.cell_rate_ = {
            (str(k[0]), int(k[1]), int(k[2])): float(v)
            for k, v in d.groupby(["line", "hour", "weekday"])["y"].mean().items()
        }
        self.line_rate_ = {str(k): float(v) for k, v in d.groupby("line")["y"].mean().items()}
        self.global_rate_ = float(d["y"].mean())
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        lines = X["line"].astype(str).tolist()
        cells = zip(lines, X["hour"].astype(int), X["weekday"].astype(int), strict=True)
        p = np.array(
            [
                self.cell_rate_.get(
                    (line, hour, weekday),
                    self.line_rate_.get(line, self.global_rate_),
                )
                for line, hour, weekday in cells
            ]
        )
        return np.column_stack([1 - p, p])


DAYS_SINCE_MAJOR_CAP = 365
_CATEGORICAL = ("line", "hour", "weekday", "month")

LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "n_estimators": 2000,
    "random_state": RANDOM_STATE,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 100
STOPPING_YEAR = 2023
RECENCY_HALF_LIFE_YEARS = 2


def recency_weights(
    date: pd.Series, last_year: int = STOPPING_YEAR, half_life: float = RECENCY_HALF_LIFE_YEARS
) -> np.ndarray:
    """Sample weight ``0.5 ** ((last_year - year) / half_life)``: 1 in ``last_year``, halving
    every ``half_life`` years back. Years after ``last_year`` get weights above 1."""
    years = date.dt.year.to_numpy(dtype="float64")
    return 0.5 ** ((last_year - years) / half_life)


def _log1p_capped(x):
    """log(1 + x) with x clipped to [0, DAYS_SINCE_MAJOR_CAP]. Module-level so it pickles."""
    return np.log1p(np.clip(x, 0, DAYS_SINCE_MAJOR_CAP))


def make_logistic() -> Pipeline:
    """Logistic regression on one-hot categoricals plus imputed, scaled numerics.

    alpha=1.0 (equivalent to the old C=1.0).

    No ``class_weight``: weighting would distort the predicted probabilities.
    """
    numeric = [c for c in FEATURE_COLUMNS if c not in _CATEGORICAL and c != "days_since_major"]
    prep = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(_CATEGORICAL)),
            (
                "days_since_major",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        (
                            "log",
                            FunctionTransformer(_log1p_capped, feature_names_out="one-to-one"),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                ["days_since_major"],
            ),
            (
                "numeric",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric,
            ),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(alpha=1.0, max_iter=2000, random_state=RANDOM_STATE)
    return Pipeline([("prep", prep), ("clf", clf)])


def fit_lightgbm(X_train, y_train, train_years: pd.Series, sample_weight=None):
    """LightGBM with its tree count chosen on ``STOPPING_YEAR``, then refitted on all rows.

    Never sees validate data: it stops early on the last training year (held out from the
    earlier years), then refits on every training row with the stopping iteration scaled by
    the extra rows. ``stopping_iteration_`` on the result is the inner best iteration.
    """
    import lightgbm as lgb

    years = np.asarray(train_years)
    stop = years == STOPPING_YEAR
    inner = years < STOPPING_YEAR
    if not stop.any() or not inner.any():
        raise ValueError(
            f"fit_lightgbm needs training rows both before and in the stopping year "
            f"{STOPPING_YEAR}; got {int(inner.sum())} before and {int(stop.sum())} in it"
        )
    y = np.asarray(y_train)
    w = None if sample_weight is None else np.asarray(sample_weight)
    first = lgb.LGBMClassifier(**LGBM_PARAMS)
    first.fit(
        X_train[inner],
        y[inner],
        sample_weight=None if w is None else w[inner],
        eval_X=X_train[stop],
        eval_y=y[stop],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    best = max(1, int(first.best_iteration_))
    n_trees = max(1, round(best * len(y) / int(inner.sum())))
    final = lgb.LGBMClassifier(**{**LGBM_PARAMS, "n_estimators": n_trees})
    final.fit(X_train, y, sample_weight=w)
    final.stopping_iteration_ = best
    return final


def bundle_predict(
    bundle: dict, X: pd.DataFrame, calibrated: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Probability and alert for each row of ``X``, from a saved model bundle.

    The alert compares the *raw* score with ``bundle["threshold"]`` (chosen on raw validate
    scores). With ``calibrated=True`` (the default) the probability is the isotonic-calibrated
    score; with ``calibrated=False`` it is the raw model probability. The API serves the raw
    probability (``calibrated=False``): it is calibrated on 2025-26 data and always agrees with
    the alert, whereas the 2024 isotonic map is kept only for comparison. Rows on a line outside
    ``bundle["lines"]`` or with any ``HISTORY_COLUMNS`` value missing (stale history) are
    refused: probability NaN, alert False, and the model never sees them. ``line`` may be
    given as int or str; it is normalised to str (on a copy) before both checks and prediction.
    """
    X = X.assign(line=X["line"].astype(str))
    n = len(X)
    probability = np.full(n, np.nan, dtype="float64")
    alert = np.zeros(n, dtype=bool)
    ok = (X["line"].isin(bundle["lines"]) & X[list(HISTORY_COLUMNS)].notna().all(axis=1)).to_numpy()
    if ok.any():
        raw = bundle["model"].predict_proba(feature_matrix(X[ok]))[:, 1]
        probability[ok] = bundle["calibrator"].predict(raw) if calibrated else raw
        alert[ok] = raw >= bundle["threshold"]
    return probability, alert
