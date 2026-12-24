import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import is_classifier
from sklearn.metrics import average_precision_score

from ttcdelay.features import FEATURE_COLUMNS
from ttcdelay.grid import LINES
from ttcdelay.modeling import (
    EARLY_STOPPING_ROUNDS,
    STOPPING_YEAR,
    BaselineRate,
    assign_split,
    feature_matrix,
    fit_lightgbm,
    make_logistic,
    model_rows,
    recency_weights,
)


def test_assign_split_by_calendar_year():
    dates = pd.Series(
        pd.to_datetime(
            ["2017-12-31", "2018-01-01", "2023-12-31", "2024-06-01", "2025-01-01", "2026-10-31"]
        )
    )
    got = assign_split(dates)
    assert list(got) == [None, "train", "train", "validate", "test", "test"]
    assert got.dtype == object


def test_model_rows_drops_line_3_and_pre_2018():
    dates = pd.to_datetime([f"{y}-06-01" for y in range(2017, 2026)])
    df = pd.concat([pd.DataFrame({"line": line, "date": dates}) for line in LINES])
    out = model_rows(df)
    assert "3" not in set(out["line"])
    assert out["date"].min().year >= 2018
    assert set(out["split"]) <= {"train", "validate", "test"}
    assert len(out) == 3 * 8
    assert "split" not in df.columns


def test_feature_matrix_has_exactly_feature_columns(synthetic_features):
    before = synthetic_features.copy()
    X = feature_matrix(synthetic_features)
    assert list(X.columns) == list(FEATURE_COLUMNS)
    for col in ("hit", "max_delay", "date", "service_date"):
        assert col not in X.columns
    pd.testing.assert_frame_equal(synthetic_features, before)


def test_feature_matrix_line_categories_are_fixed(synthetic_features):
    X = feature_matrix(synthetic_features[synthetic_features["line"] == "2"])
    assert list(X["line"].cat.categories) == list(LINES)


def test_baseline_rate_uses_cell_then_line_then_global():
    train = pd.DataFrame(
        {
            "line": ["1"] * 4 + ["2"] * 2,
            "hour": [8] * 4 + [9] * 2,
            "weekday": [1] * 4 + [3] * 2,
        }
    )
    y = pd.Series([1, 0, 0, 0, 1, 1])
    model = BaselineRate().fit(train, y)
    new = pd.DataFrame(
        {"line": ["1", "2", "4"], "hour": [8, 10, 5], "weekday": [1, 2, 4]},
    )
    proba = model.predict_proba(new)
    assert proba.shape == (3, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_allclose(proba[:, 1], [0.25, 1.0, 0.5])
    assert list(model.classes_) == [0, 1]


def test_baseline_rate_round_trips_through_joblib(tmp_path):
    X = pd.DataFrame({"line": ["1", "1"], "hour": [8, 8], "weekday": [1, 1]})
    model = BaselineRate().fit(X, pd.Series([1, 0]))
    joblib.dump(model, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    np.testing.assert_allclose(again.predict_proba(X), model.predict_proba(X))


def test_baseline_rate_is_a_recognised_classifier():
    assert is_classifier(BaselineRate())


def _train_val(df):
    rows = model_rows(df)
    train, val = rows[rows["split"] == "train"], rows[rows["split"] == "validate"]
    return train, val


def _fit_lgbm(train):
    return fit_lightgbm(feature_matrix(train), train["hit"], train["date"].dt.year)


def test_logistic_and_lightgbm_beat_baseline_on_synthetic(synthetic_features):
    train, val = _train_val(synthetic_features)
    X_tr, X_va = feature_matrix(train), feature_matrix(val)
    base = BaselineRate().fit(X_tr, train["hit"])
    logit = make_logistic().fit(X_tr, train["hit"])
    lgbm = _fit_lgbm(train)
    scores = {
        name: average_precision_score(val["hit"], m.predict_proba(X_va)[:, 1])
        for name, m in (("baseline", base), ("logistic", logit), ("lightgbm", lgbm))
    }
    print(scores)
    assert scores["logistic"] > scores["baseline"]
    assert scores["lightgbm"] > scores["baseline"]


def test_logistic_handles_nan_features(synthetic_features):
    train, val = _train_val(synthetic_features)
    model = make_logistic().fit(feature_matrix(train), train["hit"])
    X = feature_matrix(val.head(50))
    X[["temp_c", "days_since_major", "line_hour_rate_7d"]] = np.nan
    p = model.predict_proba(X)[:, 1]
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()


def test_models_predict_on_unseen_line_mix(synthetic_features):
    train, val = _train_val(synthetic_features)
    X_tr = feature_matrix(train)
    logit = make_logistic().fit(X_tr, train["hit"])
    lgbm = _fit_lgbm(train)
    X3 = feature_matrix(val.head(40).assign(line="3"))
    for model in (logit, lgbm):
        p = model.predict_proba(X3)[:, 1]
        assert np.isfinite(p).all()


def test_lightgbm_is_deterministic(synthetic_features):
    train, val = _train_val(synthetic_features)
    X_va = feature_matrix(val)
    a, b = _fit_lgbm(train), _fit_lgbm(train)
    assert a.stopping_iteration_ == b.stopping_iteration_
    assert np.array_equal(a.predict_proba(X_va), b.predict_proba(X_va))


def test_lightgbm_stops_on_last_train_year(synthetic_features):
    train, _ = _train_val(synthetic_features)
    model = _fit_lgbm(train)
    n_all = len(train)
    n_inner = int((train["date"].dt.year < STOPPING_YEAR).sum())
    assert model.stopping_iteration_ >= 1
    assert model.n_estimators == max(1, round(model.stopping_iteration_ * n_all / n_inner))
    assert EARLY_STOPPING_ROUNDS == 100


def test_lightgbm_needs_rows_on_both_sides_of_stopping_year(synthetic_features):
    train, _ = _train_val(synthetic_features)
    X, y, years = feature_matrix(train), train["hit"], train["date"].dt.year
    with pytest.raises(ValueError, match="stopping"):
        fit_lightgbm(
            X[years < STOPPING_YEAR], y[years < STOPPING_YEAR], years[years < STOPPING_YEAR]
        )
    with pytest.raises(ValueError, match="stopping"):
        fit_lightgbm(
            X[years == STOPPING_YEAR], y[years == STOPPING_YEAR], years[years == STOPPING_YEAR]
        )


def test_recency_weights():
    dates = pd.Series(pd.to_datetime(["2023-06-01", "2021-01-01", "2018-12-31"]))
    got = recency_weights(dates)
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, [1.0, 0.5, 0.5**2.5])
