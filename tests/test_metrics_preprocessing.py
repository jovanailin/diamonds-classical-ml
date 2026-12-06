import numpy as np
import pytest
from sklearn import metrics as skm

from diamonds_ml import (
    StandardScaler,
    accuracy,
    confusion_matrix,
    cross_val_score,
    kfold_indices,
    mae,
    macro_f1,
    precision_recall_f1,
    r2_score,
    rmse,
    train_test_split,
)


def test_classification_metrics_by_hand():
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 1, 0, 1, 1, 0, 1, 1])
    assert accuracy(y_true, y_pred) == 6 / 8
    np.testing.assert_array_equal(confusion_matrix(y_true, y_pred), [[2, 1], [1, 4]])
    precision, recall, f1 = precision_recall_f1(y_true, y_pred)
    np.testing.assert_allclose(precision, [2 / 3, 4 / 5])
    np.testing.assert_allclose(recall, [2 / 3, 4 / 5])
    assert macro_f1(y_true, y_pred) == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_classification_metrics_match_sklearn(rng):
    y_true = rng.integers(0, 3, 200)
    y_pred = np.where(rng.random(200) < 0.6, y_true, rng.integers(0, 3, 200))
    np.testing.assert_array_equal(
        confusion_matrix(y_true, y_pred, 3), skm.confusion_matrix(y_true, y_pred)
    )
    assert macro_f1(y_true, y_pred, 3) == pytest.approx(
        skm.f1_score(y_true, y_pred, average="macro")
    )


def test_class_never_predicted_counts_as_zero_f1():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 1, 1])  # the majority-style baseline
    assert macro_f1(y_true, y_pred) == pytest.approx(
        skm.f1_score(y_true, y_pred, average="macro", zero_division=0)
    )


def test_regression_metrics_match_sklearn(rng):
    y = rng.normal(size=100)
    p = y + rng.normal(scale=0.3, size=100)
    assert rmse(y, p) == pytest.approx(np.sqrt(skm.mean_squared_error(y, p)))
    assert mae(y, p) == pytest.approx(skm.mean_absolute_error(y, p))
    assert r2_score(y, p) == pytest.approx(skm.r2_score(y, p))
    assert r2_score(y, np.full_like(y, y.mean())) == pytest.approx(0.0)


def test_scaler_uses_training_statistics_only():
    X_train = np.array([[1.0, 5.0], [3.0, 5.0]])
    scaler = StandardScaler().fit(X_train)
    np.testing.assert_allclose(scaler.transform(X_train), [[-1, 0], [1, 0]])  # constant column -> 0
    np.testing.assert_allclose(scaler.transform([[5.0, 7.0]]), [[3, 2]])


def test_stratified_split_keeps_class_shares(rng):
    X = rng.normal(size=(1000, 2))
    y = (rng.random(1000) < 0.3).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, seed=1, stratify=y)
    assert len(y_te) == 200 and len(y_tr) == 800
    assert abs(y_te.mean() - y.mean()) < 0.005 and abs(y_tr.mean() - y.mean()) < 0.005
    rows = np.vstack([X_tr, X_te])  # every row exactly once
    assert len(np.unique(rows, axis=0)) == 1000


def test_kfold_covers_every_row_once(rng):
    y = (rng.random(103) < 0.35).astype(int)
    seen = np.zeros(103, dtype=int)
    for train, val in kfold_indices(103, n_splits=5, seed=0, stratify=y):
        assert len(np.intersect1d(train, val)) == 0
        assert len(train) + len(val) == 103
        assert abs(y[val].mean() - y.mean()) < 0.06
        seen[val] += 1
    assert np.all(seen == 1)


def test_cross_val_score_fits_the_scaler_inside_each_fold():
    class MeanOfFirstColumn:  # predicts the training mean of the scaled first column
        def fit(self, X, y):
            self.m = X[:, 0].mean()
            return self

        def predict(self, X):
            return np.full(len(X), self.m)

    X = np.arange(20, dtype=float)[:, None]
    scores = cross_val_score(MeanOfFirstColumn, X, np.zeros(20), metric=lambda y, p: p[0])
    # after scaling on the training folds, the training mean is exactly 0
    np.testing.assert_allclose(scores, 0.0, atol=1e-12)
