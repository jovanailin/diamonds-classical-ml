"""Naive Bayes, k-NN and linear regression, by hand and against scikit-learn."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier as SkKNNClassifier
from sklearn.neighbors import KNeighborsRegressor as SkKNNRegressor

from diamonds_ml import (
    GaussianNaiveBayes,
    KNeighborsClassifier,
    KNeighborsRegressor,
    LinearRegression,
    add_bias,
    gradient_descent,
    normal_equation,
    pairwise_distances,
)

# --- naive Bayes ----------------------------------------------------------------


def test_naive_bayes_by_hand():
    X = np.array([[0.0], [2.0], [10.0], [12.0], [14.0]])
    y = np.array([0, 0, 1, 1, 1])
    nb = GaussianNaiveBayes(var_smoothing=0.0).fit(X, y)
    np.testing.assert_allclose(nb.theta_.ravel(), [1.0, 12.0])
    np.testing.assert_allclose(nb.var_.ravel(), [1.0, 8 / 3])
    np.testing.assert_allclose(nb.class_prior_, [0.4, 0.6])
    x = 5.0
    g0 = np.log(0.4) - 0.5 * np.log(2 * np.pi * 1.0) - (x - 1) ** 2 / 2
    g1 = np.log(0.6) - 0.5 * np.log(2 * np.pi * 8 / 3) - (x - 12) ** 2 / (2 * 8 / 3)
    np.testing.assert_allclose(nb.log_discriminant([[x]])[0], [g0, g1])
    assert nb.predict([[x]])[0] == 0


def test_naive_bayes_matches_sklearn(classification_data):
    X_tr, X_te, y_tr, y_te = classification_data
    ours = GaussianNaiveBayes().fit(X_tr, y_tr)
    ref = GaussianNB().fit(X_tr, y_tr)
    np.testing.assert_allclose(ours.theta_, ref.theta_)
    np.testing.assert_allclose(ours.var_, ref.var_)
    np.testing.assert_allclose(ours.predict_proba(X_te), ref.predict_proba(X_te), atol=1e-10)
    np.testing.assert_array_equal(ours.predict(X_te), ref.predict(X_te))


def test_naive_bayes_survives_a_constant_feature(classification_data):
    X_tr, X_te, y_tr, _ = classification_data
    X_tr = np.column_stack([X_tr, np.ones(len(X_tr))])
    X_te = np.column_stack([X_te, np.ones(len(X_te))])
    proba = GaussianNaiveBayes().fit(X_tr, y_tr).predict_proba(X_te)
    assert np.all(np.isfinite(proba))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


# --- k-NN -----------------------------------------------------------------------


def test_distances_by_hand():
    d = pairwise_distances([[0.0, 0.0]], [[3.0, 4.0], [1.0, -1.0]])
    np.testing.assert_allclose(d, [[5.0, np.sqrt(2)]])
    d = pairwise_distances([[0.0, 0.0]], [[3.0, 4.0], [1.0, -1.0]], metric="manhattan")
    np.testing.assert_allclose(d, [[7.0, 2.0]])
    with pytest.raises(ValueError):
        pairwise_distances([[0.0]], [[1.0]], metric="cosine")


@pytest.mark.parametrize("metric,p", [("euclidean", 2), ("manhattan", 1)])
@pytest.mark.parametrize("k", [1, 4, 15])
def test_knn_classifier_matches_sklearn(classification_data, metric, p, k):
    X_tr, X_te, y_tr, _ = classification_data
    ours = KNeighborsClassifier(k, metric=metric, chunk_size=7).fit(X_tr, y_tr)
    ref = SkKNNClassifier(k, p=p, algorithm="brute").fit(X_tr, y_tr)
    np.testing.assert_array_equal(ours.predict(X_te), ref.predict(X_te))
    np.testing.assert_allclose(ours.predict_proba(X_te), ref.predict_proba(X_te))


@pytest.mark.parametrize("k", [1, 10])
def test_knn_regressor_matches_sklearn(regression_data, k):
    X_tr, X_te, y_tr, _ = regression_data
    ours = KNeighborsRegressor(k).fit(X_tr, y_tr)
    ref = SkKNNRegressor(k, algorithm="brute").fit(X_tr, y_tr)
    np.testing.assert_allclose(ours.predict(X_te), ref.predict(X_te))


@pytest.mark.parametrize("k", [1, 3, 10])
def test_k_smallest_equals_a_stable_full_sort(rng, k):
    from diamonds_ml.neighbors import _k_smallest

    d = rng.integers(0, 6, size=(50, 40)).astype(float)  # many tied distances
    values, cols = _k_smallest(d, k)
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    np.testing.assert_array_equal(cols, order)
    np.testing.assert_array_equal(values, np.take_along_axis(d, order, axis=1))


def test_knn_vote_tie_goes_to_smallest_label():
    X = np.array([[0.0], [1.0], [10.0]])
    y = np.array([7, 3, 3])
    knn = KNeighborsClassifier(2).fit(X, y)  # neighbours of 0.4: labels 7 and 3
    assert knn.predict([[0.4]])[0] == 3


def test_one_nearest_neighbour_remembers_the_training_set(classification_data):
    X_tr, _, y_tr, _ = classification_data
    np.testing.assert_array_equal(KNeighborsClassifier(1).fit(X_tr, y_tr).predict(X_tr), y_tr)


# --- linear regression ----------------------------------------------------------


def test_normal_equation_recovers_exact_coefficients(rng):
    X = rng.normal(size=(50, 3))
    y = 4.0 + X @ np.array([1.0, -2.0, 0.5])
    model = LinearRegression().fit(X, y)
    assert model.intercept_ == pytest.approx(4.0)
    np.testing.assert_allclose(model.coef_, [1.0, -2.0, 0.5])


def test_linear_and_ridge_match_sklearn(regression_data):
    X_tr, X_te, y_tr, _ = regression_data
    ours = LinearRegression().fit(X_tr, y_tr)
    ref = SkLinearRegression().fit(X_tr, y_tr)
    np.testing.assert_allclose(ours.coef_, ref.coef_)
    np.testing.assert_allclose(ours.predict(X_te), ref.predict(X_te))
    for l2 in [0.1, 10.0, 1000.0]:
        ours = LinearRegression(l2=l2).fit(X_tr, y_tr)
        ref = Ridge(alpha=l2).fit(X_tr, y_tr)
        np.testing.assert_allclose(ours.coef_, ref.coef_)
        assert ours.intercept_ == pytest.approx(ref.intercept_)


def test_ridge_shrinks_the_weights(regression_data):
    X_tr, _, y_tr, _ = regression_data
    norms = [np.linalg.norm(LinearRegression(l2=l2).fit(X_tr, y_tr).coef_) for l2 in [0, 1, 10, 100]]
    assert np.all(np.diff(norms) < 0)


def test_gradient_descent_reaches_the_normal_equation(regression_data):
    X_tr, _, y_tr, _ = regression_data
    X_b = add_bias((X_tr - X_tr.mean(axis=0)) / X_tr.std(axis=0))
    theta, history = gradient_descent(X_b, y_tr, learning_rate=0.1, n_iter=3000)
    np.testing.assert_allclose(theta, normal_equation(X_b, y_tr), atol=1e-8)
    assert np.all(np.diff(history) <= 1e-15)  # the cost never goes up
