"""Decision trees and random forests, by hand and against scikit-learn."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier as SkForestClassifier
from sklearn.ensemble import RandomForestRegressor as SkForestRegressor
from sklearn.tree import DecisionTreeClassifier as SkTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SkTreeRegressor

from diamonds_ml import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    accuracy,
    r2_score,
)
from diamonds_ml.tree import resolve_max_features


def same_structure(ours, ref):
    t = ref.tree_
    np.testing.assert_array_equal(ours.children_left_, t.children_left)
    np.testing.assert_array_equal(ours.children_right_, t.children_right)
    split = ours.children_left_ != -1
    np.testing.assert_array_equal(ours.feature_[split], t.feature[split])
    np.testing.assert_allclose(ours.threshold_[split], t.threshold[split], rtol=1e-6)
    np.testing.assert_array_equal(ours.n_node_samples_, t.n_node_samples)
    np.testing.assert_allclose(ours.impurity_, t.impurity, atol=1e-12)


def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p * p)


def compare_with_ties(ours, ref, X, y, impurity, node=0, ref_node=0):
    """Walk both trees together and check that every split has the same gain.

    In small nodes several features often give exactly the same gain, and
    scikit-learn breaks such ties with a random feature order. Where the two
    trees choose different splits with equal gain, the walk stops on that
    branch. Returns the number of nodes compared.
    """
    t = ref.tree_
    ours_leaf = ours.children_left_[node] == -1
    assert ours_leaf == (t.children_left[ref_node] == -1)
    if ours_leaf:
        return 1

    def gain(go_left):
        n = len(y)
        return impurity(y) - (go_left.sum() * impurity(y[go_left])
                              + (~go_left).sum() * impurity(y[~go_left])) / n

    ours_left = X[:, ours.feature_[node]] <= ours.threshold_[node]
    ref_left = X[:, t.feature[ref_node]] <= t.threshold[ref_node]
    assert gain(ours_left) == pytest.approx(gain(ref_left), abs=1e-12)
    if not np.array_equal(ours_left, ref_left):
        return 1  # a tie between different splits: both are correct
    return 1 + sum(
        compare_with_ties(ours, ref, X[rows], y[rows], impurity, child, ref_child)
        for rows, child, ref_child in [
            (ours_left, ours.children_left_[node], t.children_left[ref_node]),
            (~ours_left, ours.children_right_[node], t.children_right[ref_node]),
        ]
    )


def test_gini_split_by_hand():
    # one feature, classes 0 0 1 1 1: the best cut is between 2 and 3
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 1, 1, 1])
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert tree.threshold_[0] == 2.5
    assert tree.impurity_[0] == pytest.approx(1 - 0.4**2 - 0.6**2)
    np.testing.assert_array_equal(tree.predict([[0.0], [2.4], [2.6], [9.0]]), [0, 0, 1, 1])


def test_regression_split_by_hand():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 1.0, 5.0, 7.0])
    tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    assert tree.threshold_[0] == 1.5
    np.testing.assert_allclose(tree.predict([[0.5], [2.5]]), [1.0, 6.0])


@pytest.mark.parametrize("min_samples_leaf", [1, 5])
def test_shallow_classification_tree_is_identical_to_sklearn(classification_data, min_samples_leaf):
    X_tr, X_te, y_tr, _ = classification_data
    kwargs = dict(max_depth=3, min_samples_leaf=min_samples_leaf, min_samples_split=4)
    ours = DecisionTreeClassifier(**kwargs).fit(X_tr, y_tr)
    ref = SkTreeClassifier(random_state=0, **kwargs).fit(X_tr, y_tr)
    same_structure(ours, ref)
    np.testing.assert_array_equal(ours.predict(X_te), ref.predict(X_te))
    np.testing.assert_allclose(ours.predict_proba(X_te), ref.predict_proba(X_te))
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-12)


def test_shallow_regression_tree_is_identical_to_sklearn(regression_data):
    X_tr, X_te, y_tr, _ = regression_data
    ours = DecisionTreeRegressor(max_depth=5, min_samples_leaf=3).fit(X_tr, y_tr)
    ref = SkTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=0).fit(X_tr, y_tr)
    same_structure(ours, ref)
    np.testing.assert_allclose(ours.predict(X_te), ref.predict(X_te))


@pytest.mark.parametrize("min_samples_leaf", [1, 5])
def test_full_classification_tree_makes_the_same_splits_as_sklearn(
    classification_data, min_samples_leaf
):
    X_tr, X_te, y_tr, _ = classification_data
    ours = DecisionTreeClassifier(min_samples_leaf=min_samples_leaf).fit(X_tr, y_tr)
    for seed in range(3):  # scikit-learn's tie-breaking depends on its random_state
        ref = SkTreeClassifier(min_samples_leaf=min_samples_leaf, random_state=seed).fit(X_tr, y_tr)
        assert compare_with_ties(ours, ref, X_tr, y_tr, gini) > 10
        assert np.mean(ours.predict(X_te) == ref.predict(X_te)) > 0.9


def test_full_regression_tree_makes_the_same_splits_as_sklearn(regression_data):
    X_tr, _, y_tr, _ = regression_data
    ours = DecisionTreeRegressor(min_samples_leaf=2).fit(X_tr, y_tr)
    ref = SkTreeRegressor(min_samples_leaf=2, random_state=0).fit(X_tr, y_tr)
    assert compare_with_ties(ours, ref, X_tr, y_tr, np.var) > 50


def test_tree_respects_its_limits(classification_data):
    X_tr, _, y_tr, _ = classification_data
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=7).fit(X_tr, y_tr)
    assert tree.max_depth_ <= 4
    leaves = tree.children_left_ == -1
    assert tree.n_node_samples_[leaves].min() >= 7
    full = DecisionTreeClassifier().fit(X_tr, y_tr)
    assert accuracy(y_tr, full.predict(X_tr)) == 1.0  # no duplicate rows: it memorises


def test_max_features_rules():
    assert resolve_max_features(None, 11) == 11
    assert resolve_max_features("sqrt", 11) == 3
    assert resolve_max_features("third", 7) == 2
    assert resolve_max_features(0.5, 11) == 5
    with pytest.raises(ValueError):
        resolve_max_features(12, 11)


def test_forest_of_one_full_tree_is_that_tree(classification_data):
    X_tr, X_te, y_tr, _ = classification_data
    forest = RandomForestClassifier(1, bootstrap=False, max_features=None).fit(X_tr, y_tr)
    tree = DecisionTreeClassifier().fit(X_tr, y_tr)
    np.testing.assert_array_equal(forest.predict(X_te), tree.predict(X_te))


def test_forest_is_reproducible_and_averages_probabilities(classification_data):
    X_tr, X_te, y_tr, _ = classification_data
    a = RandomForestClassifier(20, random_state=3).fit(X_tr, y_tr)
    b = RandomForestClassifier(20, random_state=3).fit(X_tr, y_tr)
    np.testing.assert_array_equal(a.predict_proba(X_te), b.predict_proba(X_te))
    by_hand = np.mean([t.predict_proba(X_te) for t in a.estimators_], axis=0)
    np.testing.assert_allclose(a.predict_proba(X_te), by_hand)
    np.testing.assert_allclose(a.predict_proba(X_te).sum(axis=1), 1.0)


def test_classification_forest_is_as_good_as_sklearn(classification_data):
    X_tr, X_te, y_tr, y_te = classification_data
    ours = [accuracy(y_te, RandomForestClassifier(100, random_state=s).fit(X_tr, y_tr).predict(X_te))
            for s in range(5)]
    ref = [accuracy(y_te, SkForestClassifier(100, random_state=s).fit(X_tr, y_tr).predict(X_te))
           for s in range(5)]
    assert abs(np.mean(ours) - np.mean(ref)) < 0.03
    single = accuracy(y_te, DecisionTreeClassifier().fit(X_tr, y_tr).predict(X_te))
    assert np.mean(ours) > single


def test_regression_forest_is_as_good_as_sklearn(regression_data):
    X_tr, X_te, y_tr, y_te = regression_data
    ours = r2_score(y_te, RandomForestRegressor(100, random_state=0).fit(X_tr, y_tr).predict(X_te))
    ref = r2_score(y_te, SkForestRegressor(100, max_features=1 / 3, random_state=0)
                   .fit(X_tr, y_tr).predict(X_te))
    assert abs(ours - ref) < 0.03


def test_out_of_bag_estimates(classification_data, regression_data):
    X_tr, _, y_tr, _ = classification_data
    ours = [RandomForestClassifier(100, oob_score=True, random_state=s).fit(X_tr, y_tr)
            for s in range(5)]
    ref = [SkForestClassifier(100, oob_score=True, random_state=s).fit(X_tr, y_tr).oob_score_
           for s in range(5)]
    assert abs(np.mean([f.oob_score_ for f in ours]) - np.mean(ref)) < 0.03
    forest = ours[0]
    assert accuracy(y_tr, forest.oob_predict()) == pytest.approx(forest.oob_score_)
    # the training accuracy of the forest is far too optimistic, the OOB one is not
    assert accuracy(y_tr, forest.predict(X_tr)) > forest.oob_score_ + 0.1

    X_tr, _, y_tr, _ = regression_data
    forest = RandomForestRegressor(100, oob_score=True, random_state=0).fit(X_tr, y_tr)
    ref = SkForestRegressor(100, max_features=1 / 3, oob_score=True, random_state=0).fit(X_tr, y_tr)
    assert np.all(np.isfinite(forest.oob_prediction_))
    assert abs(forest.oob_score_ - ref.oob_score_) < 0.03

    with pytest.raises(ValueError):
        RandomForestClassifier(5, bootstrap=False, oob_score=True).fit(X_tr, y_tr > 0)
