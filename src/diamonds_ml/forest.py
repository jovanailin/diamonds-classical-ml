"""Random forests: many decorrelated trees, averaged.

Each tree is grown on a bootstrap sample (n rows drawn with replacement from
the n training rows) and tries only `max_features` randomly chosen features at
every split. The forest averages the trees:

    classification:  P(c | x) = (1/T) * sum_t P_t(c | x),  y_hat = argmax_c P(c | x)
    regression:      y_hat(x) = (1/T) * sum_t y_hat_t(x)

Averaging the class shares (soft voting) is what scikit-learn does as well.

A bootstrap sample leaves out about a third of the rows (1 - 1/e = 63.2% are
drawn at least once). Those out-of-bag rows were not seen by the tree, so the
average over the trees that did not see a row is an honest prediction for it.
With `oob_score=True` the forest stores these predictions and their score,
a validation estimate that costs no extra data.
"""

from __future__ import annotations

import numpy as np

from .metrics import accuracy, r2_score
from .tree import DecisionTreeClassifier, DecisionTreeRegressor


class _BaseForest:
    _tree_class = None

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features="sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state

    def _new_tree(self):
        return self._tree_class(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
        )

    def _fit_trees(self, X, y, fit_one, oob_output):
        """Grow the trees. `fit_one(tree, X, y, rng)` fits a tree in place.

        `oob_output(tree, X)` gives the tree's output for out-of-bag rows,
        which is summed per row in `oob_sum` (only if oob_score is set).
        """
        if self.oob_score and not self.bootstrap:
            raise ValueError("oob_score needs bootstrap=True")
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        self.estimators_ = []
        self.estimators_samples_ = []  # the bootstrap rows of each tree
        oob_sum, oob_count = None, np.zeros(n, dtype=int)
        for _ in range(self.n_estimators):
            rows = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            tree = self._new_tree()
            fit_one(tree, X[rows], y[rows], rng)
            self.estimators_.append(tree)
            self.estimators_samples_.append(rows)
            if self.oob_score:
                out_of_bag = np.ones(n, dtype=bool)
                out_of_bag[rows] = False
                values = oob_output(tree, X[out_of_bag])
                if oob_sum is None:
                    oob_sum = np.zeros((n,) + values.shape[1:])
                oob_sum[out_of_bag] += values
                oob_count[out_of_bag] += 1
        return oob_sum, oob_count

    @property
    def feature_importances_(self) -> np.ndarray:
        """Mean decrease in impurity, averaged over the trees."""
        return np.mean([t.feature_importances_ for t in self.estimators_], axis=0)


class RandomForestClassifier(_BaseForest):
    """Bagged Gini trees with random feature subsets, averaged class shares."""

    _tree_class = DecisionTreeClassifier

    def fit(self, X, y) -> "RandomForestClassifier":
        X = np.asarray(X, dtype=float)
        self.classes_, y_codes = np.unique(np.asarray(y), return_inverse=True)
        n_classes = len(self.classes_)
        oob_sum, oob_count = self._fit_trees(
            X,
            y_codes,
            fit_one=lambda tree, Xb, yb, rng: tree._fit_codes(Xb, yb, n_classes, rng),
            oob_output=lambda tree, Xo: tree.predict_proba(Xo),
        )
        if self.oob_score:
            seen = oob_count > 0  # rows that were out of bag for at least one tree
            proba = np.full((len(X), n_classes), np.nan)
            proba[seen] = oob_sum[seen] / oob_count[seen, None]
            self.oob_decision_function_ = proba
            self.oob_score_ = accuracy(
                y_codes[seen], np.argmax(proba[seen], axis=1)
            )
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.mean([tree.predict_proba(X) for tree in self.estimators_], axis=0)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def oob_predict(self) -> np.ndarray:
        """Out-of-bag class for each training row (needs oob_score=True)."""
        return self.classes_[np.argmax(np.nan_to_num(self.oob_decision_function_), axis=1)]


class RandomForestRegressor(_BaseForest):
    """Bagged regression trees with random feature subsets, averaged predictions.

    The default max_features="third" tries a third of the features at every
    split, the usual choice for regression forests.
    """

    _tree_class = DecisionTreeRegressor

    def __init__(self, n_estimators: int = 100, max_features="third", **kwargs):
        super().__init__(n_estimators=n_estimators, max_features=max_features, **kwargs)

    def fit(self, X, y) -> "RandomForestRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        oob_sum, oob_count = self._fit_trees(
            X,
            y,
            fit_one=lambda tree, Xb, yb, rng: tree._grow(Xb, yb, rng),
            oob_output=lambda tree, Xo: tree.predict(Xo),
        )
        if self.oob_score:
            seen = oob_count > 0
            prediction = np.full(len(X), np.nan)
            prediction[seen] = oob_sum[seen] / oob_count[seen]
            self.oob_prediction_ = prediction
            self.oob_score_ = r2_score(y[seen], prediction[seen])
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.mean([tree.predict(X) for tree in self.estimators_], axis=0)
