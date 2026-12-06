"""CART decision trees for classification (Gini) and regression (squared error).

A tree is grown top-down. At every node the algorithm tries every feature
(or a random subset of `max_features` features) and every threshold halfway
between two neighbouring distinct values, and keeps the split with the largest
impurity decrease

    gain = I(parent) - (n_left / n) * I(left) - (n_right / n) * I(right)

where I is the Gini impurity 1 - sum_c p_c^2 for classification and the
variance (mean squared error around the node mean) for regression. A node
becomes a leaf when it is pure, reaches `max_depth`, has fewer than
`min_samples_split` rows, or has no split that leaves at least
`min_samples_leaf` rows on both sides. As in scikit-learn, an impure node is
split even when the best gain is 0, because a later split can still help.

The fitted tree is stored in flat arrays (as scikit-learn does): node i splits
on `feature_[i] <= threshold_[i]` and sends rows to `children_left_[i]` or
`children_right_[i]`. A leaf has children -1 and predicts `value_[i]`.
"""

from __future__ import annotations

import numpy as np

_EPS = np.finfo(float).eps


def resolve_max_features(max_features, n_features: int) -> int:
    """Number of features tried at each split."""
    if max_features is None:
        return n_features
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if max_features == "third":
        return max(1, n_features // 3)
    if isinstance(max_features, (int, np.integer)):
        if not 1 <= max_features <= n_features:
            raise ValueError("max_features must be between 1 and the number of features")
        return int(max_features)
    if isinstance(max_features, float) and 0 < max_features <= 1:
        return max(1, int(max_features * n_features))
    raise ValueError(f"invalid max_features: {max_features!r}")


class _BaseTree:
    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        random_state=None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    # --- impurity, implemented by the subclasses ------------------------------
    def _node_impurity(self, y) -> float:
        raise NotImplementedError

    def _node_value(self, y) -> np.ndarray:
        raise NotImplementedError

    def _split_impurities(self, y, order) -> np.ndarray:
        """n_left * I(left) + n_right * I(right) for every cut and candidate feature.

        order[:, f] sorts the node's rows by candidate feature f. Entry [i, f] of
        the result is for the cut after sorted position i (i + 1 rows go left).
        """
        raise NotImplementedError

    # --- growing ----------------------------------------------------------------
    def _grow(self, X, y, rng) -> None:
        self.n_features_in_ = X.shape[1]
        self._m_features = resolve_max_features(self.max_features, X.shape[1])
        self._rng = rng
        self._feature, self._threshold, self._left, self._right = [], [], [], []
        self._value, self._n_samples, self._impurity = [], [], []
        self._importance = np.zeros(X.shape[1])
        self._build(X, y, depth=0)
        self.feature_ = np.array(self._feature, dtype=int)
        self.threshold_ = np.array(self._threshold, dtype=float)
        self.children_left_ = np.array(self._left, dtype=int)
        self.children_right_ = np.array(self._right, dtype=int)
        self.value_ = np.array(self._value, dtype=float)
        self.n_node_samples_ = np.array(self._n_samples, dtype=int)
        self.impurity_ = np.array(self._impurity, dtype=float)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        self.max_depth_ = self._depth_of_deepest_leaf()
        del self._feature, self._threshold, self._left, self._right
        del self._value, self._n_samples, self._impurity, self._importance, self._rng

    def _new_node(self, y, impurity) -> int:
        self._feature.append(-1)
        self._threshold.append(np.nan)
        self._left.append(-1)
        self._right.append(-1)
        self._value.append(self._node_value(y))
        self._n_samples.append(len(y))
        self._impurity.append(impurity)
        return len(self._feature) - 1

    def _build(self, X, y, depth: int) -> int:
        n = len(y)
        impurity = self._node_impurity(y)
        node = self._new_node(y, impurity)
        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n < self.min_samples_split
            or n < 2 * self.min_samples_leaf
            or impurity <= _EPS
        ):
            return node
        split = self._best_split(X, y, impurity)
        if split is None:
            return node
        gain, j, threshold = split
        go_left = X[:, j] <= threshold
        self._feature[node] = j
        self._threshold[node] = threshold
        self._importance[j] += n * gain
        self._left[node] = self._build(X[go_left], y[go_left], depth + 1)
        self._right[node] = self._build(X[~go_left], y[~go_left], depth + 1)
        return node

    def _candidate_features(self, n_features: int) -> np.ndarray:
        if self._m_features >= n_features:
            return np.arange(n_features)
        return self._rng.choice(n_features, size=self._m_features, replace=False)

    def _best_split(self, X, y, parent_impurity):
        """(gain, feature, threshold) of the best split, or None if there is none.

        All candidate features are handled at once: one column of `order` per
        feature. Ties go to the feature tried first and, within a feature, to
        the smallest threshold.
        """
        n = len(y)
        features = self._candidate_features(X.shape[1])
        X_f = X[:, features]
        order = np.argsort(X_f, axis=0, kind="stable")
        x_sorted = np.take_along_axis(X_f, order, axis=0)
        n_left = np.arange(1, n)[:, None]  # cut after sorted position i puts i + 1 rows left
        valid = (
            (x_sorted[1:] > x_sorted[:-1])  # only between two different values
            & (n_left >= self.min_samples_leaf)
            & (n - n_left >= self.min_samples_leaf)
        )
        if not valid.any():
            return None
        gain = parent_impurity - self._split_impurities(y, order) / n
        gain[~valid] = -np.inf
        f, i = divmod(int(np.argmax(gain.T)), n - 1)  # first maximum, feature by feature
        threshold = (x_sorted[i, f] + x_sorted[i + 1, f]) / 2.0
        if threshold == x_sorted[i + 1, f]:  # midpoint rounded up to the right value
            threshold = x_sorted[i, f]
        return float(gain[i, f]), int(features[f]), float(threshold)

    def _depth_of_deepest_leaf(self) -> int:
        depth = np.zeros(len(self.feature_), dtype=int)
        for node in range(len(self.feature_)):  # parents are created before children
            for child in (self.children_left_[node], self.children_right_[node]):
                if child != -1:
                    depth[child] = depth[node] + 1
        return int(depth.max())

    # --- prediction -------------------------------------------------------------
    def apply(self, X) -> np.ndarray:
        """Index of the leaf each row ends up in."""
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        active = np.flatnonzero(self.children_left_[node] != -1)
        while active.size:
            current = node[active]
            go_left = X[active, self.feature_[current]] <= self.threshold_[current]
            node[active] = np.where(
                go_left, self.children_left_[current], self.children_right_[current]
            )
            active = active[self.children_left_[node[active]] != -1]
        return node

    @property
    def n_leaves_(self) -> int:
        return int(np.sum(self.children_left_ == -1))


class DecisionTreeClassifier(_BaseTree):
    """Classification tree. Splits by Gini impurity, leaves store class shares."""

    def fit(self, X, y) -> "DecisionTreeClassifier":
        X = np.asarray(X, dtype=float)
        self.classes_, y_codes = np.unique(np.asarray(y), return_inverse=True)
        self._fit_codes(X, y_codes, len(self.classes_), np.random.default_rng(self.random_state))
        return self

    def _fit_codes(self, X, y_codes, n_classes, rng) -> None:
        """Fit on labels already encoded as 0 .. n_classes - 1 (used by the forest)."""
        self.n_classes_ = n_classes
        self._grow(X, y_codes, rng)

    def _node_value(self, y) -> np.ndarray:
        return np.bincount(y, minlength=self.n_classes_) / len(y)

    def _node_impurity(self, y) -> float:
        p = np.bincount(y, minlength=self.n_classes_) / len(y)
        return float(1.0 - np.sum(p * p))

    def _split_impurities(self, y, order) -> np.ndarray:
        n = len(y)
        one_hot = np.eye(self.n_classes_)[y]
        left = np.cumsum(one_hot[order], axis=0)[:-1]  # class counts left of each cut
        right = one_hot.sum(axis=0) - left
        n_left = np.arange(1, n, dtype=float)[:, None]
        n_right = n - n_left
        # n * Gini = n - sum_c count_c^2 / n
        return (n_left - np.sum(left**2, axis=2) / n_left) + (
            n_right - np.sum(right**2, axis=2) / n_right
        )

    def predict_proba(self, X) -> np.ndarray:
        return self.value_[self.apply(X)]

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionTreeRegressor(_BaseTree):
    """Regression tree. Splits by squared error, leaves store the mean target."""

    def fit(self, X, y) -> "DecisionTreeRegressor":
        X = np.asarray(X, dtype=float)
        self._grow(X, np.asarray(y, dtype=float), np.random.default_rng(self.random_state))
        return self

    def _node_value(self, y) -> np.ndarray:
        return np.array([y.mean()])

    def _node_impurity(self, y) -> float:
        return float(np.var(y))

    def _split_impurities(self, y, order) -> np.ndarray:
        n = len(y)
        y_c = (y - y.mean())[order]  # centring keeps the sums small and accurate
        s1 = np.cumsum(y_c, axis=0)
        s2 = np.cumsum(y_c * y_c, axis=0)
        n_left = np.arange(1, n, dtype=float)[:, None]
        n_right = n - n_left
        # sum of squared errors around the child mean: sum y^2 - (sum y)^2 / n
        sse_left = s2[:-1] - s1[:-1] ** 2 / n_left
        sse_right = (s2[-1] - s2[:-1]) - (s1[-1] - s1[:-1]) ** 2 / n_right
        return sse_left + sse_right

    def predict(self, X) -> np.ndarray:
        return self.value_[self.apply(X), 0]
