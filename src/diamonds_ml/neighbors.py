"""k-nearest neighbours for classification and regression."""

from __future__ import annotations

import numpy as np

METRICS = ("euclidean", "manhattan")


def pairwise_distances(A, B, metric: str = "euclidean") -> np.ndarray:
    """Distance from every row of A (rows) to every row of B (columns)."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    diff = A[:, None, :] - B[None, :, :]
    if metric == "euclidean":
        return np.sqrt(np.sum(diff * diff, axis=2))
    return np.sum(np.abs(diff), axis=2)


class _KNeighbors:
    def __init__(self, n_neighbors: int = 5, metric: str = "euclidean", chunk_size: int = 128):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.chunk_size = chunk_size

    def fit(self, X, y):
        """k-NN has no training step: it stores the training rows."""
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        if not 1 <= self.n_neighbors <= len(self.X_train_):
            raise ValueError("n_neighbors must be between 1 and the number of training rows")
        return self

    def kneighbors(self, X, n_neighbors: int | None = None):
        """Distances to and indices of the nearest training rows, nearest first.

        Equal distances are ordered by training row index (stable sort).
        The queries are processed in chunks to keep memory bounded.
        """
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        X = np.asarray(X, dtype=float)
        dist = np.empty((len(X), k))
        idx = np.empty((len(X), k), dtype=int)
        for start in range(0, len(X), self.chunk_size):
            d = pairwise_distances(X[start : start + self.chunk_size], self.X_train_, self.metric)
            rows = slice(start, start + len(d))
            dist[rows], idx[rows] = _k_smallest(d, k)
        return dist, idx


def _k_smallest(d, k):
    """The k smallest entries of every row of d, sorted, ties by column index.

    Same result as a stable argsort of each row cut to k columns, but a full
    sort is not needed: argpartition finds the k-th smallest distance in
    linear time, and only the entries up to that distance are sorted.
    """
    kth = np.take_along_axis(d, np.argpartition(d, k - 1, axis=1)[:, k - 1 : k], axis=1)
    rows, cols = np.nonzero(d <= kth)  # k or more candidates per row (more if tied)
    values = d[rows, cols]
    order = np.lexsort((cols, values, rows))  # by row, then distance, then column
    rows, cols, values = rows[order], cols[order], values[order]
    first = np.searchsorted(rows, np.arange(len(d)))
    take = first[:, None] + np.arange(k)[None, :]
    return values[take], cols[take]


class KNeighborsClassifier(_KNeighbors):
    """Majority vote of the k nearest training rows.

        y_hat(x) = argmax_c  sum over i in N_k(x) of 1{y_i = c}

    A tie in the vote goes to the smallest class label.
    """

    def fit(self, X, y):
        super().fit(X, y)
        self.classes_, self.y_encoded_ = np.unique(self.y_train_, return_inverse=True)
        return self

    def predict_proba(self, X) -> np.ndarray:
        _, idx = self.kneighbors(X)
        votes = self.y_encoded_[idx]
        counts = np.stack([(votes == c).sum(axis=1) for c in range(len(self.classes_))], axis=1)
        return counts / idx.shape[1]

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KNeighborsRegressor(_KNeighbors):
    """Mean target of the k nearest training rows.

        y_hat(x) = (1 / k) * sum over i in N_k(x) of y_i
    """

    def predict(self, X) -> np.ndarray:
        _, idx = self.kneighbors(X)
        return self.y_train_[idx].astype(float).mean(axis=1)
