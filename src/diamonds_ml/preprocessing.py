"""Feature scaling."""

from __future__ import annotations

import numpy as np


class StandardScaler:
    """Subtract the mean and divide by the standard deviation of each column.

    The mean and standard deviation come from the data passed to `fit` (the
    training set) and are reused unchanged by `transform`. A constant column
    is divided by 1 instead of 0.
    """

    def fit(self, X) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale == 0] = 1.0
        self.scale_ = scale
        return self

    def transform(self, X) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)
