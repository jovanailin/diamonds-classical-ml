"""Gaussian naive Bayes."""

from __future__ import annotations

import numpy as np


class GaussianNaiveBayes:
    """Naive Bayes with one normal distribution per class and feature.

    The model assumes that, once the class c is known, the features are
    independent and each is normal. A row x is given the class with the
    largest log-discriminant

        g_c(x) = ln P(c) + sum_j ln N(x_j | mu_cj, sigma_cj^2)

    The prior P(c) is the class share in the training data, mu_cj and
    sigma_cj^2 are the mean and variance of feature j within class c.

    var_smoothing: a small share of the largest feature variance, added to
    every variance so that a constant feature does not cause a division by 0
    (the same rule as scikit-learn's GaussianNB).
    """

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y) -> "GaussianNaiveBayes":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        epsilon = self.var_smoothing * X.var(axis=0).max()
        self.theta_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.var_ = np.array([X[y == c].var(axis=0) for c in self.classes_]) + epsilon
        counts = np.array([np.sum(y == c) for c in self.classes_])
        self.class_prior_ = counts / counts.sum()
        return self

    def log_discriminant(self, X) -> np.ndarray:
        """g_c(x) for every row (rows) and class (columns)."""
        X = np.asarray(X, dtype=float)
        diff = X[:, None, :] - self.theta_[None, :, :]
        log_pdf = -0.5 * (np.log(2 * np.pi * self.var_)[None] + diff**2 / self.var_[None])
        return np.log(self.class_prior_)[None, :] + log_pdf.sum(axis=2)

    def predict_proba(self, X) -> np.ndarray:
        """Posterior P(c | x), normalised with the log-sum-exp trick."""
        g = self.log_discriminant(X)
        g = g - g.max(axis=1, keepdims=True)
        p = np.exp(g)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.log_discriminant(X), axis=1)]
