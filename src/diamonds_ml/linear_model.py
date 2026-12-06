"""Linear regression: normal equation, gradient descent and ridge (L2)."""

from __future__ import annotations

import numpy as np


def add_bias(X) -> np.ndarray:
    """Prepend a column of ones, so that theta[0] is the intercept."""
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


def normal_equation(X_b, t, l2: float = 0.0) -> np.ndarray:
    """Solve (X^T X + l2 * R) theta = X^T t.

    X_b already contains the bias column. R is the identity with R[0, 0] = 0,
    so the intercept is never penalised. l2 = 0 gives ordinary least squares.
    """
    X_b = np.asarray(X_b, dtype=float)
    R = np.eye(X_b.shape[1])
    R[0, 0] = 0.0
    return np.linalg.solve(X_b.T @ X_b + l2 * R, X_b.T @ np.asarray(t, dtype=float))


def gradient_descent(X_b, t, learning_rate: float = 0.1, n_iter: int = 3000):
    """Minimise J(theta) = 1/(2n) * ||X_b theta - t||^2 by batch gradient descent.

    Returns theta and the cost after every iteration.
    """
    X_b = np.asarray(X_b, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(t)
    theta = np.zeros(X_b.shape[1])
    history = np.empty(n_iter)
    for i in range(n_iter):
        residual = X_b @ theta - t
        theta = theta - learning_rate * (X_b.T @ residual) / n
        history[i] = 0.5 * np.mean((X_b @ theta - t) ** 2)
    return theta, history


class LinearRegression:
    """Least squares with an intercept, solved with the normal equation.

    l2 > 0 turns it into ridge regression: minimise
        sum_i (y_i - y_hat_i)^2 + l2 * sum_j beta_j^2
    with the intercept left out of the penalty.
    """

    def __init__(self, l2: float = 0.0):
        self.l2 = l2

    def fit(self, X, y) -> "LinearRegression":
        theta = normal_equation(add_bias(X), y, self.l2)
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
