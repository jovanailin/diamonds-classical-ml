"""Train/test splits and k-fold cross-validation.

Hyperparameters are chosen with cross-validation on the training set only.
The test set is used once, for the final numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

from .preprocessing import StandardScaler


def _split_positions(n_samples: int, n_test: int, rng, stratify) -> np.ndarray:
    """Indices of the test rows, drawn at random (per class if stratify is given)."""
    if stratify is None:
        return rng.permutation(n_samples)[:n_test]
    stratify = np.asarray(stratify)
    classes, counts = np.unique(stratify, return_counts=True)
    # test rows per class, proportional to class size (largest remainder rounding)
    exact = counts * n_test / n_samples
    per_class = np.floor(exact).astype(int)
    leftover = n_test - per_class.sum()
    per_class[np.argsort(-(exact - per_class), kind="stable")[:leftover]] += 1
    test = [
        rng.permutation(np.flatnonzero(stratify == c))[:k]
        for c, k in zip(classes, per_class)
    ]
    return np.concatenate(test)


def train_test_split(X, y, test_size: float = 0.2, seed: int = 0, stratify=None):
    """Shuffle with a seeded generator and hold out `test_size` of the rows.

    With `stratify` (usually the class labels) every class keeps its share in
    both parts. Returns X_train, X_test, y_train, y_test.
    """
    X, y = np.asarray(X), np.asarray(y)
    n_samples = len(y)
    n_test = int(round(test_size * n_samples))
    if not 0 < n_test < n_samples:
        raise ValueError("test_size leaves an empty train or test set")
    rng = np.random.default_rng(seed)
    test = np.sort(_split_positions(n_samples, n_test, rng, stratify))
    train = np.setdiff1d(np.arange(n_samples), test)
    return X[train], X[test], y[train], y[test]


def kfold_indices(
    n_samples: int, n_splits: int = 5, seed: int = 0, stratify=None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_index, validation_index) for each of the k folds.

    Every row is in exactly one validation fold. With `stratify` the rows of
    each class are dealt out over the folds in turn, so every fold has about
    the same class shares.
    """
    if not 2 <= n_splits <= n_samples:
        raise ValueError("n_splits must be between 2 and the number of rows")
    rng = np.random.default_rng(seed)
    fold_of = np.empty(n_samples, dtype=int)
    if stratify is None:
        fold_of[rng.permutation(n_samples)] = np.arange(n_samples) % n_splits
    else:
        stratify = np.asarray(stratify)
        start = 0
        for c in np.unique(stratify):
            rows = rng.permutation(np.flatnonzero(stratify == c))
            fold_of[rows] = (start + np.arange(len(rows))) % n_splits
            start += len(rows)
    for k in range(n_splits):
        yield np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)


def cross_val_score(
    make_model: Callable[[], object],
    X,
    y,
    metric: Callable,
    n_splits: int = 5,
    seed: int = 0,
    stratify=None,
    scale: bool = True,
) -> np.ndarray:
    """Score a fresh model on each validation fold.

    `make_model()` must return an unfitted model with `fit` and `predict`.
    With `scale=True` a StandardScaler is fitted on the training folds only,
    so the validation fold plays the role of unseen data. Returns one score
    per fold, computed as `metric(y_validation, prediction)`.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    scores = []
    for train, val in kfold_indices(len(y), n_splits, seed, stratify):
        X_train, X_val = X[train], X[val]
        if scale:
            scaler = StandardScaler().fit(X_train)
            X_train, X_val = scaler.transform(X_train), scaler.transform(X_val)
        model = make_model().fit(X_train, y[train])
        scores.append(metric(y[val], model.predict(X_val)))
    return np.array(scores)
