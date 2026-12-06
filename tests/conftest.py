from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "diamonds.csv"


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def float32_exact(a):
    """Values that survive a round trip through float32 unchanged.

    scikit-learn trees convert X to float32. With data that is already
    float32-exact, its thresholds and ours are computed from the same numbers.
    """
    return np.asarray(a, dtype=np.float32).astype(float)


@pytest.fixture
def classification_data(rng):
    """Continuous features (no ties), three classes, an overlapping border."""
    X = float32_exact(rng.normal(size=(400, 5)))
    score = X[:, 0] + 0.8 * X[:, 1] ** 2 - X[:, 2] + 0.5 * rng.normal(size=400)
    y = np.digitize(score, [0.0, 1.5])
    return X[:300], X[300:], y[:300], y[300:]


@pytest.fixture
def regression_data(rng):
    X = float32_exact(rng.normal(size=(400, 4)))
    y = 2 * X[:, 0] - X[:, 1] + np.sin(2 * X[:, 2]) + 0.3 * rng.normal(size=400)
    return X[:300], X[300:], y[:300], y[300:]
