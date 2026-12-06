import numpy as np
import pandas as pd
import pytest
from conftest import DATA

from diamonds_ml import add_features, clean_diamonds, computed_depth, load_diamonds, stratified_sample


def frame(rows):
    cols = ["carat", "cut", "color", "clarity", "depth", "table", "price", "x", "y", "z"]
    return pd.DataFrame(rows, columns=cols)


def test_cleaning_rules():
    df = frame([
        [0.30, "Ideal", "E", "SI1", 61.6, 55, 500, 4.30, 4.32, 2.66],   # consistent
        [0.30, "Ideal", "E", "SI1", 61.6, 55, 500, 4.30, 4.32, 0.00],   # zero dimension
        [2.00, "Premium", "H", "SI2", 58.9, 60, 12210, 8.09, 58.90, 8.06],  # y typo
    ])
    cleaned, dropped = clean_diamonds(df)
    assert len(cleaned) == 1
    assert dropped == {"zero dimension": 1, "depth does not match x, y, z": 1}
    assert computed_depth(cleaned).iloc[0] == pytest.approx(2 * 2.66 / (4.30 + 4.32) * 100)


def test_features():
    df = add_features(frame([[0.5, "Very Good", "D", "IF", 62.0, 57, 2000, 5.0, 5.1, 3.1]]))
    row = df.iloc[0]
    assert (row.cut_ord, row.color_ord, row.clarity_ord) == (3, 7, 8)
    assert row.volume == pytest.approx(5.0 * 5.1 * 3.1)
    assert row.price_per_carat == 4000
    assert row.log_price == pytest.approx(np.log(2000))
    assert row.premium == 0
    with pytest.raises(ValueError):
        add_features(frame([[0.5, "Excellent", "D", "IF", 62.0, 57, 2000, 5.0, 5.1, 3.1]]))


def test_stratified_sample_has_exact_size_and_shares():
    df = pd.DataFrame({"g": ["a"] * 700 + ["b"] * 290 + ["c"] * 10, "v": range(1000)})
    sample = stratified_sample(df, "g", 101, seed=0)
    assert len(sample) == 101 and sample.index.is_unique
    counts = sample["g"].value_counts()
    assert counts["a"] == 71 and counts["b"] == 29 and counts["c"] == 1


def test_the_data_file():
    raw = load_diamonds(DATA)
    assert raw.shape == (53940, 10)
    cleaned, dropped = clean_diamonds(raw)
    assert dropped == {"zero dimension": 20, "depth does not match x, y, z": 80}
    assert len(cleaned) == 53840
    assert cleaned[["x", "y", "z"]].max().max() < 11  # the 31.8 and 58.9 mm typos are gone
    data = add_features(cleaned)
    assert data["premium"].mean() == pytest.approx(0.656, abs=0.001)
