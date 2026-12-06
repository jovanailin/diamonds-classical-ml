"""Loading, cleaning and preparing the diamonds data. Not part of the algorithms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["carat", "cut", "color", "clarity", "depth", "table", "price", "x", "y", "z"]

# Grades from worst (1) to best
CUT_ORDER = {"Fair": 1, "Good": 2, "Very Good": 3, "Premium": 4, "Ideal": 5}
COLOR_ORDER = {"J": 1, "I": 2, "H": 3, "G": 4, "F": 5, "E": 6, "D": 7}
CLARITY_ORDER = {"I1": 1, "SI2": 2, "SI1": 3, "VS2": 4, "VS1": 5, "VVS2": 6, "VVS1": 7, "IF": 8}

PREMIUM_CUTS = ("Premium", "Ideal")
CLASS_NAMES = ["Non-premium", "Premium"]

# Features used to predict the premium label. cut_ord is left out: it is the answer.
CLASSIFICATION_FEATURES = [
    "carat", "depth", "table", "color_ord", "clarity_ord", "volume",
    "log_price", "price_per_carat", "x", "y", "z",
]
# Features used to predict log(price). Nothing derived from the price itself.
REGRESSION_FEATURES = [
    "log_carat", "volume", "depth", "table", "color_ord", "clarity_ord", "cut_ord",
]

# Recorded depth has one decimal and x, y, z have two, so the depth recomputed
# from x, y, z can differ from the recorded one by about 0.2 points through
# rounding alone. A larger difference means one of the numbers is wrong.
DEPTH_TOLERANCE = 1.0


def load_diamonds(path: str | Path) -> pd.DataFrame:
    """Read the CSV and keep the ten data columns (drops a row-number column)."""
    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"columns missing from {path}: {sorted(missing)}")
    return df[COLUMNS].copy()


def computed_depth(df: pd.DataFrame) -> pd.Series:
    """Total depth percentage from the dimensions: z / mean(x, y) * 100."""
    return 2 * df["z"] / (df["x"] + df["y"]) * 100


def clean_diamonds(df: pd.DataFrame, depth_tolerance: float = DEPTH_TOLERANCE):
    """Drop rows whose measurements cannot all be right.

    1. a dimension x, y or z equal to 0 (a stone cannot have zero size)
    2. the recorded depth disagrees with z / mean(x, y) by more than
       `depth_tolerance` percentage points (a typo in depth, x, y or z,
       for example y = 58.9 mm on a 2-carat stone)

    Returns the cleaned frame (new index) and the number of rows dropped by each rule.
    """
    zero = (df[["x", "y", "z"]] == 0).any(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mismatch = ~zero & ((computed_depth(df) - df["depth"]).abs() > depth_tolerance)
    dropped = {"zero dimension": int(zero.sum()), "depth does not match x, y, z": int(mismatch.sum())}
    return df[~(zero | mismatch)].reset_index(drop=True), dropped


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal grades, volume, logs, price per carat and the premium label."""
    out = df.copy()
    out["cut_ord"] = out["cut"].map(CUT_ORDER)
    out["color_ord"] = out["color"].map(COLOR_ORDER)
    out["clarity_ord"] = out["clarity"].map(CLARITY_ORDER)
    if out[["cut_ord", "color_ord", "clarity_ord"]].isna().any().any():
        raise ValueError("unknown cut, color or clarity grade")
    out["volume"] = out["x"] * out["y"] * out["z"]
    out["log_carat"] = np.log(out["carat"])
    out["log_price"] = np.log(out["price"])
    out["price_per_carat"] = out["price"] / out["carat"]
    out["premium"] = out["cut"].isin(PREMIUM_CUTS).astype(int)
    return out


def stratified_sample(df: pd.DataFrame, column: str, n: int, seed: int = 0) -> pd.DataFrame:
    """Draw exactly n rows, keeping the share of every value of `column`.

    Group sizes are n * share, rounded so that they add up to n (the groups
    with the largest remainders get the extra rows). The result is shuffled.
    """
    counts = df[column].value_counts().sort_index()
    exact = counts * n / len(df)
    sizes = np.floor(exact).astype(int)
    leftover = n - int(sizes.sum())
    sizes.iloc[np.argsort(-(exact - sizes).to_numpy(), kind="stable")[:leftover]] += 1
    rng = np.random.default_rng(seed)
    parts = [
        df.loc[rng.choice(df.index[df[column] == value], size=size, replace=False)]
        for value, size in sizes.items()
    ]
    sample = pd.concat(parts)
    return sample.iloc[rng.permutation(len(sample))]
