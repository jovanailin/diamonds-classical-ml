# Classical methods on the diamonds data, written from scratch

By Jovana Ilin and Sonja Rabrenović.

Two supervised tasks on the same data: is a diamond's cut *premium* (Premium or Ideal) or not, and what does it cost?
We solve both with naive Bayes, k-nearest neighbours, linear regression, decision trees and random forests, all
written from scratch in NumPy in the small package `diamonds_ml`. scikit-learn is used only in the tests and in the
notebook, as a reference to compare against.

Read the full explanation in the blog post
[Decision tree and random forest from scratch in Python](https://jovanailin.github.io/posts/learn/07-random-forest/).
For a step-by-step run with outputs, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## Results

Models are tuned on a training set of 4,800 diamonds and evaluated on a 1,200-row test set and on the 47,840 diamonds
outside the sample.

- **Classification.** The random forest classifies 83.7% of the 47,840 unseen diamonds correctly (macro-F1 0.807),
  against 65.5% for always saying "premium".
- **Regression.** The random forest reaches a test R² of 0.9876 on log price and is off by $325 on a typical test
  diamond (MAE). Linear regression on log price: R² 0.9809, MAE $445.
- **Features.** Depth and table separate the cuts best, with impurity importances of 0.372 and 0.115 in the forest.

## Usage

From the repo root, where the data file is:

```python
import diamonds_ml as dm

data = dm.add_features(dm.clean_diamonds(dm.load_diamonds("data/diamonds.csv"))[0])
sample = dm.stratified_sample(data, "cut", 6000, seed=0)
X, y = sample[dm.CLASSIFICATION_FEATURES].to_numpy(float), sample["premium"].to_numpy()
X_train, X_test, y_train, y_test = dm.train_test_split(X, y, test_size=0.2, seed=42, stratify=y)

forest = dm.RandomForestClassifier(100, max_features=5, max_depth=20, oob_score=True, random_state=0)
forest.fit(X_train, y_train)
forest.oob_score_, dm.macro_f1(y_test, forest.predict(X_test))
```

## Run it

```bash
git clone https://github.com/jovanailin/diamonds-classical-ml.git
cd diamonds-classical-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest
jupyter notebook notebooks/walkthrough.ipynb   # runs in about 7 minutes
```

## Layout

```
data/diamonds.csv              the diamonds data (53,940 rows; the first column is a row number)
notebooks/walkthrough.ipynb    both tasks step by step, with outputs
src/diamonds_ml/               the package
tests/                         pytest suite: hand-checked cases and comparisons with scikit-learn
pyproject.toml
```

## Data

The `diamonds` dataset from the R package ggplot2: 53,940 round-cut diamonds, ten columns.
