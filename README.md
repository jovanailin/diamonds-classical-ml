# Classical methods on the diamonds data, written from scratch

A course project for Pattern Recognition and Machine Learning (PRML) by Jovana Ilin and Sonja Rabrenović.

Two supervised tasks on the same data, each solved with classical methods implemented from scratch in NumPy:

1. **Classification**: is a diamond's cut *premium* (Premium or Ideal) or *non-premium* (Fair, Good or Very Good)?
2. **Regression**: what does it cost?

| Task | Baselines | Extension |
| --- | --- | --- |
| Classification | majority class, Gaussian naive Bayes, k-nearest neighbours | decision tree, random forest |
| Regression | mean price, linear regression (normal equation, gradient descent, ridge), k-nearest neighbours | regression tree, random forest |

All models live in the small package `diamonds_ml`. scikit-learn is used only in the tests and at the end of each part
of the notebook, as a reference to compare against.

## The data

The `diamonds` dataset from the R package ggplot2: 53,940 round-cut diamonds, ten columns.

| Column | Meaning |
| --- | --- |
| `carat` | weight (1 carat = 0.2 g) |
| `cut` | Fair, Good, Very Good, Premium, Ideal |
| `color` | J (worst) to D (best) |
| `clarity` | I1 (worst) to IF (internally flawless) |
| `depth` | total depth percentage, z / mean(x, y) * 100 |
| `table` | width of the top facet relative to the widest point, in % |
| `price` | US dollars |
| `x`, `y`, `z` | length, width and depth in mm |

**Cleaning.** 100 rows are dropped:

- 20 rows with a dimension equal to 0
- 80 rows whose recorded `depth` differs from `z / mean(x, y)` by more than 1 percentage point. Rounding explains up to
  about 0.2 points, and 99.5% of the rows agree within 0.3. These 80 are typos, for example a 2-carat stone that is
  58.9 mm wide, or rows where the carat was typed into the `z` column.

**Features.** The three grades as ordinal numbers (`cut_ord`, `color_ord`, `clarity_ord`), `volume = x * y * z`,
`log_carat`, `log_price`, `price_per_carat`, and the label `premium`.

- Classification uses 11 features: `carat`, `depth`, `table`, `color_ord`, `clarity_ord`, `volume`, `log_price`,
  `price_per_carat`, `x`, `y`, `z` (everything except the cut).
- Regression predicts `log(price)` from 7 features: `log_carat`, `volume`, `depth`, `table`, `color_ord`, `clarity_ord`,
  `cut_ord` (nothing derived from the price).

## Research questions

| | Question |
| --- | --- |
| RQ1 | Can the premium/non-premium cut be recovered from a diamond's other attributes? |
| RQ2 | Which attributes separate the classes best? |
| RQ3 | Which model separates the classes best, and how much do its hyperparameters matter? |
| RQ4 | How accurately can the price be predicted, and on which scale should it be modelled? |
| RQ5 | How much of the price does carat explain alone, and is the relationship linear? |
| RQ6 | Does L2 regularisation help linear regression? |
| RQ7 | Which model predicts the price best? |

## The methods

**Gaussian naive Bayes.** Assumes the features are independent within a class, each with a normal distribution. A row
gets the class with the largest log-discriminant

    g_c(x) = ln P(c) + sum_j ln N(x_j | mu_cj, sigma_cj^2)

**k-nearest neighbours.** The majority class (classification) or the mean target (regression) of the k training rows
nearest to x, with Euclidean or Manhattan distance on standardised features.

**Linear regression.** `y_hat = theta_0 + sum_j theta_j x_j`, fitted with the normal equation

    theta = (X^T X + lambda R)^(-1) X^T y

where R is the identity with a 0 for the intercept. lambda = 0 is ordinary least squares, lambda > 0 is ridge. Batch
gradient descent on `J = 1/(2n) ||X theta - y||^2` is a numerical cross-check.

**Decision trees (CART).** At every node, try every feature (or a random subset) and every threshold halfway between
two neighbouring values, and keep the split with the largest impurity decrease

    gain = I(S) - |S_L|/|S| * I(S_L) - |S_R|/|S| * I(S_R)

with the Gini impurity `I = 1 - sum_c p_c^2` for classification and the variance for regression. A node stops when it is
pure, reaches `max_depth`, or is too small for `min_samples_split` / `min_samples_leaf`.

**Random forests.** Every tree is grown on a bootstrap sample and tries only `max_features` random features per split.
The forest averages the class shares (classification) or the predictions (regression) of its trees. Each tree misses
about 1/e = 36.8% of the training rows, and the average over the trees that did not see a row is the out-of-bag (OOB)
prediction for it.

## How the models are compared

- A stratified sample of 6,000 diamonds (every cut keeps its share), split 80/20 into 4,800 training and 1,200 test
  rows, stratified on the premium label, seed 42. One split serves both tasks.
- Hyperparameters are chosen on the training set only: 5-fold cross-validation for k-NN (k and the distance), the
  single tree (depth) and ridge (lambda), with the scaler fitted inside each fold, and the OOB score for the forests.
- The test set is used once. The 47,840 diamonds that are not in the sample form a second test set, 40 times larger.
  On it the standard error of an accuracy near 0.83 is 0.002, against 0.011 on the test set.
- Classification: accuracy and macro-F1 (65.5% of the diamonds are premium, so accuracy alone flatters a model that
  ignores the smaller class). Regression: R² on the log scale, RMSE and MAE in dollars.

## Results

All numbers are printed by [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb). "Test" is the 1,200-row test
set, "rest" the 47,840 diamonds outside the sample. Neither was used for any choice.

**Classification: premium cut or not**

| Model | Settings (chosen on the training set) | Test accuracy | Test macro-F1 | Rest accuracy | Rest macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Majority class | | 0.6550 | 0.3958 | 0.6551 | 0.3958 |
| Gaussian naive Bayes | | 0.7442 | 0.6932 | 0.7474 | 0.6979 |
| k-NN | Euclidean, k = 11 | 0.7858 | 0.7332 | 0.7869 | 0.7365 |
| Decision tree | depth 8 | 0.8133 | 0.7677 | 0.8191 | 0.7797 |
| Random forest | 100 trees, 5 features per split, depth 20 | 0.8342 | 0.8024 | 0.8367 | 0.8070 |

**Regression: price** (models predict log price; dollars after converting back)

| Model | Settings | Test R² (log) | Test RMSE | Test MAE | Rest R² (log) | Rest RMSE | Rest MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mean log price | | -0.0003 | $4,353 | $2,878 | -0.0003 | $4,244 | $2,800 |
| Linear, `log_carat` only | | 0.9314 | $1,588 | $872 | 0.9333 | $1,656 | $839 |
| Linear, all features | lambda = 0 | 0.9809 | $838 | $445 | 0.9793 | $963 | $462 |
| k-NN | k = 7 | 0.9688 | $949 | $527 | 0.9667 | $965 | $525 |
| Regression tree | depth 12, leaves of at least 5 | 0.9812 | $731 | $395 | 0.9814 | $754 | $396 |
| Random forest | 100 trees, 5 features per split | 0.9876 | $614 | $325 | 0.9872 | $629 | $327 |

**Answers to the research questions**

- **RQ1.** In part. The forest classifies 83.7% of the 47,840 unseen diamonds correctly (macro-F1 0.807), against 65.5%
  for always saying "premium". Most mistakes go one way: 154 of the 414 non-premium test diamonds are called premium.
- **RQ2.** The proportions. Depth has an impurity importance of 0.372 in the forest, table 0.115, no other feature more
  than 0.081. Premium cuts sit in a narrow band of depth and table: 99.6% of the premium training diamonds have a depth of
  63.0 or less, while 37.5% of the non-premium ones are deeper. Linear correlations miss this (-0.23 for depth, -0.25
  for table) because the relationship is a window, not a line. Without depth and table, naive Bayes drops to a
  macro-F1 of 0.507 and k-NN to 0.586, while the forest keeps 0.761: it can rebuild depth from `x`, `y` and `z`. k-NN
  with only depth and table (0.758) beats k-NN with all 11 features (0.737).
- **RQ3.** Random forest, then a single tree, k-NN, naive Bayes, the same order on both test sets. Naive Bayes suffers
  from its independence assumption: `carat`, `x`, `y`, `z` and `volume` correlate at 0.977 or more, so the same evidence
  is counted five times. k and the tree depth matter (a full-depth tree scores 1.000 on its training set and 0.767 in
  cross-validation, the best depth, 8, reaches 0.814). The forest is flat over a wide range of settings, and its OOB
  accuracy (0.835) matched its test accuracy (0.834).
- **RQ4.** On the log scale: price grows faster than linearly with carat and its spread grows with it, while log price
  against log carat is close to a straight line with an even spread. The forest is off by $325 on a typical test
  diamond (MAE).
- **RQ5.** `log_carat` alone explains 93.1% of the variance of log price. At the same grades, twice the carat costs
  about 3.7 times as much.
- **RQ6.** No. Cross-validation picks lambda = 0 (the error is flat up to lambda = 1 and rises after).
- **RQ7.** The random forest. Linear regression on log price comes close in R² and is easy to read, but it extrapolates:
  18 unseen diamonds are heavier than any training diamond (up to 5.01 carat against 3.01). For the heaviest of them it
  predicts $36,000 to $50,000, while they cost $15,000 to $18,600 (no diamond in the data costs more than $18,823). That
  is why its RMSE is $963 on the rest and $838 on the test set. The forest cannot predict beyond the prices it was trained
  on and errs low on the same stones ($9,000 to $11,000), but by less.

Two more findings from the notebook:

- **Choosing on the test set misleads.** Picking k-NN's k and distance by the best test score would have chosen
  Manhattan with k = 5 (test macro-F1 0.736 against 0.733 for the cross-validated choice). On the 47,840 unseen
  diamonds it is worse: 0.726 against 0.737.
- **exp(prediction) is a median, not a mean.** Converting a log prediction back with `exp` underestimates the average
  price. Duan's smearing factor (1.011 here) moves the mean prediction of the linear model on the rest from $3,866 to
  $3,910 (true mean $3,919) but does not improve the RMSE.

## Checks against scikit-learn

On the same data and settings:

- Gaussian naive Bayes: identical predictions, probabilities differ by about 4e-15.
- k-NN classifier: identical test predictions. k-NN regressor: differs only where the k-th and the next neighbour are
  at exactly the same distance (duplicate diamonds), where either choice is correct.
- Linear and ridge regression: coefficients differ by less than 1e-14.
- Decision trees: identical at depth 3. Deeper trees agree on 99.4% to 99.7% of predictions. The rest are ties: in small
  nodes two features often give exactly the same gain, and scikit-learn breaks ties with a random feature order. The
  tests walk both trees node by node and check that every split has the same gain.
- Random forests: macro-F1 0.807 against 0.808 (3 seeds each), R² (log) 0.9871 against 0.9871.

## How the code is organised

| Module | What is in it |
| --- | --- |
| `naive_bayes.py` | `GaussianNaiveBayes`: priors, per-class means and variances, log-discriminant, posterior |
| `neighbors.py` | `KNeighborsClassifier`, `KNeighborsRegressor`, Euclidean and Manhattan distances |
| `linear_model.py` | `normal_equation` (optional L2 penalty), `gradient_descent`, `LinearRegression` (ridge with `l2 > 0`) |
| `tree.py` | `DecisionTreeClassifier` (Gini) and `DecisionTreeRegressor` (squared error) |
| `forest.py` | `RandomForestClassifier`, `RandomForestRegressor`: bootstrap, random feature subsets, averaging, OOB score |
| `model_selection.py` | seeded, optionally stratified `train_test_split`, `kfold_indices`, `cross_val_score` (scales inside each fold) |
| `metrics.py` | accuracy, confusion matrix, precision, recall, F1, macro-F1, RMSE, MAE, R² |
| `preprocessing.py` | `StandardScaler` |
| `data.py` | loading, cleaning, features, stratified sample |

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

Details decided in the code:

- **Splits.** Thresholds are midpoints between neighbouring distinct values, as in scikit-learn. Ties in gain go to the
  feature tried first and then to the smallest threshold.
- **Feature subsets.** `max_features` can be `None` (all), `"sqrt"`, `"third"`, an integer or a fraction. If none of the
  sampled features can split a node, the node becomes a leaf.
- **k-NN ties.** Neighbours at equal distance are ordered by their position in the training set. A tie in the vote goes
  to the smallest class label.
- **Naive Bayes variances.** A small share (1e-9) of the largest feature variance is added to every variance, as in
  scikit-learn, so a constant feature does not divide by zero.

## How to run

```bash
git clone https://github.com/jovanailin/diamonds-classical-ml.git
cd diamonds-classical-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                         # 48 tests
jupyter notebook notebooks/walkthrough.ipynb   # runs in about 7 minutes
```

## Layout

```
data/diamonds.csv              the diamonds data (53,940 rows; the first column is a row number)
src/diamonds_ml/               the package
tests/                         pytest suite: hand-checked cases and comparisons with scikit-learn
notebooks/walkthrough.ipynb    both tasks step by step, with outputs
pyproject.toml
```
