"""Classical pattern recognition methods, written with NumPy, on the diamonds data."""

from .data import (
    CLASS_NAMES,
    CLASSIFICATION_FEATURES,
    REGRESSION_FEATURES,
    add_features,
    clean_diamonds,
    computed_depth,
    load_diamonds,
    stratified_sample,
)
from .forest import RandomForestClassifier, RandomForestRegressor
from .linear_model import LinearRegression, add_bias, gradient_descent, normal_equation
from .metrics import (
    accuracy,
    confusion_matrix,
    mae,
    macro_f1,
    precision_recall_f1,
    r2_score,
    rmse,
)
from .model_selection import cross_val_score, kfold_indices, train_test_split
from .naive_bayes import GaussianNaiveBayes
from .neighbors import KNeighborsClassifier, KNeighborsRegressor, pairwise_distances
from .preprocessing import StandardScaler
from .tree import DecisionTreeClassifier, DecisionTreeRegressor

__all__ = [
    "CLASS_NAMES",
    "CLASSIFICATION_FEATURES",
    "REGRESSION_FEATURES",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GaussianNaiveBayes",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "LinearRegression",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "StandardScaler",
    "accuracy",
    "add_bias",
    "add_features",
    "clean_diamonds",
    "computed_depth",
    "confusion_matrix",
    "cross_val_score",
    "gradient_descent",
    "kfold_indices",
    "load_diamonds",
    "mae",
    "macro_f1",
    "normal_equation",
    "pairwise_distances",
    "precision_recall_f1",
    "r2_score",
    "rmse",
    "stratified_sample",
    "train_test_split",
]
