"""Churn model pipeline (ECON 5200 PS5)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
        average_precision_score, brier_score_loss, confusion_matrix, f1_score,
        log_loss, precision_score, recall_score, roc_auc_score
    )
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

def build_pipeline(*args, **kwargs):
    """Return the pipeline, with every preprocessing step fitted inside the CV folds."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number))
    ])
    kwargs.setdefault("solver", "liblinear")
    kwargs.setdefault("max_iter", 2000)
    kwargs.setdefault("random_state", 42)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(*args, **kwargs))
    ])


def evaluate(model, X, y):
    """Return the metric set, calibration included."""
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    calibration = pd.DataFrame({"probability": probabilities, "churn": np.asarray(y)})
    if calibration["probability"].nunique() == 1:
        calibration["bin"] = "all"
    else:
        calibration["bin"] = pd.qcut(calibration["probability"], 10, duplicates="drop")
    calibration_table = calibration.groupby("bin", observed=True).agg(
        customers=("churn", "size"),
        predicted_rate=("probability", "mean"),
        observed_rate=("churn", "mean")
    )
    return {
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "brier_score": brier_score_loss(y, probabilities),
        "log_loss": log_loss(y, probabilities, labels=[0, 1]),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]),
        "calibration": calibration_table
    }


def targeting_value(model, X, y, cost, depth, save_rate):
    """Return the expected retained revenue from targeting the top `depth` share,
    when the discount keeps a `save_rate` share of the targeted customers who would churn."""

    if not 0 < depth <= 1:
        raise ValueError("depth must be greater than 0 and at most 1")
    if not 0 <= save_rate <= 1:
        raise ValueError("save_rate must be between 0 and 1")
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("cost must be finite and nonnegative")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows")
    outcomes = np.asarray(y)
    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("y must contain only binary churn outcomes")
    n_targeted = round(depth * len(X))
    if n_targeted == 0:
        raise ValueError("depth selects no customers")
    spending = X["monthly_spending"].to_numpy()
    if not np.isfinite(spending).all():
        raise ValueError("monthly_spending must contain finite values")
    order = np.argsort(-model.predict_proba(X)[:, 1], kind="stable")
    selected = order[:n_targeted]
    retained_revenue = save_rate * np.sum(spending[selected] * outcomes[selected])
    return float(retained_revenue - cost * n_targeted)


if __name__ == "__main__":

    values, outcomes = make_classification(
        n_samples=400, n_features=2, n_informative=2,
        n_redundant=0, random_state=42
    )
    features = pd.DataFrame(values, columns=["usage", "monthly_spending"])
    features["monthly_spending"] = 100 + 10 * features["monthly_spending"]
    features["segment"] = np.where(features["usage"] > 0, "A", "B")
    features.loc[::13, "usage"] = np.nan
    X_train, X_test, y_train, y_test = train_test_split(
        features, pd.Series(outcomes), test_size=0.25,
        stratify=outcomes, random_state=42
    )
    X_test = X_test.copy()
    X_test["monthly_spending"] += 100

    model = build_pipeline()
    model.fit(X_train, y_train)
    numeric = model.named_steps["preprocessor"].named_transformers_["num"]
    training_numeric = X_train.select_dtypes(include=[np.number])
    training_imputed = training_numeric.fillna(training_numeric.median())
    assert np.allclose(numeric.named_steps["scaler"].mean_, training_imputed.mean()), (
        "Preprocessing leaked information from outside the training split"
    )

    print("Held-out metrics:", evaluate(model, X_test, y_test))
    print("Estimated net value at 20%:",
          targeting_value(model, X_test, y_test, cost=5, depth=0.2, save_rate=0.2))
