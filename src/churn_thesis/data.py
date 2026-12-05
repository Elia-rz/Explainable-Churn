"""Explicit input schema and training-only preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = ["Phone_Operator", "RFM_Level"]
NUMERIC_FEATURES = [
    "Subscription_Lenght", "Tenure", "Num_Account", "Num_Transaction_Type",
    "AVG_Days_F", "AVG_Days_S", "Recency_S", "Frequency_S", "MonetaryValue_S",
    "Failure_rate", "Card_Transfer", "BillPay", "GetInfo", "PhoneCharge", "Other",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "Churn"
USER_ID = "User_ID"


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the 17 original predictors; reject corrupt numbers explicitly.

    User_ID, Gender and Churn are never predictors. Gender is omitted to match
    the original modeling source, not as a claim about fairness.
    """
    if not frame.columns.is_unique:
        raise ValueError("Input column names must be unique.")
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    X = frame.loc[:, FEATURES].copy()
    if X.empty:
        raise ValueError("Input contains no rows.")
    for name in NUMERIC_FEATURES:
        try:
            values = pd.to_numeric(X[name], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature {name!r} contains nonnumeric values.") from exc
        if np.isinf(values.to_numpy()).any():
            raise ValueError(f"Feature {name!r} contains infinite values.")
        X[name] = values
    for name in CATEGORICAL_FEATURES:
        X[name] = X[name].map(lambda value: str(value) if pd.notna(value) else np.nan)
    return X


def load_training_data(path: str | Path):
    """Load one row per user; fail on duplicate users to prevent split overlap."""
    frame = pd.read_csv(path)
    missing = sorted({TARGET, USER_ID} - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required training columns: {missing}")
    if frame[USER_ID].isna().any() or frame[USER_ID].duplicated().any():
        raise ValueError("Training data must have one nonmissing, unique User_ID per row.")
    if frame[TARGET].isna().any() or set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Churn must contain both binary labels 0 and 1, with no missing targets.")
    X = validate_features(frame)
    if X.isna().all().any():
        raise ValueError("A training feature is completely missing; review the source data.")
    return frame, X, frame[TARGET].astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted transformer so every CV fold learns its own state."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=True)
