from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def infer_column_types(X: pd.DataFrame) -> Tuple[Iterable[str], Iterable[str]]:
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = X.columns.difference(categorical_cols).tolist()
    return categorical_cols, numeric_cols


def build_preprocess_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols, numeric_cols = infer_column_types(X)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_cols),
            ("numeric", numeric_transformer, numeric_cols),
        ]
    )

    return preprocessor


def impute_and_encode_for_analysis(X: pd.DataFrame) -> pd.DataFrame:
    X_copy = X.copy()
    categorical_cols, numeric_cols = infer_column_types(X_copy)

    if numeric_cols:
        num_imputer = SimpleImputer(strategy="median")
        X_copy[numeric_cols] = num_imputer.fit_transform(X_copy[numeric_cols])

    if categorical_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_copy[categorical_cols] = cat_imputer.fit_transform(X_copy[categorical_cols])

    # One-hot encode categorical columns to obtain an all-numeric matrix
    X_encoded = pd.get_dummies(X_copy, columns=categorical_cols, drop_first=False)
    # Ensure all boolean columns are represented as 0/1
    for col in X_encoded.select_dtypes(include=["bool"]).columns:
        X_encoded[col] = X_encoded[col].astype(int)

    return X_encoded
