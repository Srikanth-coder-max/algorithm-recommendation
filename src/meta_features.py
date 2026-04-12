from __future__ import annotations

import numpy as np
import pandas as pd

from preprocess import impute_and_encode_for_analysis


def class_imbalance_ratio(y: pd.Series) -> float:
    counts = y.value_counts()
    if counts.empty or counts.min() == 0:
        return 0.0
    return float(counts.max() / counts.min())


def label_entropy(y: pd.Series) -> float:
    counts = y.value_counts(normalize=True)
    if counts.empty:
        return 0.0
    return float(-(counts * np.log2(counts + 1e-12)).sum())


def compute_meta_features(X: pd.DataFrame, y: pd.Series) -> dict:
    X_encoded = impute_and_encode_for_analysis(X)

    features = {
        "num_samples": int(X_encoded.shape[0]),
        "num_features": int(X_encoded.shape[1]),
        "class_imbalance_ratio": class_imbalance_ratio(y),
        "label_entropy": label_entropy(y),
        "mean_feature_variance": float(X_encoded.var(ddof=0).mean()) if X_encoded.shape[1] > 0 else 0.0,
        "sparsity": float((X_encoded == 0).sum().sum() / (X_encoded.shape[0] * X_encoded.shape[1]))
        if X_encoded.shape[1] > 0
        else 0.0,
    }
    return features
