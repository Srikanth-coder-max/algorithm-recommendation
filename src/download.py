from __future__ import annotations

import os
from typing import Tuple

import openml
import pandas as pd


def configure_openml_api(api_key: str | None = None, cache_dir: str | None = None) -> None:
    openml.config.apikey = api_key or os.getenv("OPENML_API_KEY")
    if cache_dir:
        openml.config.cache_directory = cache_dir


def _resolve_target_name(dataset: openml.OpenMLDataset) -> str:
    target = dataset.default_target_attribute
    if isinstance(target, list):
        target = target[0]
    if target is None:
        raise ValueError("Dataset does not define a target attribute")
    if "," in target:
        target = target.split(",")[0].strip()
    return target


def fetch_dataset(dataset_id: int) -> Tuple[pd.DataFrame, pd.Series, str]:
    dataset = openml.datasets.get_dataset(dataset_id, download_data=True)
    target_name = _resolve_target_name(dataset)
    X, y, _, _ = dataset.get_data(dataset_format="dataframe", target=target_name)
    if y is None:
        raise ValueError(f"Target column '{target_name}' could not be loaded for dataset {dataset_id}")
    return X, y, dataset.name
