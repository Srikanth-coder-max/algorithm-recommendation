"""Entry point for training the meta-learning algorithm recommendation system."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List

import pandas as pd
from tqdm.auto import tqdm

# Add src to path so relative sibling imports work when running from project tree
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from src.base_models import evaluate_models
from src.download import configure_openml_api, fetch_dataset
from src.meta_features import compute_meta_features
from src.meta_model import train_meta_model
from src.preprocess import build_preprocess_pipeline

# Expanded list of OpenML classification dataset IDs for more robust meta-model training.
# Includes varying sizes, numeric/categorical mix, and class imbalances.
DEFAULT_DATASET_IDS = [
    61,    # iris
    37,    # diabetes
    1461,  # bank-marketing
    44,    # spambase
    1590,  # adult
    31,    # credit-g
    23,    # cmc
    15,    # breast-w
    187,   # wine
    54,    # vehicle
    273,   # user-knowledge
    14,    # breast-cancer
    46,    # splice
    1462,  # banknote-authentication
    1510,  # wdbc
    40981, # Australian
    40975, # car
    1464,  # blood-transfusion
    334,   # liver-disorders
    462,   # tic-tac-toe
    1049,  # pc4
    1067,  # kc1
    1480,  # ilpd
    1494,  # qsar-biodeg
    40701, # churn
    1050,  # pc3
    1063   # kc2
]
RESULTS_DIR = Path("results")
RANDOM_STATE = 42


def parse_dataset_ids(arg: str | None) -> List[int]:
    if not arg:
        return DEFAULT_DATASET_IDS
    return [int(x.strip()) for x in arg.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Meta-learning algorithm recommender")
    parser.add_argument(
        "--dataset-ids",
        type=str,
        default=None,
        help="Comma-separated OpenML dataset ids (default: built-in small set)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenML API key; defaults to env OPENML_API_KEY or provided fallback",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of cross-validation folds for base models",
    )
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    setup_logging()
    args = parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data_cache = Path("data")
    data_cache.mkdir(exist_ok=True)

    # Configure OpenML access with provided or environment key
    api_key = args.api_key or os.getenv("OPENML_API_KEY") or "4be8c4fed04ce9f1863830bdfd8e20af"
    configure_openml_api(api_key=api_key, cache_dir=str(data_cache))

    dataset_ids = parse_dataset_ids(args.dataset_ids)
    logging.info("Using dataset ids: %s", dataset_ids)

    meta_rows: list[dict] = []
    base_results_frames: list[pd.DataFrame] = []

    from sklearn.model_selection import train_test_split

    for dataset_id in tqdm(dataset_ids, desc="Datasets"):
        logging.info("Processing dataset %s", dataset_id)
        try:
            X_raw, y, name = fetch_dataset(dataset_id)
            
            # Prevent OOM scaling errors on huge datasets (like Adult) by capping samples during meta-eval
            if len(X_raw) > 8000:
                logging.info(f"Dataset {name} is very large ({len(X_raw)} rows). Downsampling to 8000 to prevent memory allocation errors.")
                try:
                    X_raw, _, y, _ = train_test_split(X_raw, y, train_size=8000, stratify=y, random_state=RANDOM_STATE)
                except ValueError:
                    X_raw, _, y, _ = train_test_split(X_raw, y, train_size=8000, random_state=RANDOM_STATE)
                    
            preprocessor = build_preprocess_pipeline(X_raw)

            meta = compute_meta_features(X_raw, y)
            meta.update({"dataset_id": dataset_id, "dataset_name": name})

            eval_df = evaluate_models(X_raw, y, preprocessor, cv=args.cv)
            eval_df.insert(0, "dataset_id", dataset_id)
            eval_df.insert(1, "dataset_name", name)

            best_df = eval_df.sort_values("mean_accuracy", ascending=False)
            best_model = best_df.iloc[0]["model"]
            meta["best_model"] = best_model

            meta_rows.append(meta)
            base_results_frames.append(eval_df)
        except Exception:
            logging.exception("Failed to process dataset %s", dataset_id)

    if not meta_rows:
        logging.error("No datasets were processed successfully. Exiting.")
        return

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(RESULTS_DIR / "meta_dataset.csv", index=False)

    base_perf = pd.concat(base_results_frames, ignore_index=True)
    base_perf.to_csv(RESULTS_DIR / "base_model_performance.csv", index=False)

    feature_cols = [
        "num_samples",
        "num_features",
        "class_imbalance_ratio",
        "label_entropy",
        "mean_feature_variance",
        "sparsity",
    ]

    meta_X = meta_df[feature_cols]
    meta_y = meta_df["best_model"]

    _, metrics = train_meta_model(
        meta_X,
        meta_y,
        feature_names=feature_cols,
        output_path=RESULTS_DIR / "feature_importance.png",
    )

    logging.info("Meta-model accuracy (%s): %.3f", metrics.get("mode"), metrics.get("accuracy", float("nan")))
    logging.info("Artifacts saved to %s", RESULTS_DIR.resolve())


if __name__ == "__main__":
    main()
