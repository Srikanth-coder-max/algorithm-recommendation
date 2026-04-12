from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from tqdm.auto import tqdm

RANDOM_STATE = 42
logger = logging.getLogger("base_models")


def get_base_models() -> Dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, n_jobs=-1),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "decision_tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "gaussian_nb": GaussianNB(),
        "svm": SVC(kernel="rbf", gamma="scale"),
    }


def evaluate_models(X: pd.DataFrame, y: pd.Series, preprocessor, cv: int = 5) -> pd.DataFrame:
    results: List[dict] = []
    models = get_base_models()
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    to_dense = FunctionTransformer(lambda X: X.toarray() if hasattr(X, "toarray") else X, accept_sparse=True)

    for name, model in tqdm(models.items(), desc="CV base models"):
        try:
            steps = [("preprocess", preprocessor)]
            if name == "gaussian_nb":
                # GaussianNB requires dense input
                steps.append(("to_dense", to_dense))
            steps.append(("clf", model))

            pipeline = Pipeline(steps)
            scores = cross_val_score(
                pipeline,
                X,
                y,
                cv=splitter,
                scoring="accuracy",
                n_jobs=-1,
            )
            results.append(
                {
                    "model": name,
                    "mean_accuracy": float(np.mean(scores)),
                    "std_accuracy": float(np.std(scores)),
                }
            )
        except Exception:
            logger.exception("Evaluation failed for model %s", name)

    return pd.DataFrame(results)
