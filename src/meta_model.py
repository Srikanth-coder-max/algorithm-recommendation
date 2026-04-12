from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Sequence, Tuple, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

logger = logging.getLogger("meta_model")

RANDOM_STATE = 42


def train_meta_model(
    meta_X: pd.DataFrame,
    meta_y: pd.Series,
    feature_names: Sequence[str],
    output_path: str | Path,
) -> Tuple[Any, Dict[str, float]]:
    
    # Using an ensemble of Random Forest and Gradient Boosting to increase Meta-Model accuracy
    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_features="sqrt",
    )
    gb = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.08,
        random_state=RANDOM_STATE,
    )
    
    model = VotingClassifier(
        estimators=[('rf', rf), ('gb', gb)],
        voting='soft'
    )

    metrics: Dict[str, float] = {}
    min_class_count = int(meta_y.value_counts().min()) if not meta_y.empty else 0

    try:
        if min_class_count < 2:
            raise ValueError("Not enough samples per class for stratified split")

        X_train, X_test, y_train, y_test = train_test_split(
            meta_X,
            meta_y,
            test_size=0.3,
            stratify=meta_y,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics["accuracy"] = float(accuracy_score(y_test, preds))
        metrics["mode"] = "holdout"
    except ValueError:
        # Fallback to cross-validation when stratified split is impossible (e.g., tiny per-class counts)
        cv = min(3, min_class_count)

        if cv >= 2 and meta_y.nunique() > 1:
            splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
            scores = cross_val_score(model, meta_X, meta_y, cv=splitter, scoring="accuracy", n_jobs=-1)
            model.fit(meta_X, meta_y)
            metrics["accuracy"] = float(scores.mean())
            metrics["std"] = float(scores.std())
            metrics["mode"] = "cv"
        else:
            # Last resort: fit on all data; accuracy undefined with single sample per class
            model.fit(meta_X, meta_y)
            metrics["accuracy"] = float("nan")
            metrics["mode"] = "train_only"

    try:
        plot_feature_importance(model, feature_names, output_path)
    except Exception:
        logger.exception("Failed to plot feature importances")
    return model, metrics


def plot_feature_importance(model: Any, feature_names: Sequence[str], output_path: str | Path) -> None:
    # Extract importances from the internal Random Forest layer of the VotingClassifier
    if hasattr(model, "estimators_"):
        importances = model.estimators_[0].feature_importances_
    else:
        importances = model.feature_importances_
        
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="importance", y="feature", palette="Blues_r")
    plt.title("Meta-Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
