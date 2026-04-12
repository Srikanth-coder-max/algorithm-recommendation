# Algorithm Recommendation Project Overview

## Purpose
Build a meta-learning pipeline that recommends a classification algorithm for a new tabular dataset by learning from prior datasets and their meta-features.

## Pipeline at a Glance
1. Download datasets from OpenML.
2. Preprocess: infer column types, impute missing values, one-hot encode categoricals, scale numerics.
3. Compute meta-features per dataset (size, dimensionality, imbalance, entropy, variance, sparsity).
4. Evaluate a set of base models with cross-validation on each dataset.
5. Pick the best-performing model per dataset (with tie-breaks).
6. Build a meta-dataset: meta-features → winning model label.
7. Train a meta-model (RandomForest) to map meta-features to the best algorithm.
8. Save artifacts (meta-dataset, plots, meta-model bundle) and provide a helper to recommend an algorithm for a new dataset.

## Repository Structure (key files)
- `main.py`: Entry point (if used) to run the pipeline.
- `notebook.ipynb`: End-to-end workflow, plots, and validation on a held-out dataset.
- `src/download.py`: OpenML download helper (`fetch_dataset`).
- `src/preprocess.py`: Preprocessing pipeline builder (`build_preprocess_pipeline`) and utility to produce numeric data for meta-features.
- `src/meta_features.py`: Computes task-level meta-features (num_samples, num_features, class_imbalance_ratio, label_entropy, mean_feature_variance, sparsity).
- `src/base_models.py`: Defines/evaluates base classifiers (logistic_regression, knn, decision_tree, random_forest, gradient_boosting, gaussian_nb with dense transform, svm) via CV.
- `src/meta_model.py`: Trains the RandomForest meta-model, handles CV/holdout fallbacks, and plots feature importances.
- `results/`: Saved artifacts (meta_dataset.csv, feature_importance.png, algorithm_accuracy_heatmap.png, boxplot, similarity plot, meta_model.joblib).

## Data and Meta-Features
- Datasets: 12 OpenML IDs (e.g., adult, bank-marketing, spambase, credit-g, cmc, heart-statlog, diabetes, wdbc, iris, wine, vehicle, user-knowledge). Validation used a new dataset (arrhythmia, id=1017).
- Meta-features:
  - `num_samples`: Rows after preprocessing.
  - `num_features`: Columns after one-hot encoding.
  - `class_imbalance_ratio`: Max/min class count.
  - `label_entropy`: Entropy of class distribution.
  - `mean_feature_variance`: Mean variance across numeric columns post-encoding.
  - `sparsity`: Fraction of zeros after one-hot encoding.

## Base Models and Evaluation
- Models: logistic_regression, knn, decision_tree, random_forest (200 trees), gradient_boosting, gaussian_nb (with dense transform), svm (RBF).
- CV: StratifiedKFold (default 5 folds) with n_jobs=-1 where supported. Results aggregated into `base_perf`.

## Best-Model Selection
- For each dataset, pick the model with highest mean_accuracy; apply a tie-break order if needed.
- Build `meta_df`: meta-features + `best_model` label; saved to `results/meta_dataset.csv`.

## Meta-Model
- Estimator: RandomForestClassifier (400 trees, max_features="sqrt", n_jobs=-1).
- Training logic: stratified holdout if each class has >=2 samples; else small CV if possible; else train_only with accuracy=nan when classes are too small.
- Feature importance plot saved to `results/feature_importance.png`.
- Bundle saved to `results/meta_model.joblib` with feature order and metrics.

## Recommendation Helper
- Defined in the notebook: `recommend_algorithm(new_meta_row)` loads the bundle and predicts the algorithm for a single-row meta-feature DataFrame with the exact `feature_cols`.
- To use on a new dataset:
  1) Download and split out target.
  2) Compute meta-features via `compute_meta_features`.
  3) Create a 1-row DataFrame with columns in `feature_cols` order.
  4) Call `recommend_algorithm(new_meta_row)`.

## Validation on Held-Out Dataset
- New dataset: arrhythmia (OpenML id=1017, not in training set).
- Meta-model recommended: svm (CV ≈ 0.783 ± 0.023).
- Actual best base model: gradient_boosting (CV ≈ 0.812 ± 0.048).
- Indicates the meta-model needs more diverse meta-data (more datasets) to improve generalization.

## Improving Accuracy & Speed
- Accuracy: add more datasets to meta_dataset, especially with varied sizes/imbalance; retrain meta-model. Consider more meta-features or calibrating with repeated CV.
- Speed: reduce CV folds or subsample very large datasets during experimentation; lower tree counts for forests/GBM while iterating.

## How to Export to PDF
You can export `results/project_overview.md` (this file) or `notebook.ipynb` to PDF via VS Code/Jupyter (Print to PDF) or `pandoc`:
```
pandoc results/project_overview.md -o results/project_overview.pdf
```
