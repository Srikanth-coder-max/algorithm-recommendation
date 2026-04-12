# Meta-Learning Algorithm Recommendation System

This project trains a meta-model that recommends the best-performing ML algorithm for a classification dataset using meta-features derived from dataset characteristics.

## Project Structure
```
project/
├─ data/                 # OpenML cache
├─ results/              # Generated artifacts
├─ src/
│  ├─ download.py        # OpenML download helpers
│  ├─ preprocess.py      # Feature preprocessing utilities
│  ├─ meta_features.py   # Meta-feature computation
│  ├─ base_models.py     # Base model evaluation
│  └─ meta_model.py      # Meta-model training & plotting
├─ main.py               # End-to-end orchestration
├─ requirements.txt
└─ notebook.ipynb        # Optional interactive walkthrough
```

## Pipeline
1. Download multiple OpenML classification datasets (configurable ids).
2. Handle missing values, encode categoricals, and scale numerics via a unified preprocessing pipeline.
3. Compute meta-features: number of samples, number of features, class imbalance ratio, label entropy, mean feature variance, sparsity.
4. Train/evaluate base algorithms with cross-validation: Logistic Regression, KNN, Decision Tree, Random Forest, SVM.
5. Determine the best algorithm per dataset and build a meta-dataset (meta-features as X, best algorithm as y).
6. Train a Random Forest meta-model to predict the best algorithm.
7. Produce artifacts: meta-dataset CSV, base model performance table, meta-model accuracy, feature-importance plot.

## Setup
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Usage
Set your OpenML API key (optional if you keep the default provided key):
```bash
set OPENML_API_KEY=your_key_here  # Windows PowerShell: $Env:OPENML_API_KEY="your_key_here"
```

Run the full pipeline with default dataset ids:
```bash
python main.py
```

Customize dataset ids and CV folds:
```bash
python main.py --dataset-ids 61,37,1461,44 --cv 5
```

Outputs are written to `results/`:
- `meta_dataset.csv`: meta-features with best algorithm label
- `base_model_performance.csv`: cross-validation performance per algorithm and dataset
- `feature_importance.png`: meta-model feature importances

## Notebook
`notebook.ipynb` offers an interactive version of the pipeline using the same modules. Open it in VS Code or Jupyter to explore and visualize results.
