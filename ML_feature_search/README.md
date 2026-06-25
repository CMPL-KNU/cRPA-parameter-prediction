# ML Feature Combination Search for cRPA Parameter Prediction

This repository contains the machine learning code used in the following paper:

> **[Physics-informed Machine Learning Prediction of Hubbard Interaction Parameters]**  
> [Jiyeon Kim, Indukuru Ramesh Reddy, Bongjae Kim, Sooran Kim]  
> *[Journal]*, [2026]. DOI: [DOI]

## Overview

This code performs an exhaustive search over all combinations of `N` features from a given descriptor set and evaluates each combination using regression models with cross-validation. It was used to identify the optimal feature subset for predicting cRPA-derived Hubbard parameters (U, V, J) of transition metal oxides across layered, perovskite, spinel, and olivine structures.

Three regression models are provided:

| File | Model |
|---|---|
| `XG_feature_combo_search.py` | XGBoost (`XGBRegressor`) |
| `GBR_feature_combo_search.py` | Gradient Boosting (`GradientBoostingRegressor`) |
| `RF_feature_combo_search.py` | Random Forest (`RandomForestRegressor`) |

For each feature combination, the code reports:
- Cross-validation R² and RMSE (mean across folds)
- R² and RMSE computed from aggregated CV predictions
- Training R² and MSE (full-data fit)
- Feature importances (Gini) for each selected feature

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- xgboost (required only for `XG_feature_combo_search.py`)
- tqdm

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost tqdm
```

## Tested Environment

The following package versions were used in the paper:

| Package | Version |
|---|---|
| Python | 3.7.7 |
| numpy | 1.19.1 |
| scikit-learn | 0.23.2 |
| xgboost | 1.5.1 |

## Input Data Format

The dataset used in this study is available from the corresponding author upon reasonable request.

Set the path to your CSV file in the CONFIG section of each script:

```python
chart = pd.read_csv("Dataset/cRPA_DATA.csv")
```

| Column index | Content |
|---|---|
| 0 | Sample name (used as prediction label) |
| 3 | Target variable (y) |
| 6 onwards | Features (X) |

To change the target or feature columns, edit the CONFIG section:

```python
X_train = chart.iloc[:, 6:]  # feature columns
y_train = chart.iloc[:, 3]   # target column
```

## Configuration

All user-adjustable settings are in the `CONFIG` block at the top of each script. Common parameters:

| Parameter | Default | Description |
|---|---|---|
| `dimension` | 4 | Number of features per combination |
| `cross_validation_type` | `LeaveOneOut()` | CV strategy (`LeaveOneOut()` or `KFold(n)`) |
| `n_cpu` | 8 | Number of parallel processes |
| `result_root_folder` | `"rf"` | Output directory |

Model-specific hyperparameters:

**XGBoost** (`XG_feature_combo_search.py`):

| Parameter | Default | Description |
|---|---|---|
| `n_estimators` | 300 | Number of boosting rounds |
| `learning_rate` | 0.1 | Step size shrinkage |
| `max_depth` | 6 | Maximum tree depth |
| `subsample` | 0.8 | Fraction of samples per tree |
| `colsample_bytree` | 0.8 | Fraction of features per tree |
| `random_state` | 40 | Random seed for reproducibility |

**Gradient Boosting** (`GBR_feature_combo_search.py`):

| Parameter | Default | Description |
|---|---|---|
| `n_estimators` | 300 | Number of boosting rounds |
| `learning_rate` | 0.1 | Step size shrinkage |
| `max_features` | `'sqrt'` | Feature subset size per split (√n_features) |
| `loss` | `'ls'` | Loss function (least squares; use `'squared_error'` for scikit-learn ≥ 1.0) |
| `random_state` | 40 | Random seed for reproducibility |

**Random Forest** (`RF_feature_combo_search.py`):

| Parameter | Default | Description |
|---|---|---|
| `n_estimators` | 250 | Number of trees |
| `criterion` | `'mse'` | Split quality measure |
| `max_features` | `'sqrt'` | Feature subset size per split (√n_features) |
| `random_state` | 40 | Random seed for reproducibility |

## Usage

```bash
python XG_feature_combo_search.py
python GBR_feature_combo_search.py
python RF_feature_combo_search.py
```

Each script evaluates all C(n_features, dimension) feature combinations. With LOOCV this is computationally intensive — use `n_cpu > 1` to parallelize across combinations.

## Output

Results are saved to `{result_root_folder}/`:

**`{result_name}_{dimension}F_{cv_info}.csv`** — one row per feature combination:

| Column | Description |
|---|---|
| `PAIR` | Feature names in the combination |
| `rmse_of_cv_predcition` | RMSE from aggregated CV predictions |
| `r2_of_cv_predcition` | R² from aggregated CV predictions |
| `cv_test_rmse_mean` | Mean CV test RMSE across folds |
| `cv_test_r2_mean` | Mean CV test R² across folds |
| `cv_train_rmse_mean` | Mean CV train RMSE across folds |
| `cv_train_r2_mean` | Mean CV train R² across folds |
| `[feature columns]` | Gini feature importance (NaN if not in combination) |
| `R2(normal)` | Train R² (full-data fit) |
| `MSE(normal)` | Train MSE (full-data fit) |

**`Prediction-{result_name}_{dimension}F_{cv_info}.csv`** — CV predictions for each sample, indexed by feature combination.

## Citation

If you use this code, please cite:

```
[BibTeX entry]
```
