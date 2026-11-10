# ML Feature Combination Search for cRPA Parameter Prediction

This folder contains the machine learning code used in the following paper:

> **Physics-Motivated Machine Learning Prediction of Hubbard Interaction Parameters in Transition-Metal Oxides**  
> Jiyeon Kim, Indukuru Ramesh Reddy, Bongjae Kim, Sooran Kim  
> *J. Phys. Chem. Lett.* (2026). DOI: [10.1021/acs.jpclett.6c02654](https://doi.org/10.1021/acs.jpclett.6c02654)

## Overview

These scripts perform an exhaustive search over all combinations of the given descriptors and evaluate each combination with ensemble regression models using leave-one-out cross-validation (LOOCV). They were used to identify the optimal descriptor subsets for predicting cRPA-derived Hubbard parameters (U<sub>eff</sub>, V, J) of transition-metal oxides.

| File | Description |
|---|---|
| `RF_LOOCV.py` | Exhaustive descriptor search with Random Forest (`RandomForestRegressor`) |
| `GBR_LOOCV.py` | Exhaustive descriptor search with Gradient Boosting (`GradientBoostingRegressor`) |
| `XGB_LOOCV.py` | Exhaustive descriptor search with XGBoost (`XGBRegressor`) |
| `nested_CV_RF_GBR_XGB.py` | Fully nested LOOCV in which both the model (RF/GBR/XGB) and the descriptor subset are selected inside each outer fold |

All combinations are ranked by the MAE of the out-of-fold (LOOCV) predictions.

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- xgboost (required for `XGB_LOOCV.py` and `nested_CV_RF_GBR_XGB.py`)
- tqdm
- openpyxl

```bash
pip install pandas numpy scikit-learn xgboost tqdm openpyxl
```

## Tested Environment

The following package versions were used in the paper:

| Package | Version |
|---|---|
| Python | 3.7.7 |
| numpy | 1.19.1 |
| scikit-learn | 0.23.2 |
| xgboost | 1.5.1 |

`RF_LOOCV.py` and `GBR_LOOCV.py` automatically select the criterion/loss name matching the installed scikit-learn version (`'mse'`/`'ls'` for < 1.0, `'squared_error'` for ≥ 1.0). In `nested_CV_RF_GBR_XGB.py`, set `RF_CRITERION = "squared_error"` and `GBR_LOSS = "squared_error"` when using scikit-learn ≥ 1.0.

## Input Data Format

The dataset used in this study is available from the corresponding author upon reasonable request.

The input file should be a CSV file where:
- The first column contains the **sample names** (used as prediction labels)
- One column contains the **target variable** (y)
- A contiguous block of columns contains the **descriptors** (X)

Set the file path and the column positions in the CONFIG section of each script:

```python
chart = pd.read_csv('Dataset/cRPA_DATASET.csv')  # input file
X_train = chart.iloc[:, 6:]                       # descriptor columns (from the 7th column onwards)
y_train = chart.iloc[:, 3]                        # target column (4th column)
```

In `nested_CV_RF_GBR_XGB.py`, the corresponding settings are `DATA_FILE`, `FEATURE_START_COLUMN_INDEX`, `TARGET_COLUMN_INDEX`, and `MATERIAL_COLUMN_INDEX`. When changing the target, also change `result_name` (or `RESULT_DIR` and `RESULT_PREFIX`) so that results are not overwritten.

## Configuration

### Exhaustive search (`RF_LOOCV.py`, `GBR_LOOCV.py`, `XGB_LOOCV.py`)

| Parameter | Default | Description |
|---|---|---|
| `min_dimension`, `max_dimension` | 1, 12 | Range of the number of descriptors per combination |
| `cross_validation_type` | `LeaveOneOut()` | CV strategy (`LeaveOneOut()` or `KFold(n, ...)`) |
| `n_cpu` | 96 | Number of parallel processes |
| `result_root_folder` | `'result'` | Output directory |
| `result_name` | `'cRPA_Ueff_RF'`, `'cRPA_Ueff_GBR'`, `'cRPA_Ueff_XGB'` | Prefix of the output file names |

Model hyperparameters:

| Model | Hyperparameters |
|---|---|
| Random Forest | `n_estimators=250`, `max_features='sqrt'`, `random_state=40` |
| Gradient Boosting | `n_estimators=300`, `learning_rate=0.1`, `max_features='sqrt'`, least-squares loss, `random_state=40` |
| XGBoost | `n_estimators=300`, `learning_rate=0.1`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `objective='reg:squarederror'`, `random_state=40` |

### Fully nested LOOCV (`nested_CV_RF_GBR_XGB.py`)

- **Outer loop:** LOOCV over all samples.
- **Inner loop:** within each outer-training fold, every model (RF/GBR/XGB) and every descriptor subset (from `MIN_FEATURES` to `MAX_FEATURES` descriptors) is evaluated by inner LOOCV (`INNER_CV_MODE = "LOOCV"`; 5-fold `"KFOLD"` is also available).
- The candidate with the lowest inner MAE (RMSE as tie-breaker) is refitted on the outer-training data and used to predict the held-out sample.

Hyperparameters are the same as in the exhaustive search scripts.

## Usage

```bash
python RF_LOOCV.py
python GBR_LOOCV.py
python XGB_LOOCV.py
python nested_CV_RF_GBR_XGB.py
```

For n descriptors, the exhaustive search evaluates up to 2ⁿ − 1 descriptor combinations per model (e.g., 4,095 for 12 descriptors), and the nested LOOCV repeats this search for all three models inside every outer fold. Both are computationally intensive; use `n_cpu` / `N_CPU` > 1 to parallelize.

## Output

### Exhaustive search

Two Excel workbooks are written to `{result_root_folder}/` and updated after each descriptor count is finished:

**`{result_name}_1to{N}F_{cv}_MAE_sorted.xlsx`** (e.g., `cRPA_Ueff_RF_1to12F_LOOCV_MAE_sorted.xlsx`; N = maximum number of descriptors, cv = `LOOCV` or `{k}fold`) — an `All_results` sheet and one sheet per descriptor count (`1F`, `2F`, ...), sorted by `test_MAE`:

| Column | Description |
|---|---|
| `dimension` | Number of descriptors |
| `PAIR` | Descriptor names in the combination |
| `test_MAE`, `test_RMSE`, `test_R2` | Metrics of the out-of-fold (LOOCV) predictions |
| `cv_test_mae_mean`, `cv_test_rmse_mean` | Mean test metrics across folds |
| `cv_train_mae_mean`, `cv_train_rmse_mean`, `cv_train_r2_mean` | Mean training metrics across folds |
| `R2(normal)`, `MSE(normal)` | In-sample R² and MSE of the full-data fit |
| `importance_{descriptor}` | Feature importance of each selected descriptor (full-data fit) |

**`Prediction-{result_name}_1to{N}F_{cv}_MAE_sorted.xlsx`** — an `Actual_values` sheet and the out-of-fold prediction of each sample for every combination.

### Fully nested LOOCV

Written to `{RESULT_DIR}/{RESULT_PREFIX}_*.csv` (default: `result/cRPA_Ueff_nestedCV_*.csv`) and a combined `.xlsx`: outer-fold predictions, the performance summary, and the selection frequencies of models, descriptor counts, and descriptors.

## Citation

If you use this code, please cite the paper listed above (see the [main README](../README.md) for the BibTeX entry).
