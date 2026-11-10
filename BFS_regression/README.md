# Regression-Based Brute-Force Search (BrFS) for cRPA Parameter Prediction

This folder contains the brute-force feature combination search code used in the following paper:

> **Physics-Motivated Machine Learning Prediction of Hubbard Interaction Parameters in Transition-Metal Oxides**  
> Jiyeon Kim, Indukuru Ramesh Reddy, Bongjae Kim, Sooran Kim  
> *J. Phys. Chem. Lett.* (2026). DOI: [10.1021/acs.jpclett.6c02654](https://doi.org/10.1021/acs.jpclett.6c02654)

## Overview

This code performs an exhaustive regression-based brute-force search (BrFS) by combining physically motivated feature transformations and evaluating every candidate expression with linear regression. It was used to discover interpretable analytical expressions for cRPA-derived Hubbard parameters (U<sub>eff</sub>, V, J) of transition-metal oxides.

For each input feature, the following transformations are generated:

| Transformation | Symbol | Name in output |
|---|---|---|
| Constant | 1 | `unit( x )` |
| Identity | x | `x( x )` |
| Inverse | 1/x | `inv_x( x )` |
| Square root | √x | `sqrt( x )` |
| Inverse square root | 1/√x | `inv_sqrt( x )` |
| Square | x² | `square( x )` |
| Inverse square | 1/x² | `inv_square( x )` |
| Cube | x³ | `cubic( x )` |
| Inverse cube | 1/x³ | `inv_cubic( x )` |
| Natural log | ln(1+x) | `ln( 1 + x )` |
| Inverse log | 1/ln(1+x) | `inv_ln( 1 + x )` |
| Exponential | exp(x) | `exp( x )` |
| Inverse exponential | 1/exp(x) | `inv_exp( x )` |
| Exp of inverse | exp(1/x) | `exp_inv_x( x )` |
| Inverse exp of inverse | 1/exp(1/x) | `inv_exp_inv_x( x )` |

Terms are constructed by multiplying `number of combined features` transformed features together (*n*F), and each candidate expression consists of `dimension` such terms (*m*C):

```
y = c0·(term0) + c1·(term1) + ... + intercept
```

For example, `dimension = 2` and `number of combined features = 1` corresponds to the 2C1F search.

## Validation: exact OLS LOOCV

Every candidate expression is evaluated by leave-one-out cross-validation (LOOCV). For ordinary least squares, the LOOCV prediction can be obtained analytically from a single fit on the full data set using the diagonal elements h<sub>ii</sub> of the hat matrix (PRESS residuals):

```
e_i(LOO) = e_i / (1 - h_ii)
ŷ_i(LOO) = y_i - e_i(LOO)
```

This is exactly equivalent to refitting the model N times (apart from floating-point round-off), so every candidate can be validated by LOOCV at the cost of a single fit. Candidates are ranked by LOOCV MAE. Candidates whose fit fails or for which 1 − h<sub>ii</sub> ≈ 0 are discarded.

> **Note.** Candidates containing numerically extreme terms (e.g., `inv_exp` of a large-valued feature, ~10⁻³⁰) are ill-conditioned, and their coefficients may differ between platforms or library versions. Such candidates have large LOOCV errors and do not affect the top-ranked expressions.

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- tqdm
- openpyxl (for `.xlsx` input/output)

```bash
pip install pandas numpy scikit-learn tqdm openpyxl
```

## Tested Environment

The following package versions were used in the paper:

| Package | Version |
|---|---|
| Python | 3.7.7 |
| numpy | 1.19.1 |
| scikit-learn | 0.23.2 |

## Input Data Format

The dataset used in this study is available from the corresponding author upon reasonable request.

The input file should be a CSV or Excel file where:
- One column is the **sample index** (set as `index column`)
- One column is the **target variable** (set as `y column`)
- All remaining columns are treated as **input features**

## Configuration

All settings are controlled via `bfs_config.ini`. If the file does not exist, a template is generated automatically on the first run.

```ini
[Data Info]
data file = Dataset/cRPA_DATASET.xlsx  ; CSV or Excel file path
index column = List                    ; Sample name column (leave blank if none)
y column = U_eff                       ; Target variable column name

[Feature Generation Option]
dimension = 2                          ; Number of terms in the linear model (mC)
number of combined features = 1        ; Number of features multiplied per term (nF)

[Calculation Option]
how many cpu = 48                      ; Number of parallel processes (default: 1)
do test = false                        ; Not used (kept for compatibility); LOOCV is always applied
test size =                            ; Not used
random seed =                          ; Not used

[Result File Option]
result root folder = result            ; Output directory
result sub folder =                    ; Sub-directory (optional)
result name = cRPA_BFS_2C1F            ; Output file name (no extension)
result file format = xlsx              ; csv or xlsx (default: csv)
```

## Usage

```bash
python main_LOOCV.py
```

The script reads settings from `bfs_config.ini`, evaluates all candidate expressions with exact LOOCV, and saves the best 5,000 candidates (ranked by LOOCV MAE) to the output file. All candidates are evaluated; the 5,000 limit applies only to the saved output.

## Output

`{result root folder}/{result sub folder}/{result name}_allcandidate_LOOCV.{csv|xlsx}`, sorted by `LOOCV MAE` (ascending), with columns:

| Column | Description |
|---|---|
| `f0`, `f1`, ... | Term names |
| `coef_0`, `coef_1`, ... | Linear regression coefficients (full-data fit) |
| `intercept_` | Intercept (full-data fit) |
| `train R2`, `train RMSE` | In-sample R² and RMSE of the full-data fit |
| `LOOCV R2`, `LOOCV RMSE`, `LOOCV MAE` | R², RMSE, and MAE of the LOOCV predictions |

## Citation

If you use this code, please cite the paper listed above (see the [main README](../README.md) for the BibTeX entry).
