# Regression-Based Brute-Force Search (BFS) for cRPA Parameter Prediction

This repository contains the brute-force feature combination search code used in the following paper:

> **[Physics-informed Machine Learning Prediction of Hubbard Interaction Parameters]**  
> [Jiyeon Kim, Indukuru Ramesh Reddy, Bongjae Kim, Sooran Kim]  
> *[Journal]*, [2026]. DOI: [DOI]

## Overview

This code performs an exhaustive regression-based brute-force search (BFS) by combining physically motivated feature transformations and evaluating all possible combinations using linear regression. It was used to discover interpretable analytical expressions for cRPA-derived Hubbard parameters (U, V, J) of transition metal oxides across layered, perovskite, spinel, and olivine structures.

For each input feature, the following transformations are generated:

| Transformation | Symbol |
|---|---|
| Constant | 1 |
| Identity | x |
| Inverse | 1/x |
| Square root | √x |
| Inverse square root | 1/√x |
| Square | x² |
| Inverse square | 1/x² |
| Cube | x³ |
| Inverse cube | 1/x³ |
| Natural log | ln(1+x) |
| Inverse log | 1/ln(1+x) |
| Exponential | exp(x) |
| Inverse exponential | 1/exp(x) |
| Exp of inverse | exp(1/x) |
| Inverse exp of inverse | 1/exp(1/x) |

Terms are constructed by multiplying `number of combined features` transformed features together, and the model selects `dimension` such terms to form a linear regression equation:

```
y = c0·(term0) + c1·(term1) + ... + intercept
```

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- tqdm
- openpyxl (for `.xlsx` input/output)

Install dependencies:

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

All settings are controlled via `bfs_config.ini`. On the first run, if the file does not exist, it is automatically generated with a template.

```ini
[Data Info]
data file = Dataset/cRPA_DATA.xlsx   ; CSV or Excel file path
index column = List                  ; Sample name column (leave blank if none)
y column = U_eff                     ; Target variable column name

[Feature Generation Option]
dimension = 3                        ; Number of terms in the linear model
number of combined features = 1      ; Number of features multiplied per term

[Calculation Option]
how many cpu = 8                     ; Parallel processes (default: 1)
do test = false                      ; true/false — enable train/test split
test size =                          ; Float (default: 0.2), used if do test = true
random seed =                        ; Int (default: blank = random)

[Result File Option]
result root folder = result          ; Output directory
result sub folder =                  ; Sub-directory (optional)
result name = my_result              ; Output file name (no extension)
result file format = xlsx            ; csv or xlsx (default: csv)
```

## Usage

```bash
python main.py
```

The script reads settings from `bfs_config.ini`, searches all valid feature combinations, and saves the top results (up to 5,000 by train R²) to the output file.

## Output

A single CSV or Excel file sorted by `train R²` (descending), with columns:

| Column | Description |
|---|---|
| `f0`, `f1`, ... | Feature term names |
| `coef_0`, `coef_1`, ... | Linear regression coefficients |
| `intercept_` | Intercept term |
| `train R2` | Training R² |
| `train RMSE` | Training RMSE |
| `test R2` | Test R² (only if `do test = true`) |
| `test RMSE` | Test RMSE (only if `do test = true`) |

## Citation

If you use this code, please cite:

```
[BibTeX entry]
```
