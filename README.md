# Hubbard Parameter Prediction via Feature Combination Search

This repository contains the codes used in the following paper:

> **[Physics-informed Machine Learning Prediction of Hubbard Interaction Parameters]**  
> [Jiyeon Kim, Indukuru Ramesh Reddy, Bongjae Kim, Sooran Kim]  
> *[Journal]*, [2026]. DOI: [DOI]

## Overview

We predict cRPA-derived Hubbard parameters (U, V, J) of transition metal oxides across layered, perovskite, spinel, and olivine structures using two complementary feature combination search approaches:

| Folder | Method | Model |
|---|---|---|
| [`ML_feature_search/`](ML_feature_search/) | Exhaustive feature combination search with cross-validation | XGBoost, Gradient Boosting, Random Forest |
| [`BFS_regression/`](BFS_regression/) | Regression-based brute-force search (BFS) | Linear Regression with feature transformations |

The ML approach identifies the optimal feature subset for ensemble regression models. The BFS approach discovers interpretable analytical expressions by exhaustively combining physically motivated feature transformations.

## Repository Structure

```
├── ML_feature_search/
│   ├── README.md
│   ├── XG_feature_combo_search.py
│   ├── GBR_feature_combo_search.py
│   └── RF_feature_combo_search.py
└── BFS_regression/
    ├── README.md
    ├── main.py
    ├── bfs_config.ini
    ├── configs.py
    ├── FeatureGenerator.py
    ├── regressor.py
    ├── taskManager.py
    └── utils.py
```

See each subfolder's `README.md` for usage details and configuration options.

## Dataset

The dataset used in this study is available from the corresponding author upon reasonable request.

## Citation

If you use this code, please cite:

```
[BibTeX entry]
```
