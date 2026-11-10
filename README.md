# Hubbard Parameter Prediction via Feature Combination Search

This repository contains the codes used in the following paper:

> **Physics-Motivated Machine Learning Prediction of Hubbard Interaction Parameters in Transition-Metal Oxides**  
> Jiyeon Kim, Indukuru Ramesh Reddy, Bongjae Kim, Sooran Kim  
> *J. Phys. Chem. Lett.* (2026). DOI: [10.1021/acs.jpclett.6c02654](https://doi.org/10.1021/acs.jpclett.6c02654)

## Overview

We predict cRPA-derived Hubbard parameters (effective on-site U<sub>eff</sub>, intersite V, and Hund's coupling J) of transition-metal oxides across layered, perovskite, spinel, and olivine structures using two complementary feature combination search approaches:

| Folder | Method | Model | Validation |
|---|---|---|---|
| [`ML_feature_search/`](ML_feature_search/) | Exhaustive feature combination search | Random Forest, Gradient Boosting, XGBoost | LOOCV, fully nested LOOCV |
| [`BFS_regression/`](BFS_regression/) | Regression-based brute-force search (BrFS) | Linear regression with feature transformations | Exact OLS LOOCV (PRESS) |

The ML approach identifies the optimal descriptor subset for ensemble regression models. The BrFS approach discovers interpretable analytical expressions by exhaustively combining physically motivated feature transformations. In both approaches, candidates are ranked by the leave-one-out cross-validation (LOOCV) mean absolute error (MAE).

## Repository Structure

```
├── ML_feature_search/
│   ├── README.md
│   ├── RF_LOOCV.py
│   ├── GBR_LOOCV.py
│   ├── XGB_LOOCV.py
│   └── nested_CV_RF_GBR_XGB.py
└── BFS_regression/
    ├── README.md
    ├── main_LOOCV.py
    ├── bfs_config.ini
    ├── configs.py
    ├── FeatureGenerator.py
    ├── regressor_LOOCV.py
    ├── taskManager.py
    └── utils.py
```

See each subfolder's `README.md` for usage details and configuration options.

## Version History

| Version | Description |
|---|---|
| Current (`main`) | LOOCV-based workflow used for the published version of the paper |
| `v1-submission` (tag) | Initial-submission version (train/test split and k-fold CV) |

## Dataset

The dataset used in this study is available from the corresponding author upon reasonable request.

## Citation

If you use this code, please cite:

```bibtex
@article{Kim2026HubbardML,
  title   = {Physics-Motivated Machine Learning Prediction of Hubbard Interaction Parameters in Transition-Metal Oxides},
  author  = {Kim, Jiyeon and Reddy, Indukuru Ramesh and Kim, Bongjae and Kim, Sooran},
  journal = {J. Phys. Chem. Lett.},
  year    = {2026},
  doi     = {10.1021/acs.jpclett.6c02654}
}
```
