#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Nested CV for U_eff: RF / GBR / XGB + feature-subset selection.

Outer CV: LOOCV.
Inner CV: configurable 5-fold KFold (default) or LOOCV.
Inside EACH outer fold, search RF/GBR/XGB and every non-empty subset
of the 12 descriptors. Select by inner OOF MAE (RMSE tie-breaker),
refit on all outer-training data, then predict the untouched outer sample.
"""

import os
import time
import math
import warnings
import itertools
import multiprocessing as mp

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================
DATA_FILE = "Dataset/cRPA_DATASET.csv"
TARGET_COLUMN_INDEX = 3          # original scripts: 4th column = U_eff
FEATURE_START_COLUMN_INDEX = 6  # original scripts: descriptors from 7th column
MATERIAL_COLUMN_INDEX = 0

# Nested CV
INNER_CV_MODE = "LOOCV"     # "KFOLD" or "LOOCV"
INNER_N_SPLITS = 5 # only used when INNER_CV_MODE = "KFOLD"
INNER_SHUFFLE = True
INNER_RANDOM_STATE = 40
INNER_SELECTION_METRIC = "MAE"  # "MAE" or "RMSE"

# Search all subset sizes
MIN_FEATURES = 1
MAX_FEATURES = 12

# Parallelization across model/feature candidates
N_CPU = 96

# Original RF settings
RF_N_ESTIMATORS = 250
RF_MAX_FEATURES = "sqrt"
RF_RANDOM_STATE = 40
RF_CRITERION = "mse"  # old sklearn; use "squared_error" in newer sklearn

# Original GBR settings
GBR_N_ESTIMATORS = 300
GBR_LEARNING_RATE = 0.1
GBR_RANDOM_STATE = 40
GBR_LOSS = "ls"       # old sklearn; use "squared_error" in newer sklearn
GBR_MAX_FEATURES = "sqrt"

# Original XGB settings
XGB_N_ESTIMATORS = 300
XGB_LEARNING_RATE = 0.1
XGB_MAX_DEPTH = 6
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_RANDOM_STATE = 40
XGB_OBJECTIVE = "reg:squarederror"

RESULT_DIR = "result"
RESULT_PREFIX = "cRPA_Ueff_nestedCV"


def make_model(model_name):
    if model_name == "RF":
        return RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            criterion=RF_CRITERION,
            max_features=RF_MAX_FEATURES,
            random_state=RF_RANDOM_STATE,
            n_jobs=1,
        )
    if model_name == "GBR":
        return GradientBoostingRegressor(
            n_estimators=GBR_N_ESTIMATORS,
            learning_rate=GBR_LEARNING_RATE,
            random_state=GBR_RANDOM_STATE,
            loss=GBR_LOSS,
            max_features=GBR_MAX_FEATURES,
        )
    if model_name == "XGB":
        return XGBRegressor(
            n_estimators=XGB_N_ESTIMATORS,
            learning_rate=XGB_LEARNING_RATE,
            max_depth=XGB_MAX_DEPTH,
            subsample=XGB_SUBSAMPLE,
            colsample_bytree=XGB_COLSAMPLE_BYTREE,
            random_state=XGB_RANDOM_STATE,
            n_jobs=1,
            objective=XGB_OBJECTIVE,
            verbosity=0,
        )
    raise ValueError("Unknown model: %s" % model_name)


def make_inner_splits(n_samples, outer_fold):
    dummy = np.arange(n_samples)
    if INNER_CV_MODE.upper() == "LOOCV":
        return list(LeaveOneOut().split(dummy))
    if INNER_CV_MODE.upper() == "KFOLD":
        cv = KFold(
            n_splits=INNER_N_SPLITS,
            shuffle=INNER_SHUFFLE,
            random_state=(INNER_RANDOM_STATE + outer_fold) if INNER_SHUFFLE else None,
        )
        return list(cv.split(dummy))
    raise ValueError("INNER_CV_MODE must be KFOLD or LOOCV")


def evaluate_candidate(args):
    model_name, feature_idx, X_outer_train, y_outer_train, inner_splits = args
    X_sub = X_outer_train[:, feature_idx]
    pred = np.empty(len(y_outer_train), dtype=float)

    for tr, va in inner_splits:
        model = make_model(model_name)
        model.fit(X_sub[tr], y_outer_train[tr])
        pred[va] = model.predict(X_sub[va])

    mae = float(mean_absolute_error(y_outer_train, pred))
    rmse = float(math.sqrt(mean_squared_error(y_outer_train, pred)))
    r2 = float(r2_score(y_outer_train, pred))
    return {
        "model": model_name,
        "feature_idx": tuple(feature_idx),
        "n_features": len(feature_idx),
        "inner_MAE": mae,
        "inner_RMSE": rmse,
        "inner_R2": r2,
    }


def sort_key(r):
    if INNER_SELECTION_METRIC.upper() == "MAE":
        return (r["inner_MAE"], r["inner_RMSE"], r["model"], r["feature_idx"])
    if INNER_SELECTION_METRIC.upper() == "RMSE":
        return (r["inner_RMSE"], r["inner_MAE"], r["model"], r["feature_idx"])
    raise ValueError("INNER_SELECTION_METRIC must be MAE or RMSE")


def make_feature_subsets(n_total):
    subsets = []
    for nfeat in range(MIN_FEATURES, min(MAX_FEATURES, n_total) + 1):
        subsets.extend(itertools.combinations(range(n_total), nfeat))
    return subsets


def main():
    t0 = time.time()
    chart = pd.read_csv(DATA_FILE)

    X_df = chart.iloc[:, FEATURE_START_COLUMN_INDEX:].copy()
    y = chart.iloc[:, TARGET_COLUMN_INDEX].to_numpy(dtype=float)
    X = X_df.to_numpy(dtype=float)
    feature_names = list(X_df.columns)
    material_names = chart.iloc[:, MATERIAL_COLUMN_INDEX].astype(str).to_numpy()

    n_samples, n_total_features = X.shape
    subsets = make_feature_subsets(n_total_features)
    candidates = [(m, s) for m in ("RF", "GBR", "XGB") for s in subsets]

    print("=" * 80)
    print("Nested CV: RF / GBR / XGB + feature subset selection")
    print("N samples             :", n_samples)
    print("N descriptors         :", n_total_features)
    print("Outer CV              : LOOCV")
    print("Inner CV              :", INNER_CV_MODE)
    if INNER_CV_MODE.upper() == "KFOLD":
        print("Inner folds           :", INNER_N_SPLITS)
    print("Inner selection       :", INNER_SELECTION_METRIC)
    print("Feature subsets/model :", len(subsets))
    print("Candidates/outer fold :", len(candidates))
    print("=" * 80)

    outer_rows = []
    best_by_model_rows = []
    outer = LeaveOneOut()

    pool = mp.Pool(processes=N_CPU)
    try:
        for outer_fold, (otr, ote) in enumerate(outer.split(X), start=1):
            tfold = time.time()
            Xtr, ytr = X[otr], y[otr]
            Xte, yte = X[ote], y[ote]
            inner_splits = make_inner_splits(len(otr), outer_fold)

            args = [(m, s, Xtr, ytr, inner_splits) for m, s in candidates]
            chunksize = max(1, len(args) // (N_CPU * 20))
            results = pool.map(evaluate_candidate, args, chunksize=chunksize)

            # Overall best model + subset
            best = min(results, key=sort_key)
            idx = list(best["feature_idx"])
            feats = [feature_names[i] for i in idx]

            model = make_model(best["model"])
            model.fit(Xtr[:, idx], ytr)
            pred = float(model.predict(Xte[:, idx])[0])
            true = float(yte[0])
            err = pred - true

            row = {
                "outer_fold": outer_fold,
                "held_out": material_names[ote[0]],
                "y_true": true,
                "y_pred": pred,
                "error": err,
                "abs_error": abs(err),
                "squared_error": err ** 2,
                "selected_model": best["model"],
                "selected_n_features": best["n_features"],
                "selected_features": " | ".join(feats),
                "inner_best_MAE": best["inner_MAE"],
                "inner_best_RMSE": best["inner_RMSE"],
                "inner_best_R2": best["inner_R2"],
                "outer_train_N": len(otr),
                "outer_test_N": len(ote),
            }
            for feat in feature_names:
                row["selected__" + feat] = int(feat in feats)
            outer_rows.append(row)

            # Best subset within each model (same calculations, no extra fits)
            for model_name in ("RF", "GBR", "XGB"):
                rr = [r for r in results if r["model"] == model_name]
                bm = min(rr, key=sort_key)
                bidx = list(bm["feature_idx"])
                bfeats = [feature_names[i] for i in bidx]
                best_by_model_rows.append({
                    "outer_fold": outer_fold,
                    "held_out": material_names[ote[0]],
                    "model": model_name,
                    "selected_n_features": bm["n_features"],
                    "selected_features": " | ".join(bfeats),
                    "inner_MAE": bm["inner_MAE"],
                    "inner_RMSE": bm["inner_RMSE"],
                    "inner_R2": bm["inner_R2"],
                    "is_overall_winner": int(
                        model_name == best["model"] and tuple(bm["feature_idx"]) == tuple(best["feature_idx"])
                    ),
                })

            print(
                "[%2d/%2d] %-15s %-3s %2dF  inner MAE=%.5f RMSE=%.5f  outer pred=%.5f  %.1fs"
                % (outer_fold, n_samples, material_names[ote[0]], best["model"],
                   best["n_features"], best["inner_MAE"], best["inner_RMSE"], pred,
                   time.time() - tfold)
            )
    finally:
        pool.close()
        pool.join()

    outer_df = pd.DataFrame(outer_rows)
    by_model_df = pd.DataFrame(best_by_model_rows)

    yt = outer_df["y_true"].to_numpy(float)
    yp = outer_df["y_pred"].to_numpy(float)
    final_rmse = float(math.sqrt(mean_squared_error(yt, yp)))
    final_mae = float(mean_absolute_error(yt, yp))
    final_r2 = float(r2_score(yt, yp))

    summary_df = pd.DataFrame([{
        "N": n_samples,
        "outer_CV": "LOOCV",
        "inner_CV": "LOOCV" if INNER_CV_MODE.upper() == "LOOCV" else "%d-fold KFold" % INNER_N_SPLITS,
        "inner_selection_metric": INNER_SELECTION_METRIC.upper(),
        "models_searched": "RF | GBR | XGB",
        "feature_subset_sizes_searched": "%d-%d" % (MIN_FEATURES, min(MAX_FEATURES, n_total_features)),
        "total_feature_subsets_per_model": len(subsets),
        "total_candidates_per_outer_fold": len(candidates),
        "nested_outer_RMSE": final_rmse,
        "nested_outer_MAE": final_mae,
        "nested_outer_R2": final_r2,
    }])

    model_freq = outer_df["selected_model"].value_counts().rename_axis("model").reset_index(name="selected_count")
    model_freq["fraction"] = model_freq["selected_count"] / n_samples

    nfeat_freq = outer_df["selected_n_features"].value_counts().sort_index().rename_axis("n_features").reset_index(name="selected_count")
    nfeat_freq["fraction"] = nfeat_freq["selected_count"] / n_samples

    feature_freq_rows = []
    for feat in feature_names:
        count = int(outer_df["selected__" + feat].sum())
        feature_freq_rows.append({"feature": feat, "selected_count": count,
                                  "fraction_of_outer_folds": count / n_samples})
    feature_freq = pd.DataFrame(feature_freq_rows).sort_values(["selected_count", "feature"], ascending=[False, True])

    os.makedirs(RESULT_DIR, exist_ok=True)
    prefix = os.path.join(RESULT_DIR, RESULT_PREFIX)
    outer_df.to_csv(prefix + "_outer_predictions.csv", index=False)
    summary_df.to_csv(prefix + "_summary.csv", index=False)
    model_freq.to_csv(prefix + "_model_frequency.csv", index=False)
    nfeat_freq.to_csv(prefix + "_nfeatures_frequency.csv", index=False)
    feature_freq.to_csv(prefix + "_feature_frequency.csv", index=False)
    by_model_df.to_csv(prefix + "_best_by_model_per_outer_fold.csv", index=False)

    try:
        with pd.ExcelWriter(prefix + ".xlsx", engine="openpyxl") as writer:
            outer_df.to_excel(writer, sheet_name="outer_predictions", index=False)
            summary_df.to_excel(writer, sheet_name="summary", index=False)
            model_freq.to_excel(writer, sheet_name="model_frequency", index=False)
            nfeat_freq.to_excel(writer, sheet_name="nfeatures_frequency", index=False)
            feature_freq.to_excel(writer, sheet_name="feature_frequency", index=False)
            by_model_df.to_excel(writer, sheet_name="best_by_model", index=False)
    except Exception as exc:
        print("Excel save skipped:", exc)

    print("\n" + "=" * 80)
    print("FINAL NESTED OUTER PERFORMANCE")
    print("RMSE = %.6f" % final_rmse)
    print("MAE  = %.6f" % final_mae)
    print("R2   = %.6f" % final_r2)
    print("\nModel selection frequency:")
    print(model_freq.to_string(index=False))
    print("\nSaved prefix:", prefix)
    print("Elapsed: %.1f s" % (time.time() - t0))
    print("=" * 80)


if __name__ == "__main__":
    mp.freeze_support()
    main()
