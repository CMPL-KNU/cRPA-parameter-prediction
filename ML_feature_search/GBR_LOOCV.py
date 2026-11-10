#!/usr/bin/env python3.7
"""Exhaustive Gradient Boosting feature selection, sorted by out-of-fold test MAE.

Outputs TWO Excel workbooks: (1) summary with All_results and one sheet per
feature count, and (2) out-of-fold predictions with Actual_values and one
sheet per feature count. Both update after every completed feature count.
Requires pandas, numpy, scikit-learn, tqdm and openpyxl.
"""
import os
import time
import datetime
import warnings
import multiprocessing as mp
from itertools import combinations

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import GradientBoostingRegressor
import sklearn
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# ----------------------------- CONFIG ------------------------------------
chart = pd.read_csv('Dataset/cRPA_DATASET.csv')
X_train = chart.iloc[:, 6:]
y_train = chart.iloc[:, 3]

# sklearn < 1.0 uses 'ls'; newer versions use 'squared_error'.
# These names represent the same least-squares loss.
sklearn_version = tuple(int(part) for part in sklearn.__version__.split('.')[:2])
gbr_loss = 'ls' if sklearn_version < (1, 0) else 'squared_error'
gbr_model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.1,
    random_state=40,
    loss=gbr_loss,
    max_features='sqrt',
)

min_dimension = 1
max_dimension = 12                     # Capped at actual number of features
cross_validation_type = LeaveOneOut()  # Or KFold(10, shuffle=True, random_state=40)
n_cpu = 96
result_root_folder = 'result'
result_name = 'cRPA_Ueff_GBR'
# -------------------------------------------------------------------------

# Worker globals are inherited when using fork; initializer also supports spawn.
_WORKER_X = None
_WORKER_Y = None
_WORKER_CV = None
_WORKER_MODEL = None


def init_worker(x, y, cv, model):
    global _WORKER_X, _WORKER_Y, _WORKER_CV, _WORKER_MODEL
    _WORKER_X = x
    _WORKER_Y = y
    _WORKER_CV = cv
    _WORKER_MODEL = model


def evaluate_combination(pair):
    """One row per subset; all 'test' metrics use out-of-fold predictions."""
    x = _WORKER_X.iloc[:, list(pair)]
    y = _WORKER_Y
    y_values = np.asarray(y, dtype=float)
    oof = np.empty(len(y_values), dtype=float)
    train_r2, train_rmse, train_mae = [], [], []
    fold_test_rmse, fold_test_mae = [], []

    for train_idx, test_idx in _WORKER_CV.split(x, y):
        model = clone(_WORKER_MODEL)
        x_tr, x_te = x.iloc[train_idx], x.iloc[test_idx]
        y_tr, y_te = y_values[train_idx], y_values[test_idx]
        model.fit(x_tr, y_tr)
        pred_tr = model.predict(x_tr)
        pred_te = model.predict(x_te)
        oof[test_idx] = pred_te
        train_r2.append(r2_score(y_tr, pred_tr))
        train_rmse.append(mean_squared_error(y_tr, pred_tr) ** 0.5)
        train_mae.append(mean_absolute_error(y_tr, pred_tr))
        fold_test_rmse.append(mean_squared_error(y_te, pred_te) ** 0.5)
        fold_test_mae.append(mean_absolute_error(y_te, pred_te))

    # Fit on all observations only for in-sample scores and feature importance.
    full_model = clone(_WORKER_MODEL)
    full_model.fit(x, y_values)
    full_pred = full_model.predict(x)

    row = {
        'dimension': len(pair),
        'PAIR': ', '.join(str(_WORKER_X.columns[i]) for i in pair),
        'test_MAE': mean_absolute_error(y_values, oof),
        'test_RMSE': mean_squared_error(y_values, oof) ** 0.5,
        'test_R2': r2_score(y_values, oof),
        'cv_test_mae_mean': float(np.mean(fold_test_mae)),
        'cv_test_rmse_mean': float(np.mean(fold_test_rmse)),
        'cv_train_mae_mean': float(np.mean(train_mae)),
        'cv_train_rmse_mean': float(np.mean(train_rmse)),
        'cv_train_r2_mean': float(np.mean(train_r2)),
        'R2(normal)': r2_score(y_values, full_pred),
        'MSE(normal)': mean_squared_error(y_values, full_pred),
    }
    # Retain the existing per-descriptor feature-importance output.
    importance = full_model.feature_importances_
    for idx, value in zip(pair, importance):
        row['importance_' + str(_WORKER_X.columns[idx])] = float(value)
    return row, oof.copy()


def sorted_results(frame):
    return frame.sort_values(['test_MAE', 'test_RMSE', 'dimension', 'PAIR'],
                             ascending=[True, True, True, True],
                             kind='mergesort').reset_index(drop=True)


def write_workbook(path, results_by_dimension, feature_names):
    # A temporary file prevents leaving a partially written workbook on failure.
    temp_path = path.replace('.xlsx', '.tmp.xlsx')
    combined = pd.concat([results_by_dimension[k]
                          for k in sorted(results_by_dimension)], ignore_index=True)
    combined = sorted_results(combined)
    importance_cols = ['importance_' + str(name) for name in feature_names]
    main_cols = ['dimension', 'PAIR', 'test_MAE', 'test_RMSE', 'test_R2',
                 'cv_test_mae_mean', 'cv_test_rmse_mean',
                 'cv_train_mae_mean', 'cv_train_rmse_mean', 'cv_train_r2_mean',
                 'R2(normal)', 'MSE(normal)']
    combined = combined.reindex(columns=main_cols + importance_cols)

    with pd.ExcelWriter(temp_path, engine='openpyxl') as writer:
        combined.to_excel(writer, sheet_name='All_results', index=False)
        for dimension in sorted(results_by_dimension):
            sheet = sorted_results(results_by_dimension[dimension])
            sheet.reindex(columns=main_cols + importance_cols).to_excel(
                writer, sheet_name='%dF' % dimension, index=False)
        # Basic worksheet readability: frozen headers, filters, column widths.
        for sheet in writer.sheets.values():
            sheet.freeze_panes = 'C2'
            sheet.auto_filter.ref = sheet.dimensions
            sheet.column_dimensions['A'].width = 13
            sheet.column_dimensions['B'].width = 58
            for col_idx in range(3, sheet.max_column + 1):
                sheet.column_dimensions[__import__('openpyxl').utils.get_column_letter(col_idx)].width = 21
            for cell in sheet[1]:
                cell.font = __import__('openpyxl').styles.Font(bold=True, color='FFFFFF')
                cell.fill = __import__('openpyxl').styles.PatternFill('solid', fgColor='24476B')
            for row in sheet.iter_rows(min_row=2, min_col=3):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = '0.000000'
    os.replace(temp_path, path)


def write_prediction_workbook(path, predictions_by_dimension, sample_ids, y_values):
    """Keep OOF predictions separate from the MAE-sorted summary workbook."""
    temp_path = path.replace('.xlsx', '.tmp.xlsx')
    sample_cols = ['pred_%03d' % (i + 1) for i in range(len(y_values))]
    actual_table = pd.DataFrame({
        'prediction_column': sample_cols,
        'sample_id': list(sample_ids),
        'actual_value': np.asarray(y_values, dtype=float),
    })
    with pd.ExcelWriter(temp_path, engine='openpyxl') as writer:
        actual_table.to_excel(writer, sheet_name='Actual_values', index=False)
        for dimension in sorted(predictions_by_dimension):
            frame = sorted_results(predictions_by_dimension[dimension])
            frame.to_excel(writer, sheet_name='%dF' % dimension, index=False)
        for sheet in writer.sheets.values():
            sheet.freeze_panes = 'C2' if sheet.title != 'Actual_values' else 'A2'
            sheet.auto_filter.ref = sheet.dimensions
            sheet.column_dimensions['A'].width = 17
            sheet.column_dimensions['B'].width = 58 if sheet.title != 'Actual_values' else 30
            for col_idx in range(3, sheet.max_column + 1):
                sheet.column_dimensions[__import__('openpyxl').utils.get_column_letter(col_idx)].width = 17
            for cell in sheet[1]:
                cell.font = __import__('openpyxl').styles.Font(bold=True, color='FFFFFF')
                cell.fill = __import__('openpyxl').styles.PatternFill('solid', fgColor='24476B')
            for row in sheet.iter_rows(min_row=2, min_col=3):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = '0.000000'
    os.replace(temp_path, path)


if __name__ == '__main__':
    mp.freeze_support()
    os.makedirs(result_root_folder, exist_ok=True)
    n_features = X_train.shape[1]
    last_dimension = min(max_dimension, n_features)
    if not 1 <= min_dimension <= last_dimension:
        raise ValueError('Invalid dimension range for the available features.')
    if not 1 <= n_cpu:
        raise ValueError('n_cpu must be >= 1.')

    cv_info = 'LOOCV' if isinstance(cross_validation_type, LeaveOneOut) else '%dfold' % cross_validation_type.get_n_splits()
    workbook_path = os.path.join(result_root_folder,
                                 '%s_1to%dF_%s_MAE_sorted.xlsx' %
                                 (result_name, last_dimension, cv_info))
    prediction_path = os.path.join(result_root_folder,
                                   'Prediction-%s_1to%dF_%s_MAE_sorted.xlsx' %
                                   (result_name, last_dimension, cv_info))
    results_by_dimension = {}
    predictions_by_dimension = {}
    sample_cols = ['pred_%03d' % (i + 1) for i in range(len(y_train))]
    start = time.time()
    for dimension in range(min_dimension, last_dimension + 1):
        subsets = list(combinations(range(n_features), dimension))
        print('\nDimension %d: %d combinations' % (dimension, len(subsets)))
        rows = []
        prediction_rows = []
        if n_cpu == 1:
            init_worker(X_train, y_train, cross_validation_type, gbr_model)
            for pair in tqdm(subsets, desc='%dF' % dimension):
                result_row, oof = evaluate_combination(pair)
                rows.append(result_row)
                prediction_rows.append(dict(dimension=result_row['dimension'],
                                            PAIR=result_row['PAIR'],
                                            test_MAE=result_row['test_MAE'],
                                            test_RMSE=result_row['test_RMSE'],
                                            **dict(zip(sample_cols, map(float, oof)))))
        else:
            with mp.Pool(processes=min(n_cpu, len(subsets)), initializer=init_worker,
                         initargs=(X_train, y_train, cross_validation_type, gbr_model)) as pool:
                for result_row, oof in tqdm(pool.imap(evaluate_combination, subsets, chunksize=1),
                                            total=len(subsets), desc='%dF' % dimension):
                    rows.append(result_row)
                    prediction_rows.append(dict(dimension=result_row['dimension'],
                                                PAIR=result_row['PAIR'],
                                                test_MAE=result_row['test_MAE'],
                                                test_RMSE=result_row['test_RMSE'],
                                                **dict(zip(sample_cols, map(float, oof)))))
        results_by_dimension[dimension] = pd.DataFrame(rows)
        predictions_by_dimension[dimension] = pd.DataFrame(prediction_rows)
        write_workbook(workbook_path, results_by_dimension, X_train.columns)
        write_prediction_workbook(prediction_path, predictions_by_dimension,
                                  chart.iloc[:, 0].values, y_train)
        print('Saved %dF results (sorted by test_MAE): %s' %
              (dimension, workbook_path))

    print('\nFinished in %s' % datetime.timedelta(seconds=time.time() - start))
    print('Excel results: %s' % workbook_path)
    print('Excel predictions: %s' % prediction_path)
