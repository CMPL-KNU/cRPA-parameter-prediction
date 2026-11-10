from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd
from tqdm import tqdm
import copy
from FeatureGenerator import term_maker, input_table_maker
from itertools import islice
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def regressor_worker_loocv(X, y, fit_intercept=True):
    """Fit one candidate expression and compute exact OLS LOOCV metrics via PRESS.

    The model is fit once on the full dataset to obtain the final coefficients.
    LOOCV predictions are then computed analytically from the OLS hat matrix:
        e_i^(LOO) = e_i / (1 - h_ii)
        yhat_i^(LOO) = y_i - e_i^(LOO)
    This is exactly equivalent to refitting ordinary least squares N times,
    apart from floating-point roundoff.
    """
    Xv = np.asarray(X.values, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)

    LR = LinearRegression(fit_intercept=fit_intercept)
    try:
        LR.fit(Xv, yv)
    except Exception:
        pair = []
        for term in X.columns:
            pair.extend([term, "error"])
        return pair + [np.nan] * 6

    pair = []
    for i in range(len(X.columns)):
        pair.extend([X.columns[i], LR.coef_[i]])

    # Full-data fit metrics (kept for comparison with the original code)
    y_pred_full = LR.predict(Xv)
    train_r2 = r2_score(yv, y_pred_full)
    train_rmse = np.sqrt(mean_squared_error(yv, y_pred_full))

    # Exact LOOCV/PRESS calculation for ordinary least squares
    if fit_intercept:
        A = np.column_stack([np.ones(len(Xv)), Xv])
    else:
        A = Xv

    try:
        # diag(H) where H = A @ pinv(A); einsum avoids building the full H matrix
        A_pinv = np.linalg.pinv(A)
        h = np.einsum('ij,ji->i', A, A_pinv)
        denom = 1.0 - h

        # Degenerate/high-leverage candidates cannot yield stable LOO predictions
        if np.any(np.abs(denom) < 1e-12):
            raise FloatingPointError("1 - h_ii is too small")

        residual = yv - y_pred_full
        loo_residual = residual / denom
        loo_pred = yv - loo_residual

        loo_r2 = r2_score(yv, loo_pred)
        loo_rmse = np.sqrt(mean_squared_error(yv, loo_pred))
        loo_mae = mean_absolute_error(yv, loo_pred)
    except Exception:
        loo_r2 = np.nan
        loo_rmse = np.nan
        loo_mae = np.nan

    return pair + [LR.intercept_, train_r2, train_rmse, loo_r2, loo_rmse, loo_mae]


def regressor_main(data_list, data_key_list, y, part_info, total_case_iteration,
                   dimension, cpu_name, do_test=False, test_size=0.2, random_seed=None):
    """Evaluate every candidate assigned to this process with LOOCV.

    All candidates are evaluated. To keep RAM bounded, only the best 10,000
    candidates per process are retained in memory, ranked by LOOCV MAE.
    The final main program then merges these and keeps the global best 5,000.
    This does NOT screen candidates before LOOCV; it only limits saved output.
    """
    pair_cols = []
    for i in range(dimension):
        pair_cols.extend(["f%d" % i, "coef_%d" % i])

    result_cols = [
        'intercept_', 'train R2', 'train RMSE',
        'LOOCV R2', 'LOOCV RMSE', 'LOOCV MAE'
    ]

    progress_text = "Process #%s" % cpu_name
    start_num, end_num = part_info

    temp_memory = []
    temp_form_list = []
    buffer_size = min(10000, end_num - start_num)

    if buffer_size <= 0:
        return pd.DataFrame(columns=pair_cols + result_cols)

    for i in tqdm(range(end_num - start_num), desc=progress_text,
                  position=int(cpu_name) + 1, leave=False):
        if i % buffer_size == 0:
            current_size = min(buffer_size, end_num - (start_num + i))
            storage = np.empty(
                (current_size, (dimension * 2) + len(result_cols)),
                dtype=np.object_
            )
            copied_iter = copy.copy(total_case_iteration)
            temp_form_list = list(islice(
                copied_iter,
                start_num + i,
                min(end_num, start_num + i + buffer_size)
            ))

        target_form_info = temp_form_list[i % buffer_size]
        terms = [term_maker(term_info, data_list, data_key_list)
                 for term_info in target_form_info]
        input_table = input_table_maker(terms)

        storage[i % buffer_size] = regressor_worker_loocv(
            input_table, y, fit_intercept=True
        )

        flush = (i % buffer_size == buffer_size - 1) or (i == end_num - start_num - 1)
        if flush:
            temp_memory.append(pd.DataFrame(storage, columns=pair_cols + result_cols))
            merged = pd.concat(temp_memory, axis=0, ignore_index=True)
            merged = merged[merged["coef_0"] != "error"]
            merged = merged[np.isfinite(pd.to_numeric(merged['LOOCV MAE'], errors='coerce'))]
            merged = merged.sort_values(by='LOOCV MAE', ascending=True)
            merged = merged.iloc[:min(len(merged), buffer_size), :]
            temp_memory = [merged]

    return temp_memory[0]
