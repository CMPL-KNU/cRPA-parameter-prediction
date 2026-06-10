#!/usr/bin/env python

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
import time, datetime
from itertools import combinations
import multiprocessing as mp
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings("ignore")


##################################### CONFIG ###############################################
############################################################################################
###### Load Data File
chart = pd.read_csv("~/Desktop/cRPA_DATA.csv")

###### Set X, y
X_train = chart.iloc[:, 6:]  # 7번째 열부터
y_train = chart.iloc[:, 3]   # 4번째 열

###### XGBoost Regressor parameters
xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=40,
    n_jobs=1,
    objective='reg:squarederror'
)

### Number of used features
dimension = 4
### Cross Validation Setting
# LeaveOneOut()
# KFold(10)
cross_validation_type = LeaveOneOut()
### Number of parallel processes
n_cpu = 8

###### Result File Setting
### result file : {result_root_folder}/{result_name}_{dimension}F_{cv_info}.csv
result_root_folder = "rf"
result_name = "ML_cRPA_XGB"

############################################################################################


scoring = ['r2', 'neg_root_mean_squared_error']


###### Result directory making
try:
    if not os.path.exists(result_root_folder):
        os.makedirs(result_root_folder)
except OSError:
    print('Error: Failed to create directory : ' + result_root_folder)


global symbol
symbol = X_train.columns

def replacer(pair):
    return ', '.join([symbol[i] for i in pair])

def fit_and_scored(x_train, y_train):
    model = xgb_model
    model.fit(x_train, y_train)

    gini = model.feature_importances_

    pred_train = model.predict(x_train)
    mse_train = mean_squared_error(y_train, pred_train)
    r2_train = r2_score(y_train, pred_train)

    return r2_train, mse_train, gini

def cross_validation_score(X, y, cv, scoring=None):
    model = xgb_model
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=True)

    values = dict()
    for score_metrix in scoring:
        values['test_%s' % score_metrix] = scores["test_%s" % score_metrix].mean()
        values['train_%s' % score_metrix] = scores["train_%s" % score_metrix].mean()

    return values

def cross_validation_predict(X, y, cv):
    model = xgb_model
    predictions = cross_val_predict(model, X, y, cv=cv)
    cv_pred_r2 = r2_score(y, predictions)
    cv_pred_rmse = mean_squared_error(y, predictions)**0.5
    values = {
              "R2_from_prediction": cv_pred_r2,
              "RMSE_from_prediction": cv_pred_rmse,
              "predictions": predictions,
             }
    return values

def parallel_RF(X_train, y_train, comb_set, cv, cpu_name=''):
    amount = len(comb_set)

    pair_name_list = np.empty((1, amount), dtype=np.dtype("U%d" % (28 * dimension)))

    normal_train_r2 = np.empty((amount, 1), dtype=np.float64)
    normal_train_mse = np.empty((amount, 1), dtype=np.float64)
    normal_gini = np.empty((amount, dimension), dtype=np.float64)

    cv_train_r2 = np.empty((amount, 1), dtype=np.float64)
    cv_train_rmse = np.empty((amount, 1), dtype=np.float64)
    cv_test_r2 = np.empty((amount, 1), dtype=np.float64)
    cv_test_rmse = np.empty((amount, 1), dtype=np.float64)

    cv_r2_from_prediction = np.empty((amount, 1), dtype=np.float64)
    cv_rmse_from_prediction = np.empty((amount, 1), dtype=np.float64)
    cv_predictions = np.empty((amount, len(y_train)))

    progress_text = "Process #%s" % cpu_name
    for i in tqdm(range(amount), desc=progress_text, position=int(cpu_name)+1, leave=False):
        pair = comb_set[i]
        X_use = X_train.iloc[:, pair]
        y_use = y_train

        normal_train_r2[i], normal_train_mse[i], normal_gini[i] = fit_and_scored(X_use, y_use)
        cv_results = cross_validation_score(X_use, y_use, cv=cv, scoring=scoring)

        cv_train_r2[i] = cv_results['train_r2']
        cv_train_rmse[i] = cv_results['train_neg_root_mean_squared_error'] * (-1)
        cv_test_r2[i] = cv_results['test_r2']
        cv_test_rmse[i] = cv_results['test_neg_root_mean_squared_error'] * (-1)

        cv_predict = cross_validation_predict(X_use, y_use, cv=cv)

        cv_r2_from_prediction[i] = cv_predict["R2_from_prediction"]
        cv_rmse_from_prediction[i] = cv_predict["RMSE_from_prediction"]
        cv_predictions[i] = cv_predict["predictions"]

        del cv_results, cv_predict

        pair_name_list[0][i] = "%s" % replacer(pair)

    cv_table = pd.DataFrame()
    cv_table["PAIR"] = pair_name_list[0]
    cv_table['rmse_of_cv_predcition'] = cv_rmse_from_prediction
    cv_table['r2_of_cv_predcition'] = cv_r2_from_prediction
    cv_table['cv_test_rmse_mean'] = cv_test_rmse
    cv_table['cv_test_r2_mean'] = cv_test_r2
    cv_table['cv_train_rmse_mean'] = cv_train_rmse
    cv_table['cv_train_r2_mean'] = cv_train_r2

    normal_table = pd.DataFrame()
    normal_table['R2(normal)'] = normal_train_r2.reshape((-1))
    normal_table['MSE(normal)'] = normal_train_mse

    gini_table_ = pd.DataFrame(columns=list(X_train.columns))
    for i in range(amount):
        form = [np.nan] * len(symbol)
        for j in range(dimension):
            form[comb_set[i][j]] = normal_gini[i][j]
        gini_table_.loc[i] = form

    total_table = pd.concat([cv_table, gini_table_, normal_table], axis=1)

    prediction_table = pd.DataFrame(cv_predictions, columns=chart.iloc[:, 0].values)
    prediction_table["PAIR"] = pair_name_list[0]

    reorder1 = prediction_table.columns[-1:].to_list()
    reorder2 = prediction_table.columns[:-1].to_list()
    prediction_table = prediction_table[reorder1 + reorder2]

    return [total_table, prediction_table]

def tuple_to_list(cbs):
    for i in range(len(cbs)):
        cbs[i] = list(cbs[i])
    return cbs

def arg_maker(X_train, y_train, comb_set, cv, n_cpu, start_time):
    args = []
    amount = len(comb_set)
    for i in range(n_cpu):
        args.append((X_train, y_train, comb_set[amount*i//n_cpu:amount*(i+1)//n_cpu], cv, i+1))
        print("arg for P-%d" % i, end="\r")
    print("arg finished")
    end_time = time.time()
    print("\nStart Delay : %.4fs\n" % (end_time - start_time))
    return args


if __name__ == "__main__":

    start_time = time.time()

    symbol = X_train.columns
    cv = cross_validation_type
    cv_info = "LOOCV" if str(cv) == "LeaveOneOut()" else "%dfold" % cv.n_splits

    cbs = tuple_to_list(list(combinations(list(range(0, len(X_train.columns))), dimension)))
    total_count = len(cbs)

    print("Total : %10d" % total_count)

    mp.freeze_support()
    tqdm.set_lock(mp.RLock())
    pool = mp.Pool(n_cpu, initargs=(tqdm.get_lock(),), initializer=tqdm.set_lock)

    RF_start = time.time()
    print("\nStart RF with %d process\n" % n_cpu)
    results_ = pool.starmap_async(parallel_RF, arg_maker(X_train, y_train, cbs, cv, n_cpu, start_time))
    pool.close()
    pool.join()
    results = results_.get()

    result_tables = []
    prediction_tables = []
    for i in range(len(results)):
        result_tables.append(results[i][0])
        prediction_tables.append(results[i][1])

    final_result_df = pd.concat(result_tables)
    final_result_df.to_csv(f'{result_root_folder}/{result_name}_{dimension}F_{cv_info}.csv', index=False, encoding="utf-8-sig")

    final_prediction_df = pd.concat(prediction_tables).set_index("PAIR")
    final_prediction_df.T.to_csv(f'{result_root_folder}/Prediction-{result_name}_{dimension}F_{cv_info}.csv', encoding="utf-8-sig")

    RF_end = time.time()
    elapsed_time = datetime.timedelta(seconds=RF_end - RF_start)
    print("\nElapsed Time - %s\n" % elapsed_time)

    print(f'Result File: {result_root_folder}/{result_name}_{dimension}F_{cv_info}.csv')
    print(f'Prediction File: {result_root_folder}/Prediction-{result_name}_{dimension}F_{cv_info}.csv\n')
