from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd
from tqdm import tqdm
import copy
from FeatureGenerator import term_maker, input_table_maker
from itertools import islice
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os


# none : term position : (feature combination info, basic feature combination info)

def regressor_worker(X, y, fit_intercept=True, do_test=False, test_size=0.2, random_seed=None):
    LR = LinearRegression(fit_intercept=fit_intercept)
    if do_test==False:
        try:
            LR.fit(X.values, y)
        except:
            pair = []
            for term in X.columns:
                pair.append(term)
                pair.append("error")

            return pair + [np.nan, np.nan, np.nan]

        pair = []
        for i in range(len(X.columns)):
            pair.append(X.columns[i])
            pair.append(LR.coef_[i])

        y_pred  = LR.predict(X.values)

        return pair + [LR.intercept_, r2_score(y, y_pred), mean_squared_error(y, y_pred)**0.5]

    if do_test==True:

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_seed)
        try:
            LR.fit(X_train.values, y_train)
        except:
            pair = []
            for term in X_train.columns:
                pair.append(term)
                pair.append("error")
            return pair + [np.nan, np.nan, np.nan, np.nan, np.nan]

        pair = []
        for i in range(len(X.columns)):
            pair.append(X.columns[i])
            pair.append(LR.coef_[i])

        y_pred_train = LR.predict(X_train)
        y_pred_test = LR.predict(X_test)

        return pair + [LR.intercept_, r2_score(y_train, y_pred_train), mean_squared_error(y_train, y_pred_train)**0.5, r2_score(y_test, y_pred_test), mean_squared_error(y_test, y_pred_test)**0.5]



## oprimized version
def regressor_main(data_list, data_key_list, y, part_info, total_case_iteration, dimension, cpu_name, do_test, test_size, random_seed=None):
    pair = []
    for i in range(dimension):
        pair.append("f%d"%(i))
        pair.append("coef_%d"%(i))

    if do_test == False:
        result_column = ['intercept_', 'train R2', "train RMSE"]
    else:
        result_column = ['intercept_', 'train R2', "train RMSE", 'test R2', "test RMSE"]

    progress_text = "Process #%s"%cpu_name

    start_num = part_info[0]
    end_num = part_info[1]

    temp_memory = []
    temp_form_list = []

    buffer_size = min(10000, end_num-start_num)
    for i in tqdm(range(end_num-start_num), desc=progress_text, position=int(cpu_name)+1, leave=False):
        # 메모리 공간 미리 확보
        if i%buffer_size == 0:
            storage_of_result = np.empty((min(buffer_size, end_num-(start_num+i)), (dimension*2)+len(result_column)), dtype=np.object_)
            copyed_total_cases_ = copy.copy(total_case_iteration)
            temp_form_list = list(islice(copyed_total_cases_, start_num+i, min(end_num, start_num+i+buffer_size)))

        target_form_info = temp_form_list[i%buffer_size]
        terms = []
        for term_info in target_form_info:
            terms.append(term_maker(term_info, data_list, data_key_list))
        input_table = input_table_maker(terms)

        storage_of_result[i%buffer_size] = regressor_worker(input_table, y, fit_intercept=True, do_test=do_test, test_size=test_size, random_seed=random_seed)

        if i%buffer_size == buffer_size-1:
            temp_memory.append(pd.DataFrame(storage_of_result, columns=pair+result_column))
            if len(temp_memory) == 2:
                temp_table = pd.concat([temp_memory[0],temp_memory[1]], axis=0)
                temp_table = temp_table[temp_table["coef_0"] != "error"].sort_values(by='train R2' ,ascending=False)
                temp_table = temp_table.iloc[:min(len(temp_table), buffer_size), :]
                temp_memory = [temp_table]

        elif i == (end_num-start_num-1):
            temp_memory.append(pd.DataFrame(storage_of_result, columns=pair+result_column))
            temp_table = pd.concat([temp_memory[0],temp_memory[1]], axis=0)
            temp_table = temp_table[temp_table["coef_0"] != "error"].sort_values(by='train R2' ,ascending=False)
            temp_table = temp_table.iloc[:min(len(temp_table), buffer_size), :]

            temp_memory = [temp_table]

    return temp_memory[0]
