from configs import config_is_exist
from regressor_LOOCV import regressor_main
from utils import data_set_loader, result_dir_make
from FeatureGenerator import basic_feature_generate
from math import comb as math_comb
from taskManager import spliter, arg_maker
from itertools import product, combinations
import multiprocessing as mp
from tqdm import tqdm
import pandas as pd
import time, datetime
import warnings
warnings.filterwarnings("ignore")


if __name__ == "__main__":
    options = config_is_exist()
    if options == 0:
        print("\nClose")
        raise SystemExit

    origin = data_set_loader(options['data file'])

    if options['index column'] != '':
        idx = origin.pop(options['index column'])

    data_y = origin.pop(options['y column'])
    data_X = origin

    # Kept only for compatibility with the original taskManager interface.
    # This LOOCV version does not use a random train/test split.
    do_test = False
    test_size = 0.0
    random_seed = None

    given_f_N = len(data_X.columns)
    dimension = int(options['dimension'])
    combine_N = int(options['number of combined features'])
    try:
        n_cpu = int(options['how many cpu'])
    except Exception:
        n_cpu = 1

    result_root_folder = options['result root folder']
    result_sub_folder = options['result sub folder']
    result_name = options['result name'] + "_allcandidate_LOOCV"
    result_format = options['result file format'] if options['result file format'] else "csv"

    if result_sub_folder == '':
        result_dir_make(result_root_folder)
        result_file_path = f"{result_root_folder}/{result_name}.{result_format}"
    else:
        result_dir_make(f"{result_root_folder}/{result_sub_folder}")
        result_file_path = f"{result_root_folder}/{result_sub_folder}/{result_name}.{result_format}"

    print(f"Result will be saved to {result_file_path}")

    data_list = []
    for col in data_X.columns:
        data_list.append(basic_feature_generate(data_X[col].values, col))
    data_key_list = [list(data.keys()) for data in data_list]
    base_f_N = len(data_key_list[0])

    one_D_n_F_N = (base_f_N ** combine_N) * math_comb(given_f_N, combine_N)
    total_cases_N = math_comb(one_D_n_F_N, dimension)

    print("Number of given features : {:}".format(given_f_N))
    print("Number of base features  : {:}".format(base_f_N))
    print("Number of Combine        : {:}".format(combine_N))
    print("Dimension (terms)        : {:}".format(dimension))
    print("Possible single-term cases: {:,}".format(one_D_n_F_N))
    print("Total candidate equations : {:,}".format(total_cases_N))
    print("Every candidate will be evaluated by exact OLS LOOCV (PRESS).")
    print("Only the best 5,000 are written to the final result file to limit output size.\n")

    feature_comb_cases = list(combinations(range(given_f_N), combine_N))
    detailed_comb_cases = list(product(*[range(base_f_N)] * combine_N))
    cases_ = list(product(feature_comb_cases, detailed_comb_cases))
    total_cases_ = combinations(cases_, dimension)

    parts = spliter(total_cases_N, n_cpu)
    args = arg_maker(data_list, data_y, total_cases_, parts,
                     dimension, n_cpu, do_test, test_size, random_seed)

    mp.freeze_support()
    tqdm.set_lock(mp.RLock())
    pool = mp.Pool(n_cpu, initargs=(tqdm.get_lock(),), initializer=tqdm.set_lock)

    start = time.time()
    results_async = pool.starmap_async(regressor_main, args)
    pool.close()
    pool.join()
    elapsed = datetime.timedelta(seconds=time.time() - start)
    print("\nElapsed Time - %s" % elapsed)

    final_df = pd.concat(results_async.get(), ignore_index=True)
    final_df = final_df[final_df["coef_0"] != "error"]
    final_df['LOOCV MAE'] = pd.to_numeric(final_df['LOOCV MAE'], errors='coerce')
    final_df = final_df.dropna(subset=['LOOCV MAE'])
    final_df = final_df.sort_values(by='LOOCV MAE', ascending=True)
    final_df = final_df.iloc[:min(5000, len(final_df))]

    if result_format == "csv":
        final_df.to_csv(result_file_path, index=False)
    elif result_format == "xlsx":
        final_df.to_excel(result_file_path, index=False)
    else:
        raise ValueError("result file format must be csv or xlsx")

    print(f"Result File : {result_file_path}")
    if len(final_df):
        best = final_df.iloc[0]
        print("\nBest candidate by LOOCV MAE")
        print("LOOCV MAE =", best['LOOCV MAE'])
        print("LOOCV RMSE  =", best['LOOCV RMSE'])
        print("LOOCV R2   =", best['LOOCV R2'])
