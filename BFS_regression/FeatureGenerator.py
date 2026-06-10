import numpy as np
import pandas as pd

def basic_feature_generate(feature_data, feature_symbol, include_unit=False):

    dataset_dict = dict()
    ## 1
    if include_unit == True:
        dataset_dict['{symbol}'.format(symbol="unit")] = np.array(feature_data)/np.array(feature_data)
    
    dataset_dict['{symbol}'.format(symbol="unit( %s )"%(feature_symbol))] = np.array(feature_data)/np.array(feature_data)
    ## x, 1/x
    dataset_dict['{symbol}'.format(symbol="x( %s )"%(feature_symbol))] = np.array(feature_data)
    dataset_dict['{symbol}'.format(symbol="inv_x( %s )"%(feature_symbol))] = 1/np.array(feature_data)
    ## sqrt(x), 1/sqrt(x)
    dataset_dict['{symbol}'.format(symbol="sqrt( %s )"%(feature_symbol))] = np.sqrt(np.array(feature_data))
    dataset_dict['{symbol}'.format(symbol="inv_sqrt( %s )"%(feature_symbol))] = 1/np.sqrt(np.array(feature_data))
    ## x^2, 1/x^2
    dataset_dict['{symbol}'.format(symbol="square( %s )"%(feature_symbol))] = np.array(feature_data)**2
    dataset_dict['{symbol}'.format(symbol="inv_square( %s )"%(feature_symbol))] = 1/(np.array(feature_data)**2)
    ## x^3, 1/x^3
    dataset_dict['{symbol}'.format(symbol="cubic( %s )"%(feature_symbol))] = np.array(feature_data)**3
    dataset_dict['{symbol}'.format(symbol="inv_cubic( %s )"%(feature_symbol))] = 1/(np.array(feature_data)**3)
    ## ln(x), 1/ln(x)
    dataset_dict['{symbol}'.format(symbol="ln( 1 + %s )"%(feature_symbol))] = np.log(1+np.array(feature_data))
    dataset_dict['{symbol}'.format(symbol="inv_ln( 1 + %s )"%(feature_symbol))] = 1/np.log(1+np.array(feature_data))
    ## exp(x), 1/exp(x)
    dataset_dict['{symbol}'.format(symbol="exp( %s )"%(feature_symbol))] = np.exp(np.array(feature_data))
    dataset_dict['{symbol}'.format(symbol="inv_exp( %s )"%(feature_symbol))] = 1/np.exp(np.array(feature_data))
    # exp(1/x), 1/exp(1/x)
    dataset_dict['{symbol}'.format(symbol="exp_inv_x( %s )"%(feature_symbol))] = np.exp(1/np.array(feature_data))
    dataset_dict['{symbol}'.format(symbol="inv_exp_inv_x( %s )"%(feature_symbol))] = 1/np.exp(1/np.array(feature_data))


    return dataset_dict #, feature_symbol

def term_maker(term_info, data_list, data_key_list):
    values = 1
    feature_output_name = []
    term_info_len = len(term_info[0])
    for i in range(term_info_len):
        target_feature = data_list[term_info[0][i]]
        target_basic_feature = data_key_list[term_info[0][i]][term_info[1][i]]
        values = values * target_feature[target_basic_feature]
        feature_output_name.append(target_basic_feature)

    return (", ".join(feature_output_name), values)
    

def input_table_maker(terms_):
    input_table = pd.DataFrame()
    for term in terms_:
        input_table[term[0]] = term[1] # term[0] : combination info , term[1] : values

    return input_table