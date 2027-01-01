import numpy  as np
import pandas as pd

def clean_strings(df,empty = None):
    df_copy = df.copy()
    string_cols = []
    for col_name , col_data in df_copy.items():
        if pd.api.types.is_string_dtype(df_copy[col_name]):
            string_cols.append(col_name)

    for item in string_cols:
        df_copy[item] = df_copy[item].str.strip()

    if empty is not None:
        for item in empty:
            if item not in df_copy.columns:
                raise ValueError()
            elif not pd.api.types.is_string_dtype(df_copy[item]):
                raise TypeError()
            else:
                empty_string = df_copy[item] == ""
                df_copy.loc[empty_string,item] = np.nan
                

    return df_copy
            
