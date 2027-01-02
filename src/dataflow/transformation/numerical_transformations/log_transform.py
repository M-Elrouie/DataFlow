import numpy as np
import pandas as pd

def log_transform(df,cols,coerce = False):
    df_copy = df.copy()
    
    for col in cols:
        if col not in df_copy:
            raise ValueError()
        elif not pd.api.types.is_numeric_dtype(df_copy[col]):
            raise TypeError()
        elif (df_copy[col] <= 0).any() and not coerce:
            raise ValueError()
        else:
            df_copy[col] = df_copy[col].mask(df_copy[col] <= 0)
            df_copy[col] = np.log(df_copy[col])
    
    return df_copy