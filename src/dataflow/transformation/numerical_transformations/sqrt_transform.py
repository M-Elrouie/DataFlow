import numpy as np
import pandas as pd
def sqrt_transform(df,cols,coerce=False):
    df_copy = df.copy()

    for col in cols:
        if col not in df_copy:
            raise ValueError()
        elif not pd.api.types.is_numeric_dtype(df_copy[col]):
            raise TypeError()
        elif not coerce and df_copy[col].min() < 0:
            raise ValueError("negative value in series. use argument 'coerce=True' to convert with nan")
        else:
            df_copy[col] = np.sqrt(df_copy[col])

    return df_copy
    