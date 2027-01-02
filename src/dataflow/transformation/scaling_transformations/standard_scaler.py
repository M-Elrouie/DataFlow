from sklearn.preprocessing import StandardScaler
import pandas as pd
def standard_scaling(df,cols):
    if not cols :
        raise ValueError()
    
    df_copy = df.copy()
    scaler = StandardScaler()

    for col in cols:
        if col not in df_copy.columns:
            raise ValueError()
        elif not pd.api.types.is_numeric_dtype(df_copy[col]):
            raise TypeError()
        

    df_copy[cols] = scaler.fit_transform(df_copy[cols])
    return df_copy