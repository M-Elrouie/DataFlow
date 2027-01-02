from sklearn.preprocessing import MinMaxScaler
import pandas as pd
def minmax_scaling(df,cols,feature_range=(0, 1)):

    if not cols :
        raise ValueError()
    if not isinstance(feature_range, tuple):
        raise TypeError()
    if any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in feature_range):
        raise TypeError()
    if len(feature_range) != 2 or not feature_range[0] < feature_range[1]:
        raise ValueError()
    
    
    df_copy = df.copy()

    scaler = MinMaxScaler(feature_range=feature_range)

    for col in cols:
        if col not in df_copy.columns:
            raise ValueError()
        elif not pd.api.types.is_numeric_dtype(df_copy[col]):
            raise TypeError()
        

    df_copy[cols] = scaler.fit_transform(df_copy[cols])
    return df_copy