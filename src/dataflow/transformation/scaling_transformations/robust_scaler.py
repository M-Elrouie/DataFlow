from sklearn.preprocessing import RobustScaler
import pandas as pd
def robust_scaling(df,cols,quantile_range=(25.0, 75.0),with_centering=True,with_scaling=True,unit_variance=False):
    if not cols :
        raise ValueError()
    if not isinstance(quantile_range, tuple):
        raise TypeError()
    if not isinstance(with_scaling, bool) or not isinstance(with_centering, bool) or not isinstance(unit_variance, bool):
        raise TypeError()
    if any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in quantile_range):
        raise TypeError()
    if len(quantile_range) != 2:
        raise ValueError()
    if not (0 < quantile_range[0] < quantile_range[1] <= 100):
        raise ValueError()
    
    df_copy = df.copy()
    
    scaler = RobustScaler(quantile_range=quantile_range,with_centering=with_centering,with_scaling=with_scaling,unit_variance=unit_variance)

    for col in cols:
        if col not in df_copy.columns:
            raise ValueError()
        elif not pd.api.types.is_numeric_dtype(df_copy[col]):
            raise TypeError()
        

    df_copy[cols] = scaler.fit_transform(df_copy[cols])
    return df_copy