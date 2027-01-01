import pandas as pd
def clean_outliers(df,method= "iqr",columns=None,threshold=1.5):
    
    df_copy = df.copy()
    col_list=[]
    combined_mask = None

    if columns is None:
        for col_name, col_data in df_copy.items():
            if pd.api.types.is_numeric_dtype(df_copy[col_name]):
                col_list.append(col_name)
    else:
        for item in columns:
            if item not in df_copy.columns:
                raise ValueError()
            elif not pd.api.types.is_numeric_dtype(df_copy[item]):
                raise TypeError()
            else:
                col_list.append(item)
    
    if col_list == []:
        raise TypeError("No columns are numerical")

    if threshold < 0:
        raise ValueError()
    if method == "iqr":

        for col in col_list:
            q1 = df_copy[col].quantile(0.25)
            q3 = df_copy[col].quantile(0.75)
            iqr = q3 - q1

            lower_bound = q1 - (threshold * iqr)
            upper_bound = q3 + (threshold * iqr)

            outliers = (df_copy[col] < lower_bound) | (df_copy[col] > upper_bound)

            if combined_mask is None:
                combined_mask = outliers
            else:
                combined_mask = combined_mask | outliers

    elif method == "z-score":
        for col in col_list:
            z_score = (df_copy[col] - df_copy[col].mean()) / df_copy[col].std()
            outliers = abs(z_score) > threshold

            if combined_mask is None:
                combined_mask = outliers
            else:
                combined_mask = combined_mask | outliers
    else:
        raise ValueError()

    df_copy = df_copy[~combined_mask]
    return df_copy

            
