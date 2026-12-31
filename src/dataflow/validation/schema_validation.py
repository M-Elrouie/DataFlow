def validate_schema(df,schema):
    df_cols_info = {}
    for col_name, col_data in df.items():
        df_cols_info[col_name] = col_data.dtypes

    if df_cols_info.keys() != schema.keys():
        raise KeyError("Missing or unexpected columns")
    elif df_cols_info != schema:
        raise ValueError("data types do not match")
    else:
        return True
