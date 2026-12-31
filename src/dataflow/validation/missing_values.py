
def missing_values(df):
    df_col_info = {}
    for col_name, col_data in df.items():
        missing_count = col_data.isna().sum()
        if missing_count != 0:
            df_col_info[col_name] = missing_count
    return df_col_info