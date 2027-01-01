def convert_datatype(df, datatypes):
    df_copy = df.copy()
    for key , val in datatypes.items():
        if key not in df_copy.columns:
            raise KeyError("column to be converted does not exist in the dataframe")

        df_copy[key] = df_copy[key].astype(val)

    return df_copy
        