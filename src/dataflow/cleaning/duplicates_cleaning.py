def clean_duplicates(df,keep="first"):
    df_copy = df.copy()
    if keep == "first":
        df_copy = df_copy.drop_duplicates(keep="first")
    elif keep =="last":
        df_copy = df_copy.drop_duplicates(keep="last")
    elif keep is False:
        df_copy = df_copy.drop_duplicates(keep=False)
    else:
        raise ValueError(f"keep style {keep} not valid")
    return df_copy