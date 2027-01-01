
def clean_missing_values(df,styles):
    df_copy = df.copy()
    for key,val in styles.items():
        
        if key not in df.columns:
            raise KeyError("columns in styles are not all in the dataframe")

        if val == "drop":
            df_copy = df_copy.dropna(subset=[key])
        elif val == "mean":
            df_copy[key] = df_copy[key].fillna(df_copy[key].mean())
        elif val == "median":
            df_copy[key] = df_copy[key].fillna(df_copy[key].median())
        elif val == "mode":
            df_copy[key] = df_copy[key].fillna(df_copy[key].mode().iloc[0])
        else:
            raise ValueError(f"Unknown cleaning strategy: {val}")
    return df_copy