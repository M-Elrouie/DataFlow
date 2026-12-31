import pandas as pd
def duplicated_records(df):
    duplicate_info = {}
    duplicate_info["count"] = df.duplicated().sum()
    duplicate_info["duplicated_rows"]=pd.DataFrame(df[df.duplicated(keep=False)]) 
    return duplicate_info


