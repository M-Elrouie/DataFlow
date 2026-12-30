
def check_data_types(df):
    column_datatypes={}
    for col_name, col_data in df.items():
        column_datatypes[col_name]=col_data.dtypes
    return column_datatypes