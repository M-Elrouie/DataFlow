from dataflow.cleaning.data_type_conversion import convert_datatype
from dataflow.cleaning.duplicates_cleaning import clean_duplicates
from dataflow.cleaning.missing_value_cleaning import clean_missing_values
from dataflow.cleaning.cleaning_strings import clean_strings
from dataflow.cleaning.cleaning_outliers import clean_outliers

def orchestrate_cleaning(df, duplicates=None, missing=None , datatypes = None, strings=None , outliers = None):
    df_copy = df.copy()

    if duplicates is not None:
        df_copy = clean_duplicates(df_copy,duplicates)

    if missing is not None:
        df_copy = clean_missing_values(df_copy,missing)

    if datatypes is not None:
        df_copy = convert_datatype(df_copy,datatypes)

    df_copy = clean_strings(df_copy, strings)

    if outliers is not None:
        df_copy = clean_outliers(df_copy,**outliers)

    return df_copy