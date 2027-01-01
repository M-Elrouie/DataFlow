import pytest
import pandas as pd

from dataflow.cleaning.cleaning_outliers import clean_outliers


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [10, 12, 11, 13, 100],
        "salary": [100, 110, 105, 115, 120],
        "department": ["HR", "IT", "HR", "IT", "Sales"]
    })


def test_iqr_outlier_removal(sample_df):
    result = clean_outliers(sample_df, method="iqr", columns=["age"])

    assert 100 not in result["age"].values


def test_zscore_outlier_removal():
    df = pd.DataFrame({
        "age": [10, 10, 10, 10, 100]
    })

    result = clean_outliers(df, method="z-score", threshold=1.5)

    assert 100 not in result["age"].values


def test_automatic_numeric_column_selection(sample_df):
    result = clean_outliers(sample_df)

    assert 100 not in result["age"].values
    assert "department" in result.columns


def test_selected_columns_only():
    df = pd.DataFrame({
        "age": [10, 12, 11, 13, 14],
        "salary": [100, 110, 105, 115, 10000]
    })

    result = clean_outliers(df, columns=["age"])

    assert len(result) == 5


def test_invalid_column(sample_df):
    with pytest.raises(ValueError):
        clean_outliers(sample_df, columns=["height"])


def test_non_numeric_column(sample_df):
    with pytest.raises(TypeError):
        clean_outliers(sample_df, columns=["department"])


def test_invalid_method(sample_df):
    with pytest.raises(ValueError):
        clean_outliers(sample_df, method="random")


def test_negative_threshold(sample_df):
    with pytest.raises(ValueError):
        clean_outliers(sample_df, threshold=-1)


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    clean_outliers(sample_df)

    pd.testing.assert_frame_equal(sample_df, original)


def test_no_numeric_columns():
    df = pd.DataFrame({
        "name": ["Alice", "Bob"],
        "department": ["HR", "IT"]
    })

    with pytest.raises(TypeError):
        clean_outliers(df)