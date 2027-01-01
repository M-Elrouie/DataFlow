import pandas as pd
import numpy as np
import pytest

from dataflow.cleaning.cleaning_strings import clean_strings


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "name": [" Alice ", " Bob ", "   ", "Charlie"],
        "department": [" HR ", " IT ", "", " Finance "],
        "age": [20, 25, 30, 35]
    })


def test_strip_whitespace(sample_df):
    result = clean_strings(sample_df)

    expected = sample_df.copy()
    expected["name"] = ["Alice", "Bob", "", "Charlie"]
    expected["department"] = ["HR", "IT", "", "Finance"]

    pd.testing.assert_frame_equal(result, expected)


def test_convert_empty_strings(sample_df):
    result = clean_strings(sample_df, empty=["name"])

    assert pd.isna(result.loc[2, "name"])
    assert result.loc[2, "department"] == ""


def test_whitespace_becomes_nan(sample_df):
    result = clean_strings(sample_df, empty=["name"])

    assert pd.isna(result.loc[2, "name"])


def test_multiple_empty_columns(sample_df):
    result = clean_strings(
        sample_df,
        empty=["name", "department"]
    )

    assert pd.isna(result.loc[2, "name"])
    assert pd.isna(result.loc[2, "department"])


def test_invalid_column(sample_df):
    with pytest.raises(ValueError):
        clean_strings(sample_df, empty=["email"])


def test_non_string_column(sample_df):
    with pytest.raises(TypeError):
        clean_strings(sample_df, empty=["age"])


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    clean_strings(sample_df, empty=["name", "department"])

    pd.testing.assert_frame_equal(sample_df, original)


def test_no_empty_parameter(sample_df):
    result = clean_strings(sample_df)

    assert result.loc[2, "name"] == ""
    assert result.loc[2, "department"] == ""