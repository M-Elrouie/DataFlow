import pandas as pd
import pytest

from dataflow.cleaning.cleaning_orchestrator import orchestrate_cleaning


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "name": [" Alice ", " Bob ", "Bob", "", None],
        "age": [20, None, 25, 30, 35],
        "salary": [1000.0, 2000.0, 2000.0, 3000.0, 4000.0]
    })


def test_duplicates_only(sample_df):
    result = orchestrate_cleaning(sample_df, duplicates="first")

    expected = sample_df.drop_duplicates(keep="first")
    expected["name"] = expected["name"].str.strip()

    pd.testing.assert_frame_equal(result, expected)


def test_missing_values_only(sample_df):
    result = orchestrate_cleaning(
        sample_df,
        missing={"age": "median"}
    )

    expected = sample_df.copy()
    expected["age"] = expected["age"].fillna(expected["age"].median())
    expected["name"] = expected["name"].str.strip()

    pd.testing.assert_frame_equal(result, expected)


def test_datatype_conversion_only(sample_df):
    result = orchestrate_cleaning(
        sample_df,
        datatypes={"age": "float64"}
    )

    expected = sample_df.astype({"age": "float64"})
    expected["name"] = expected["name"].str.strip()

    pd.testing.assert_frame_equal(result, expected)


def test_all_operations(sample_df):
    result = orchestrate_cleaning(
        sample_df,
        duplicates="first",
        missing={"age": "median"},
        datatypes={"age": "float64"}
    )

    expected = sample_df.copy()
    expected = expected.drop_duplicates(keep="first")
    expected["age"] = expected["age"].fillna(expected["age"].median())
    expected["age"] = expected["age"].astype("float64")
    expected["name"] = expected["name"].str.strip()

    pd.testing.assert_frame_equal(result, expected)


def test_no_operations(sample_df):
    result = orchestrate_cleaning(sample_df)

    expected = sample_df.copy()
    expected["name"] = expected["name"].str.strip()

    pd.testing.assert_frame_equal(result, expected)


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    orchestrate_cleaning(
        sample_df,
        duplicates="first",
        missing={"age": "median"},
        datatypes={"age": "float64"},
        strings=["name"]
    )

    pd.testing.assert_frame_equal(sample_df, original)


def test_string_cleaning_only(sample_df):
    result = orchestrate_cleaning(sample_df)

    expected = sample_df.copy()
    expected["name"] = expected["name"].str.strip()

    pd.testing.assert_frame_equal(result, expected)


def test_empty_strings_conversion(sample_df):
    result = orchestrate_cleaning(
        sample_df,
        strings=["name"]
    )

    assert pd.isna(result.loc[3, "name"])
    assert pd.isna(result.loc[4, "name"])


def test_all_cleaning_operations_with_strings(sample_df):
    result = orchestrate_cleaning(
        sample_df,
        duplicates="first",
        missing={"age": "median"},
        datatypes={"age": "float64"},
        strings=["name"]
    )

    assert result["age"].dtype == "float64"
    assert result["name"].iloc[0] == "Alice"
    assert result["name"].iloc[1] == "Bob"
    assert pd.isna(result.loc[3, "name"])