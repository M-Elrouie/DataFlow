from dataflow.cleaning.missing_value_cleaning import clean_missing_values
import pandas as pd
import pytest
df = pd.DataFrame({
    "name": ["Ahmed", "Sara", "Omar", "Mike", "Alex", None],
    "age": [20, None, 25, 30, None, 35],
    "salary": [5000, 6000, None, 8000, 6000, None],
    "department": ["IT", "HR", "IT", None, "Sales", "IT"]
})


def test_clean_drop():
    result = clean_missing_values(df, {"name": "drop"})
    expected = df.dropna(subset=["name"])

    pd.testing.assert_frame_equal(result, expected)


def test_clean_mean():
    result = clean_missing_values(df, {"age": "mean"})
    expected = df.copy()
    expected["age"] = expected["age"].fillna(27.5)

    pd.testing.assert_frame_equal(result, expected)


def test_clean_median():
    result = clean_missing_values(df, {"salary": "median"})
    expected = df.copy()
    expected["salary"] = expected["salary"].fillna(6000)

    pd.testing.assert_frame_equal(result, expected)


def test_clean_mode():
    result = clean_missing_values(df, {"department": "mode"})
    expected = df.copy()
    expected["department"] = expected["department"].fillna("IT")

    pd.testing.assert_frame_equal(result, expected)


def test_multiple_strategies():
    result = clean_missing_values(df, {
        "age": "mean",
        "department": "mode"
    })

    expected = df.copy()
    expected["age"] = expected["age"].fillna(27.5)
    expected["department"] = expected["department"].fillna("IT")

    pd.testing.assert_frame_equal(result, expected)

def test_invalid_column():
    with pytest.raises(KeyError):
        clean_missing_values(df, {"unknown": "mean"})


def test_invalid_strategy():
    with pytest.raises(ValueError):
        clean_missing_values(df, {"age": "average"})