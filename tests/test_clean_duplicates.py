import pandas as pd
import pytest

from dataflow.cleaning.duplicates_cleaning import clean_duplicates


df = pd.DataFrame({
    "name": ["Ahmed", "Sara", "Ahmed", "Omar", "Sara"],
    "age": [20, 21, 20, 19, 21],
    "department": ["IT", "HR", "IT", "Sales", "HR"]
})


def test_keep_first():
    result = clean_duplicates(df, keep="first")
    expected = df.drop_duplicates(keep="first")

    pd.testing.assert_frame_equal(result, expected)


def test_keep_last():
    result = clean_duplicates(df, keep="last")
    expected = df.drop_duplicates(keep="last")

    pd.testing.assert_frame_equal(result, expected)


def test_keep_false():
    result = clean_duplicates(df, keep=False)
    expected = df.drop_duplicates(keep=False)

    pd.testing.assert_frame_equal(result, expected)


def test_invalid_keep():
    with pytest.raises(ValueError):
        clean_duplicates(df, keep="invalid")


def test_original_unchanged():
    original = df.copy()

    clean_duplicates(df)

    pd.testing.assert_frame_equal(df, original)