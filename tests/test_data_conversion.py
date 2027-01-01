import pandas as pd
import pytest

from dataflow.cleaning.data_type_conversion import convert_datatype


df = pd.DataFrame({
    "name": ["Ahmed", "Sara", "Omar"],
    "age": ["20", "25", "30"],
    "salary": [5000, 6000, 7000]
})


def test_single_conversion():
    result = convert_datatype(df, {"age": "int64"})

    expected = df.copy()
    expected["age"] = expected["age"].astype("int64")

    pd.testing.assert_frame_equal(result, expected)


def test_multiple_conversions():
    result = convert_datatype(df, {
        "age": "int64",
        "salary": "float64"
    })

    expected = df.copy()
    expected["age"] = expected["age"].astype("int64")
    expected["salary"] = expected["salary"].astype("float64")

    pd.testing.assert_frame_equal(result, expected)


def test_invalid_column():
    with pytest.raises(KeyError):
        convert_datatype(df, {"unknown": "int64"})


def test_invalid_conversion():
    with pytest.raises(ValueError):
        convert_datatype(df, {"name": "int64"})


def test_original_unchanged():
    original = df.copy()

    convert_datatype(df, {"age": "int64"})

    pd.testing.assert_frame_equal(df, original)
