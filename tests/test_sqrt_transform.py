import numpy as np
import pandas as pd
import pytest

from dataflow.transformation.numerical_transformations.sqrt_transform import sqrt_transform


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [16, 25, 36, 49],
        "salary": [100, 400, 900, 1600],
        "name": ["Alice", "Bob", "Charlie", "David"]
    })


def test_normal_values(sample_df):
    result = sqrt_transform(sample_df, ["age"])

    expected = sample_df.copy()
    expected["age"] = [4.0, 5.0, 6.0, 7.0]

    pd.testing.assert_frame_equal(result, expected)


def test_multiple_columns(sample_df):
    result = sqrt_transform(sample_df, ["age", "salary"])

    assert result["age"].tolist() == [4, 5, 6, 7]
    assert result["salary"].tolist() == [10, 20, 30, 40]


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        sqrt_transform(sample_df, ["height"])


def test_non_numeric_column(sample_df):
    with pytest.raises(TypeError):
        sqrt_transform(sample_df, ["name"])


def test_negative_values_without_coerce():
    df = pd.DataFrame({"age": [16, -25, 36]})

    with pytest.raises(ValueError):
        sqrt_transform(df, ["age"])


def test_negative_values_with_coerce():
    df = pd.DataFrame({"age": [16, -25, 36]})

    result = sqrt_transform(df, ["age"], coerce=True)

    assert result["age"].iloc[0] == 4
    assert pd.isna(result["age"].iloc[1])
    assert result["age"].iloc[2] == 6


def test_existing_nan():
    df = pd.DataFrame({"age": [16, np.nan, 36]})

    result = sqrt_transform(df, ["age"])

    assert result["age"].iloc[0] == 4
    assert pd.isna(result["age"].iloc[1])
    assert result["age"].iloc[2] == 6


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    sqrt_transform(sample_df, ["age"])

    pd.testing.assert_frame_equal(sample_df, original)


def test_empty_columns(sample_df):
    result = sqrt_transform(sample_df, [])

    pd.testing.assert_frame_equal(result, sample_df)


def test_all_nan_column():
    df = pd.DataFrame({"age": [np.nan, np.nan, np.nan]})

    result = sqrt_transform(df, ["age"])

    assert result["age"].isna().all()
