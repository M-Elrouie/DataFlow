import numpy as np
import pandas as pd
import pytest

from dataflow.transformation.numerical_transformations.log_transform import log_transform


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [1, np.e, np.e**2, np.e**3],
        "salary": [10, 100, 1000, 10000],
        "name": ["Alice", "Bob", "Charlie", "David"]
    })


def test_normal_values(sample_df):
    result = log_transform(sample_df, ["age"])

    expected = sample_df.copy()
    expected["age"] = [0.0, 1.0, 2.0, 3.0]

    pd.testing.assert_frame_equal(result, expected)


def test_multiple_columns(sample_df):
    result = log_transform(sample_df, ["age", "salary"])

    assert np.allclose(result["age"], [0, 1, 2, 3])
    assert np.allclose(result["salary"], np.log([10, 100, 1000, 10000]))


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        log_transform(sample_df, ["height"])


def test_non_numeric_column(sample_df):
    with pytest.raises(TypeError):
        log_transform(sample_df, ["name"])


def test_zero_without_coerce():
    df = pd.DataFrame({"value": [1, 0, 10]})

    with pytest.raises(ValueError):
        log_transform(df, ["value"])


def test_negative_without_coerce():
    df = pd.DataFrame({"value": [1, -5, 10]})

    with pytest.raises(ValueError):
        log_transform(df, ["value"])


def test_invalid_values_with_coerce():
    df = pd.DataFrame({"value": [1, 0, -5, 10]})

    result = log_transform(df, ["value"], coerce=True)

    assert result["value"].iloc[0] == 0
    assert pd.isna(result["value"].iloc[1])
    assert pd.isna(result["value"].iloc[2])
    assert np.isclose(result["value"].iloc[3], np.log(10))


def test_existing_nan():
    df = pd.DataFrame({"value": [1, np.nan, 10]})

    result = log_transform(df, ["value"])

    assert pd.isna(result["value"].iloc[1])


def test_original_dataframe_unchanged():
    df = pd.DataFrame({"value": [1, 0, 10]})
    original = df.copy()

    log_transform(df, ["value"], coerce=True)

    pd.testing.assert_frame_equal(df, original)


def test_empty_columns(sample_df):
    result = log_transform(sample_df, [])

    pd.testing.assert_frame_equal(result, sample_df)


def test_all_nan_column():
    df = pd.DataFrame({"value": [np.nan, np.nan, np.nan]})

    result = log_transform(df, ["value"])

    assert result["value"].isna().all()