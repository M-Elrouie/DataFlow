import pandas as pd
import pytest

from dataflow.transformation.scaling_transformations.standard_scaler import standard_scaling


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "age": [20, 30, 40],
        "salary": [2000, 4000, 6000]
    })


def test_normal_scaling(sample_df):
    result = standard_scaling(sample_df, ["age"])

    assert result["age"].mean() == pytest.approx(0)
    assert result["age"].std(ddof=0) == pytest.approx(1)


def test_multiple_columns(sample_df):
    result = standard_scaling(sample_df, ["age", "salary"])

    for col in ["age", "salary"]:
        assert result[col].mean() == pytest.approx(0)
        assert result[col].std(ddof=0) == pytest.approx(1)


def test_non_selected_columns_unchanged(sample_df):
    result = standard_scaling(sample_df, ["age"])

    pd.testing.assert_series_equal(result["name"], sample_df["name"])
    pd.testing.assert_series_equal(result["salary"], sample_df["salary"])


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        standard_scaling(sample_df, ["height"])


def test_non_numeric_column(sample_df):
    with pytest.raises(TypeError):
        standard_scaling(sample_df, ["name"])


def test_empty_columns(sample_df):
    with pytest.raises(ValueError):
        standard_scaling(sample_df, [])


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    standard_scaling(sample_df, ["age", "salary"])

    pd.testing.assert_frame_equal(sample_df, original)


def test_preserves_dataframe_structure(sample_df):
    result = standard_scaling(sample_df, ["age"])

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == list(sample_df.columns)
    assert result.index.equals(sample_df.index)
