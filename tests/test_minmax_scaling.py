import pandas as pd
import pytest

from dataflow.transformation.scaling_transformations.minmax_scaler import minmax_scaling


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "age": [20, 30, 40],
        "salary": [2000, 4000, 6000]
    })


def test_normal_scaling(sample_df):
    result = minmax_scaling(sample_df, ["age"])

    assert result["age"].min() == pytest.approx(0)
    assert result["age"].max() == pytest.approx(1)


def test_multiple_columns(sample_df):
    result = minmax_scaling(sample_df, ["age", "salary"])

    for col in ["age", "salary"]:
        assert result[col].min() == pytest.approx(0)
        assert result[col].max() == pytest.approx(1)


def test_custom_feature_range(sample_df):
    result = minmax_scaling(sample_df, ["age"], feature_range=(0, 100))

    assert result["age"].min() == pytest.approx(0)
    assert result["age"].max() == pytest.approx(100)


def test_negative_feature_range(sample_df):
    result = minmax_scaling(sample_df, ["age"], feature_range=(-1, 1))

    assert result["age"].min() == pytest.approx(-1)
    assert result["age"].max() == pytest.approx(1)


def test_constant_column():
    df = pd.DataFrame({"age": [25, 25, 25]})

    result = minmax_scaling(df, ["age"])

    assert (result["age"] == 0).all()


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        minmax_scaling(sample_df, ["height"])


def test_non_numeric_column(sample_df):
    with pytest.raises(TypeError):
        minmax_scaling(sample_df, ["name"])


def test_empty_columns(sample_df):
    with pytest.raises(ValueError):
        minmax_scaling(sample_df, [])


def test_invalid_feature_range_type(sample_df):
    with pytest.raises(TypeError):
        minmax_scaling(sample_df, ["age"], feature_range=[0, 1])


@pytest.mark.parametrize("feature_range", [
    (0,),
    (0, 1, 2),
])
def test_invalid_feature_range_length(sample_df, feature_range):
    with pytest.raises(ValueError):
        minmax_scaling(sample_df, ["age"], feature_range=feature_range)


@pytest.mark.parametrize("feature_range", [
    (5, 5),
    (10, 0),
])
def test_invalid_feature_range_order(sample_df, feature_range):
    with pytest.raises(ValueError):
        minmax_scaling(sample_df, ["age"], feature_range=feature_range)


@pytest.mark.parametrize("feature_range", [
    ("hello", 1),
    (0, None),
    (True, 1),
])
def test_invalid_feature_range_values(sample_df, feature_range):
    with pytest.raises(TypeError):
        minmax_scaling(sample_df, ["age"], feature_range=feature_range)


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    minmax_scaling(sample_df, ["age", "salary"])

    pd.testing.assert_frame_equal(sample_df, original)


def test_non_selected_columns_unchanged(sample_df):
    result = minmax_scaling(sample_df, ["age"])

    pd.testing.assert_series_equal(result["name"], sample_df["name"])
    pd.testing.assert_series_equal(result["salary"], sample_df["salary"])


def test_preserves_dataframe_structure(sample_df):
    result = minmax_scaling(sample_df, ["age"])

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == list(sample_df.columns)
    assert result.index.equals(sample_df.index)