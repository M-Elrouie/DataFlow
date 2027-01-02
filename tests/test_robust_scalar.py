import pandas as pd
import pytest

from dataflow.transformation.scaling_transformations.robust_scaler import robust_scaling


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
        "age": [20, 30, 40, 50, 60],
        "salary": [2000, 4000, 6000, 8000, 10000]
    })


def test_normal_scaling(sample_df):
    result = robust_scaling(sample_df, ["age"])

    assert result["age"].median() == pytest.approx(0)


def test_multiple_columns(sample_df):
    result = robust_scaling(sample_df, ["age", "salary"])

    for col in ["age", "salary"]:
        assert result[col].median() == pytest.approx(0)


def test_custom_quantile_range(sample_df):
    result = robust_scaling(
        sample_df, ["age"], quantile_range=(10, 90)
    )

    assert result["age"].median() == pytest.approx(0)


def test_with_centering_disabled(sample_df):
    result = robust_scaling(
        sample_df, ["age"], with_centering=False
    )

    assert result["age"].median() != pytest.approx(0)


def test_with_scaling_disabled(sample_df):
    result = robust_scaling(
        sample_df, ["age"], with_scaling=False
    )

    assert result["age"].median() == pytest.approx(0)


def test_unit_variance_enabled(sample_df):
    result = robust_scaling(
        sample_df, ["age"], unit_variance=True
    )

    assert result["age"].median() == pytest.approx(0)


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        robust_scaling(sample_df, ["height"])


def test_non_numeric_column(sample_df):
    with pytest.raises(TypeError):
        robust_scaling(sample_df, ["name"])


def test_empty_columns(sample_df):
    with pytest.raises(ValueError):
        robust_scaling(sample_df, [])


def test_invalid_quantile_range_type(sample_df):
    with pytest.raises(TypeError):
        robust_scaling(sample_df, ["age"], quantile_range=[25, 75])


@pytest.mark.parametrize("quantile_range", [
    (25,),
    (10, 50, 90),
])
def test_invalid_quantile_range_length(sample_df, quantile_range):
    with pytest.raises(ValueError):
        robust_scaling(sample_df, ["age"], quantile_range=quantile_range)


@pytest.mark.parametrize("quantile_range", [
    (0, 75),
    (25, 101),
    (75, 25),
    (50, 50),
])
def test_invalid_quantile_range_values(sample_df, quantile_range):
    with pytest.raises(ValueError):
        robust_scaling(sample_df, ["age"], quantile_range=quantile_range)


@pytest.mark.parametrize("quantile_range", [
    ("a", 75),
    (25, None),
    (True, 75),
])
def test_non_numeric_quantile_range(sample_df, quantile_range):
    with pytest.raises(TypeError):
        robust_scaling(sample_df, ["age"], quantile_range=quantile_range)


@pytest.mark.parametrize("parameter", [
    "with_centering",
    "with_scaling",
    "unit_variance",
])
def test_invalid_boolean_parameters(sample_df, parameter):
    kwargs = {parameter: 1}

    with pytest.raises(TypeError):
        robust_scaling(sample_df, ["age"], **kwargs)


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    robust_scaling(sample_df, ["age", "salary"])

    pd.testing.assert_frame_equal(sample_df, original)


def test_non_selected_columns_unchanged(sample_df):
    result = robust_scaling(sample_df, ["age"])

    pd.testing.assert_series_equal(result["name"], sample_df["name"])
    pd.testing.assert_series_equal(result["salary"], sample_df["salary"])


def test_preserves_dataframe_structure(sample_df):
    result = robust_scaling(sample_df, ["age"])

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == list(sample_df.columns)
    assert result.index.equals(sample_df.index)