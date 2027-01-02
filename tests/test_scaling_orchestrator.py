import pandas as pd
import pytest

from dataflow.transformation.scaling_transformations.scaling_orchestrator import scaling_orchestrator


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [20, 30, 40, 50, 60],
        "salary": [2000, 4000, 6000, 8000, 10000],
        "experience": [1, 3, 5, 7, 9]
    })


def test_standard_scaling(sample_df):
    result = scaling_orchestrator(sample_df, standard=["age"])

    assert result["age"].mean() == pytest.approx(0)
    assert result["salary"].equals(sample_df["salary"])


def test_minmax_scaling(sample_df):
    result = scaling_orchestrator(sample_df, minmax=["age"])

    assert result["age"].min() == pytest.approx(0)
    assert result["age"].max() == pytest.approx(1)


def test_robust_scaling(sample_df):
    result = scaling_orchestrator(sample_df, robust=["age"])

    assert result["age"].median() == pytest.approx(0)


def test_multiple_scaling_methods(sample_df):
    result = scaling_orchestrator(
        sample_df,
        standard=["age"],
        minmax=["salary"],
        robust=["experience"]
    )

    assert result["age"].mean() == pytest.approx(0)
    assert result["salary"].min() == pytest.approx(0)
    assert result["salary"].max() == pytest.approx(1)
    assert result["experience"].median() == pytest.approx(0)


def test_no_scaling_requested(sample_df):
    result = scaling_orchestrator(sample_df)

    pd.testing.assert_frame_equal(result, sample_df)


def test_empty_columns(sample_df):
    with pytest.raises(ValueError):
        scaling_orchestrator(sample_df, standard=[])


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        scaling_orchestrator(sample_df, minmax=["height"])


def test_non_numeric_column(sample_df):
    sample_df["name"] = ["A", "B", "C", "D", "E"]

    with pytest.raises(TypeError):
        scaling_orchestrator(sample_df, robust=["name"])


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    scaling_orchestrator(
        sample_df,
        standard=["age"],
        minmax=["salary"]
    )

    pd.testing.assert_frame_equal(sample_df, original)


def test_preserves_dataframe_structure(sample_df):
    result = scaling_orchestrator(sample_df, standard=["age"])

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == list(sample_df.columns)
    assert result.index.equals(sample_df.index)