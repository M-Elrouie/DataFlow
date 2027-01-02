import pandas as pd
import pytest

from dataflow.transformation.numerical_transformations.numerical_transform_orchestrator import numerical_orchestrator


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [4, 9, 16, 25, 36],
        "salary": [10, 100, 1000, 10000, 100000],
        "experience": [1, 3, 5, 7, 9]
    })


def test_sqrt_transformation(sample_df):
    result = numerical_orchestrator(sample_df, sqrt={"cols": ["age"]})

    assert result["age"].tolist() == [2, 3, 4, 5, 6]


def test_log_transformation(sample_df):
    result = numerical_orchestrator(sample_df, log={"cols": ["salary"]})

    assert result["salary"].tolist() == pytest.approx(
        [2.302585, 4.605170, 6.907755, 9.210340, 11.512925]
    )


def test_binning_transformation(sample_df):
    result = numerical_orchestrator(
        sample_df,
        binning={
            "cols": ["experience"],
            "bins": [[0, 3, 6, 10]],
            "labels": [["Beginner", "Intermediate", "Advanced"]]
        }
    )

    assert result["experience"].tolist() == [
        "Beginner", "Beginner", "Intermediate", "Advanced", "Advanced"
    ]


def test_sqrt_with_coerce(sample_df):
    sample_df["age"] = [-4, 9, 16, 25, 36]

    result = numerical_orchestrator(
        sample_df,
        sqrt={"cols": ["age"], "coerce": True}
    )

    assert pd.isna(result["age"].iloc[0])
    assert result["age"].iloc[1:].tolist() == [3, 4, 5, 6]


def test_log_with_coerce(sample_df):
    sample_df["salary"] = [0, 100, 1000, 10000, 100000]

    result = numerical_orchestrator(
        sample_df,
        log={"cols": ["salary"], "coerce": True}
    )

    assert pd.isna(result["salary"].iloc[0])
    assert result["salary"].iloc[1:].notna().all()


def test_multiple_transformations(sample_df):
    result = numerical_orchestrator(
        sample_df,
        sqrt={"cols": ["age"]},
        log={"cols": ["salary"]},
        binning={
            "cols": ["experience"],
            "bins": [[0, 3, 6, 10]],
            "labels": [["Beginner", "Intermediate", "Advanced"]]
        }
    )

    assert result["age"].tolist() == [2, 3, 4, 5, 6]
    assert result["salary"].iloc[0] == pytest.approx(2.302585)
    assert result["experience"].iloc[0] == "Beginner"


def test_no_transformation_requested(sample_df):
    result = numerical_orchestrator(sample_df)

    pd.testing.assert_frame_equal(result, sample_df)


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        numerical_orchestrator(sample_df, sqrt={"cols": ["height"]})


def test_non_numeric_column(sample_df):
    sample_df["name"] = ["A", "B", "C", "D", "E"]

    with pytest.raises(TypeError):
        numerical_orchestrator(sample_df, log={"cols": ["name"]})


def test_empty_columns(sample_df):
    with pytest.raises(ValueError):
        numerical_orchestrator(
            sample_df,
            binning={
                "cols": [],
                "bins": [],
                "labels": []
            }
        )


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    numerical_orchestrator(
        sample_df,
        sqrt={"cols": ["age"]},
        log={"cols": ["salary"]}
    )

    pd.testing.assert_frame_equal(sample_df, original)


def test_preserves_dataframe_structure(sample_df):
    result = numerical_orchestrator(sample_df, sqrt={"cols": ["age"]})

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == list(sample_df.columns)
    assert result.index.equals(sample_df.index)