import pandas as pd
import pytest

from dataflow.transformation.numerical_transformations.bin_transform import bin_transform


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [10, 25, 60, 15],
        "salary": [500, 3000, 8000, 1500],
        "name": ["Alice", "Bob", "Charlie", "David"]
    })


def test_normal_binning(sample_df):
    result = bin_transform(
        sample_df,
        cols=["age"],
        bins=[[0, 18, 40, 100]],
        labels=[["Young", "Adult", "Senior"]]
    )

    assert result["age"].tolist() == [
        "Young", "Adult", "Senior", "Young"
    ]


def test_multiple_columns(sample_df):
    result = bin_transform(
        sample_df,
        cols=["age", "salary"],
        bins=[
            [0, 18, 40, 100],
            [0, 1000, 5000, 10000]
        ],
        labels=[
            ["Young", "Adult", "Senior"],
            ["Low", "Medium", "High"]
        ]
    )

    assert result["age"].tolist() == [
        "Young", "Adult", "Senior", "Young"
    ]

    assert result["salary"].tolist() == [
        "Low", "Medium", "High", "Medium"
    ]


def test_missing_column(sample_df):
    with pytest.raises(ValueError):
        bin_transform(
            sample_df,
            ["height"],
            [[0, 10, 20]],
            [["Short", "Tall"]]
        )


def test_non_numeric_column(sample_df):
    with pytest.raises(TypeError):
        bin_transform(
            sample_df,
            ["name"],
            [[0, 10, 20]],
            [["Short", "Tall"]]
        )


def test_mismatched_outer_list_lengths(sample_df):
    with pytest.raises(ValueError):
        bin_transform(
            sample_df,
            ["age", "salary"],
            [[0, 18, 40, 100]],
            [["Young", "Adult", "Senior"]]
        )


def test_too_few_labels(sample_df):
    with pytest.raises(ValueError):
        bin_transform(
            sample_df,
            ["age"],
            [[0, 18, 40, 100]],
            [["Young", "Adult"]]
        )


def test_too_many_labels(sample_df):
    with pytest.raises(ValueError):
        bin_transform(
            sample_df,
            ["age"],
            [[0, 18, 40, 100]],
            [["Young", "Adult", "Senior", "Elderly"]]
        )


def test_original_dataframe_unchanged(sample_df):
    original = sample_df.copy()

    bin_transform(
        sample_df,
        ["age"],
        [[0, 18, 40, 100]],
        [["Young", "Adult", "Senior"]]
    )

    pd.testing.assert_frame_equal(sample_df, original)


def test_empty_columns(sample_df):
    result = bin_transform(sample_df, [], [], [])

    pd.testing.assert_frame_equal(result, sample_df)


def test_values_outside_bins(sample_df):
    result = bin_transform(
        sample_df,
        ["age"],
        [[20, 40, 100]],
        [["Adult", "Senior"]]
    )

    assert pd.isna(result["age"].iloc[0])
    assert result["age"].iloc[1] == "Adult"