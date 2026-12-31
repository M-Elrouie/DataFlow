import pandas as pd
import pytest

from dataflow.validation.categorical_constraints import validate_categorical_constraints


df = pd.DataFrame({
    "name": ["Ahmed", "Sara", "Omar", "Mike", "Alex"],
    "department": ["Engineering", "Analytics", "HR", "Marketing", "Enginering"]
})


def test_invalid_categories():
    result = validate_categorical_constraints(
        df,
        {"department": {"allowed_values": ["Engineering", "Analytics", "HR"]}}
    )

    assert result["department"]["count"] == 2
    assert result["department"]["violating_rows"]["department"].tolist() == [
        "Marketing", "Enginering"
    ]


def test_all_valid_categories():
    valid_df = pd.DataFrame({
        "department": ["Engineering", "Analytics", "HR"]
    })

    result = validate_categorical_constraints(
        valid_df,
        {"department": {"allowed_values": ["Engineering", "Analytics", "HR"]}}
    )

    assert result == {}


def test_missing_values():
    missing_df = pd.DataFrame({
        "department": ["Engineering", None, "Marketing", "HR"]
    })

    result = validate_categorical_constraints(
        missing_df,
        {"department": {"allowed_values": ["Engineering", "Analytics", "HR"]}}
    )

    assert result["department"]["count"] == 1
    assert result["department"]["violating_rows"]["department"].tolist() == [
        "Marketing"
    ]


def test_missing_column():
    with pytest.raises(ValueError):
        validate_categorical_constraints(
            df,
            {"salary": {"allowed_values": ["High", "Low"]}}
        )


def test_non_string_column():
    numeric_df = pd.DataFrame({
        "age": [20, 25, 30]
    })

    with pytest.raises(ValueError):
        validate_categorical_constraints(
            numeric_df,
            {"age": {"allowed_values": [20, 25, 30]}}
        )