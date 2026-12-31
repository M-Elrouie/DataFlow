import pandas as pd
import pytest
from dataflow.validation.numeric_constraints import validate_numeric_constraints


df = pd.DataFrame({
    "name": ["Ahmed", "Sara", "Omar", "Mike"],
    "age": [15, 20, 70, 30],
    "gpa": [2.5, 4.5, 3.0, 3.5]
})


def test_min_constraint():
    result = validate_numeric_constraints(
        df, {"age": {"min": 18}}
    )

    assert result["age"]["count"] == 1
    assert result["age"]["violating_rows"]["age"].tolist() == [15]


def test_max_constraint():
    result = validate_numeric_constraints(
        df, {"age": {"max": 60}}
    )

    assert result["age"]["count"] == 1
    assert result["age"]["violating_rows"]["age"].tolist() == [70]


def test_min_and_max_constraints():
    result = validate_numeric_constraints(
        df, {"age": {"min": 18, "max": 60}}
    )

    assert result["age"]["count"] == 2
    assert result["age"]["violating_rows"]["age"].tolist() == [15, 70]


def test_multiple_columns():
    result = validate_numeric_constraints(
        df, {
            "age": {"min": 18, "max": 60},
            "gpa": {"min": 0, "max": 4}
        }
    )

    assert result["age"]["count"] == 2
    assert result["gpa"]["count"] == 1


def test_no_violations():
    valid_df = pd.DataFrame({"age": [20, 25, 30]})

    result = validate_numeric_constraints(
        valid_df, {"age": {"min": 18, "max": 60}}
    )

    assert result == {}


def test_missing_column():
    with pytest.raises(ValueError):
        validate_numeric_constraints(
            df, {"salary": {"min": 100}}
        )


def test_non_numeric_column():
    with pytest.raises(TypeError):
        validate_numeric_constraints(
            df, {"name": {"min": 18}}
        )


def test_invalid_range():
    with pytest.raises(ValueError):
        validate_numeric_constraints(
            df, {"age": {"min": 60, "max": 18}}
        )
