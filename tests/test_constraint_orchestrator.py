import pandas as pd

from dataflow.validation.constraints import orchestrate_constraints


df = pd.DataFrame({
    "age": [17, 22, 25, 30],
    "department": ["Engineering", "Marketing", "HR", "Engineering"],
    "gpa": [3.5, 3.8, 4.2, 2.9]
})


def test_mixed_constraints():
    constraints = {
        "age": {"min": 18, "max": 60},
        "department": {
            "allowed_values": ["HR", "Engineering"]
        },
        "gpa": {"min": 0, "max": 4}
    }

    result = orchestrate_constraints(df, constraints)

    assert result["age"]["count"] == 1
    assert result["department"]["count"] == 1
    assert result["gpa"]["count"] == 1


def test_no_violations():
    valid_df = pd.DataFrame({
        "age": [20, 25, 30],
        "department": ["HR", "Engineering", "HR"]
    })

    constraints = {
        "age": {"min": 18, "max": 60},
        "department": {
            "allowed_values": ["HR", "Engineering"]
        }
    }

    result = orchestrate_constraints(valid_df, constraints)

    assert result == {}


def test_only_one_column_has_violations():
    valid_df = pd.DataFrame({
        "age": [17, 25, 30],
        "department": ["HR", "Engineering", "HR"]
    })

    constraints = {
        "age": {"min": 18},
        "department": {
            "allowed_values": ["HR", "Engineering"]
        }
    }

    result = orchestrate_constraints(valid_df, constraints)

    assert list(result.keys()) == ["age"]
    assert result["age"]["count"] == 1