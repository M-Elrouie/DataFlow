import pandas as pd

from dataflow.validation.validation_orchestrator import orchestrate_validation


df = pd.DataFrame({
    "name": ["Ahmed", "Sara", "Omar", "Mike", "Ahmed"],
    "age": [17, 22, None, 30, 17],
    "department": ["Engineering", "Analytics", "HR", "Marketing", "Engineering"],
    "gpa": [3.5, 3.8, 4.2, 2.9, 3.5]
})

schema = {
    "name": df["name"].dtype,
    "age": df["age"].dtype,
    "department": df["department"].dtype,
    "gpa": df["gpa"].dtype
}

constraints = {
    "age": {"min": 18, "max": 60},
    "department": {
        "allowed_values": ["Engineering", "Analytics", "HR"]
    },
    "gpa": {"min": 0, "max": 4}
}


def assert_results_equal(actual, expected):
    assert actual.keys() == expected.keys()

    for key in expected:
        if isinstance(expected[key], dict):
            assert_results_equal(actual[key], expected[key])

        elif isinstance(expected[key], pd.DataFrame):
            pd.testing.assert_frame_equal(
                actual[key], expected[key]
            )

        else:
            assert actual[key] == expected[key]


def test_basic_validation():
    result = orchestrate_validation(df)

    expected = {
        "missing_values": {"age": 1},
        "duplicates": {
            "count": 1,
            "duplicated_rows": df[df.duplicated(keep=False)]
        },
        "data_types": {
            col: df[col].dtype for col in df.columns
        }
    }

    assert_results_equal(result, expected)


def test_schema_validation():
    result = orchestrate_validation(df, schema=schema)

    assert result["schema"] is True
    assert "constraints" not in result


def test_constraint_validation():
    result = orchestrate_validation(df, constraints=constraints)
    assert result["constraints"]["age"]["count"] == 2
    assert result["constraints"]["department"]["count"] == 1
    assert result["constraints"]["gpa"]["count"] == 1
    assert "schema" not in result


def test_full_validation():
    result = orchestrate_validation(
    df,
    schema=schema,
    constraints=constraints
)

    assert result["schema"] is True
    assert result["missing_values"] == {"age": 1}
    assert result["constraints"]["age"]["count"] == 2
    assert result["constraints"]["department"]["count"] == 1
    assert result["constraints"]["gpa"]["count"] == 1