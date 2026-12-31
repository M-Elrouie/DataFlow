from dataflow.validation.missing_values import missing_values
from dataflow.validation.duplicate_records import duplicated_records
from dataflow.validation.data_types import check_data_types
from dataflow.validation.schema_validation import validate_schema
from dataflow.validation.constraints import orchestrate_constraints

def orchestrate_validation(df,schema=None,constraints=None):
    result={}
    result["missing_values"] = missing_values(df)
    result["duplicates"] = duplicated_records(df)
    result["data_types"] = check_data_types(df)

    if schema is not None:
        result["schema"] = validate_schema(df, schema)

    if constraints is not None:
        result["constraints"] = orchestrate_constraints(df, constraints)

    return result