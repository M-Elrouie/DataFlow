from dataflow.validation.numeric_constraints import validate_numeric_constraints
from dataflow.validation.categorical_constraints import validate_categorical_constraints


def orchestrate_constraints(df,constraint):
    result={}
    for key,val in constraint.items():
        if "min" in val or "max" in val:
           result.update( validate_numeric_constraints(df,{key:val})) 
        elif "allowed_values" in val:
           result.update( validate_categorical_constraints(df,{key:val})) 
           
    return result