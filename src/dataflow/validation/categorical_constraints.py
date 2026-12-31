import pandas as pd

def validate_categorical_constraints(df , constraint):
    faults = {}
    
    for key,val in constraint.items():
        
        if key not in df.columns:
            raise ValueError()
        elif pd.api.types.is_string_dtype(df[key]):
            faults[key] = {}
            violations = df[(~df[key].isin(val["allowed_values"])) & df[key].notna()]
            faults[key]["count"]= len(violations)
            faults[key]["violating_rows"] = violations 

        else:
            raise ValueError()
        if faults[key].get("count", 0) == 0:
            del faults[key]

    return faults