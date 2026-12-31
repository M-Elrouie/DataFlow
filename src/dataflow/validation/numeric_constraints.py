import pandas as pd
def validate_numeric_constraints(df,constraint:dict):
    faults = {}
    for key,val in constraint.items():
        if key not in df.columns:
            raise ValueError("constraint column not dound in given dataframe")
        elif pd.api.types.is_numeric_dtype(df[key]):
            faults[key] = {}

            if "max" in val and "min" in val and val["max"] < val["min"]:
                raise ValueError()
            
            if "min" in val:
                violations = df[df[key] < val["min"]]
                
                faults[key]["count"] = len(violations)
                faults[key]["violating_rows"] = violations
                    
            if "max" in val:
                violations = df[df[key] > val["max"]]
                if"count" in faults[key]:
                    faults[key]["count"] += len(violations)
                    faults[key]["violating_rows"] = pd.concat([faults[key]["violating_rows"], violations]).reset_index(drop=True) 
                else:
                      faults[key]["count"] = len(violations)
                      faults[key]["violating_rows"] = violations

            if faults[key].get("count", 0) == 0:
                del faults[key]

        else:
            raise TypeError()
    return faults
        
            
        

    