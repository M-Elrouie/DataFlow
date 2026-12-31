import pytest
import pandas as pd
from dataflow.validation.schema_validation import validate_schema
def test_schema_validation():
    schema = {
        "name":"str",
        "age": "int64"
        ,"gpa":"float64"
    }
    df = pd.DataFrame({
        "name":["mohamed","alex","mike"],
        "age" :[20,17,24],
        "gpa": [3.3 , 0, 3.4]
    })

    assert validate_schema(df,schema)== True

def test_schema_missing():
    schema = {
            "name":"str",
            "age": "int64"
            ,"gpa":"float64"
        }
    df = pd.DataFrame({
            "name":["mohamed","alex","mike"],
            "age" :[20,17,24],
        })
    
    with pytest.raises(KeyError):
        validate_schema(df,schema)

def test_schema_incorrect_dtype():
    schema = {
            "name":"str",
            "age": "int64"
            ,"gpa":"float64"
        }
    df = pd.DataFrame({
            "name":["mohamed","alex","mike"],
            "age" :["20","17","24"],
            "gpa":[3.3,0,3.4]
        })
    
    with pytest.raises(ValueError):
        validate_schema(df,schema)