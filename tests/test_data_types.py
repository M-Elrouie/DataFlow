import pandas as pd
from dataflow.validation.data_types import check_data_types

def test_check_data_types():
    df = pd.DataFrame({
        "name":["mohamed","alex","mike"],
        "age" :[20,17,24],
        "gpa": [3.3 , 0, 3.4]
    })

    assert check_data_types(df) == {"name":"str","age":"int64","gpa":"float64"}
