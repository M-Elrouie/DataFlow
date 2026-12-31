import pandas as pd
from dataflow.validation.duplicate_records import duplicated_records
df = pd.DataFrame(
    {"name":["mohamed" , "mike" , "mohamed", "alex","mike"],
     "age":[20,19,20,17,24]
     }
)
expected = pd.DataFrame({
    "name": ["mohamed", "mohamed"],
    "age": [20, 20]
})

df2 = pd.DataFrame(
    {"name":["mohamed" ,"alex","mike"],
     "age":[20,19,24]
     }
)

expected2 = df2.iloc[0:0].copy()

def test_duplicates():
    result = duplicated_records(df)
    assert result["count"] == 1
    pd.testing.assert_frame_equal(result["duplicated_rows"].reset_index(drop=True),expected)

def test_no_duplicates():
    result = duplicated_records(df2)
    assert result["count"] == 0
    pd.testing.assert_frame_equal(result["duplicated_rows"].reset_index(drop=True),expected2)