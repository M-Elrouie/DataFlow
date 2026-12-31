from dataflow.validation.missing_values import missing_values
import pandas as pd

df = pd.DataFrame({
    "name": ["Ahmed", "Sara", "Omar"],
    "age": [20, None, 19]
})
df2= pd.DataFrame({
    "name": ["Ahmed", "Sara", "Omar"],
    "age": [20, 21, 19]
})

df3 = pd.DataFrame({
    "name": [None, None],
    "age": [None, None]
})

def test_missing_values():
    assert missing_values(df) == {"age":1}

def test_no_missing_values():
    assert missing_values(df2) == {}

def test_all_missing_values():
    assert missing_values(df3) == {"name": 2, "age": 2}