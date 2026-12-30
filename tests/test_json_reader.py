from dataflow.ingestion.json_reader import ingest_json
import pandas as pd


def test_valid_json():
    result = ingest_json("data/json_test_data.json")
    assert isinstance(result, pd.DataFrame)