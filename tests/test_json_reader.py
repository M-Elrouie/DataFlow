from dataflow.ingestion.json_reader import ingest_json
import pandas as pd
import pytest


def test_valid_csv():
    result = ingest_json("data/json_test_data.json")
    assert isinstance(result,pd.DataFrame)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        ingest_json("data/nonexistent_json.json")

def test_directory():
    with pytest.raises(IsADirectoryError):
        ingest_json("data")


def test_wrong_extension():
    with pytest.raises(ValueError):
        ingest_json("data/test_file_2.txt")