from dataflow.ingestion.csv_reader import ingest_csv
import pandas as pd
import pytest


def test_valid_csv():
    result = ingest_csv("data/csv_test_data.csv")
    assert isinstance(result,pd.DataFrame)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        ingest_csv("data/nonexistent_csv.csv")

def test_directory():
    with pytest.raises(IsADirectoryError):
        ingest_csv("data")


def test_wrong_extension():
    with pytest.raises(ValueError):
        ingest_csv("data/test_file.txt")