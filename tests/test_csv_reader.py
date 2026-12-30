from dataflow.ingestion.csv_reader import ingest_csv
import pandas as pd


def test_valid_csv():
    result = ingest_csv("data/csv_test_data.csv")
    assert isinstance(result, pd.DataFrame)