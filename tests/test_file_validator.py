import pytest
from pathlib import Path

from dataflow.ingestion.file_validator import validate_file

def test_valid_file():
    result = validate_file("data/csv_test_data.csv", ".csv")
    assert isinstance(result, Path)

def test_missing_file():
    with pytest.raises(FileNotFoundError):
        validate_file("data/nonexistent_csv.csv", ".csv")


def test_directory():
    with pytest.raises(IsADirectoryError):
        validate_file("data", ".csv")


def test_wrong_extension():
    with pytest.raises(ValueError):
        validate_file("data/test_file.txt", ".csv")