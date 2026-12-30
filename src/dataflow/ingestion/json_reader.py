from dataflow.ingestion.file_validator import validate_file
import pandas as pd
def ingest_json(file_path):
    file =  validate_file(file_path,".json")
    return pd.read_json(file)    
