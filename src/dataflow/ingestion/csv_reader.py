from dataflow.ingestion.file_validator import validate_file
import pandas as pd
def ingest_csv(file_path):
    file =  validate_file(file_path,".csv")
    return pd.read_csv(file)    
