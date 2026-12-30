from pathlib import Path
import pandas as pd
def ingest_csv(file_path):
    file = Path(file_path)

    if not file.exists():
        raise FileNotFoundError()
    elif not file.is_file():
        raise IsADirectoryError()
    elif file.suffix.lower() != ".csv":  
        raise ValueError()  
    
    else:
        return pd.read_csv(file)
