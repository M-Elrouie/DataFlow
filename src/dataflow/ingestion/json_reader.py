import pandas as pd
from pathlib import Path
def ingest_json(file_name):
    file = Path(file_name)

    if not file.exists():
        raise FileNotFoundError()
    elif not file.is_file():
        raise IsADirectoryError()
    elif file.suffix.lower() != ".json":
        raise ValueError()
    
    else:
        return pd.read_json(file)