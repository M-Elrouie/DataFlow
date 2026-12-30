from pathlib import Path

def validate_file(file_path,extension):
    file = Path(file_path)
    if not file.exists():
        raise FileNotFoundError()
    elif not file.is_file():
        raise IsADirectoryError()
    elif file.suffix.lower() != extension:  
        raise ValueError()  
    else:
        return file