import pandas as pd
import os

def load_dataset(file_path):
    """
    Loads the dataset from a CSV file and validates columns.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    
    df = pd.read_csv(file_path)
    print(f"Dataset loaded successfully with {df.shape[0]} records and {df.shape[1]} features.")
    
    # Basic validation
    required_columns = ['Target']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from dataset")
            
    return df
