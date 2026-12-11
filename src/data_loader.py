
import pandas as pd

# Load customer dataset
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df
