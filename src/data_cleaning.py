
import pandas as pd


def clean_data(df):
    # Replace blank values with NaN
    df["TotalCharges"] = df["TotalCharges"].replace(
        r"^\s*$", float("nan"), regex=True
    )

    # Convert TotalCharges into numeric format
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    return df
