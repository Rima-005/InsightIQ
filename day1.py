import pandas as pd

# Load customer dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Explore the dataset
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- DATASET INFORMATION ---")
df.info()

print("\n--- BLANK TOTAL CHARGES ---")
blank_values = df["TotalCharges"].str.strip().eq("").sum()
print("Blank values:", blank_values)

print("\n--- DUPLICATE ROWS ---")
print("Duplicates:", df.duplicated().sum())

print("\n--- CUSTOMERS WITH BLANK TOTAL CHARGES ---")

blank_mask = df["TotalCharges"].str.strip().eq("")

print(
    df.loc[
        blank_mask,
        ["customerID", "tenure", "MonthlyCharges",
         "TotalCharges", "Churn"]
    ]
)
# Convert blank strings into missing values
df["TotalCharges"] = df["TotalCharges"].replace(
    r"^\s*$", float("nan"), regex=True
)

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print("\n--- AFTER CLEANING ---")

print("Data type:")
print(df["TotalCharges"].dtype)

print("\nMissing values:")
print(df["TotalCharges"].isnull().sum())

print("\nTenure zero customers:")
print((df["tenure"] == 0).sum())

print("\n--- NUMERICAL DATA ANALYSIS ---")

print(df[[
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]].describe())

print("\n--- CHURN VS MONTHLY CHARGES ---")

print(
    df.groupby("Churn")["MonthlyCharges"].mean()
)

print("\n--- CHURN VS TENURE ---")

print(
    df.groupby("Churn")["tenure"].mean()
)