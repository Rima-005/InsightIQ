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
import plotly.express as px

# Chart 1: Customer Churn Distribution
churn_counts = df["Churn"].value_counts().reset_index()
churn_counts.columns = ["Churn", "Customers"]

fig1 = px.bar(
    churn_counts,
    x="Churn",
    y="Customers",
    color="Churn",
    title="Customer Churn Distribution",
    text="Customers"
)

fig1.show()


# Chart 2: Monthly Charges vs Churn
fig2 = px.box(
    df,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Monthly Charges vs Customer Churn"
)

fig2.show()


# Chart 3: Tenure vs Churn
fig3 = px.box(
    df,
    x="Churn",
    y="tenure",
    color="Churn",
    title="Customer Tenure vs Churn"
)

fig3.show()
# Contract Type vs Churn Rate

contract_churn = df.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
).reset_index(name="ChurnRate")

print("\n--- CONTRACT TYPE VS CHURN RATE ---")
print(contract_churn)

# Visualize
fig4 = px.bar(
    contract_churn,
    x="Contract",
    y="ChurnRate",
    color="Contract",
    title="Churn Rate by Contract Type",
    text_auto=".2f"
)

fig4.show()

# Payment Method vs Churn Rate

payment_churn = df.groupby("PaymentMethod")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
).reset_index(name="ChurnRate")

print("\n--- PAYMENT METHOD VS CHURN RATE ---")
print(payment_churn)

# Visualization
fig5 = px.bar(
    payment_churn,
    x="PaymentMethod",
    y="ChurnRate",
    color="PaymentMethod",
    title="Churn Rate by Payment Method",
    text_auto=".2f"
)

fig5.show()

# Internet Service vs Churn Rate

internet_churn = df.groupby("InternetService")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
).reset_index(name="ChurnRate")

print("\n--- INTERNET SERVICE VS CHURN RATE ---")
print(internet_churn)

# Visualization
fig6 = px.bar(
    internet_churn,
    x="InternetService",
    y="ChurnRate",
    color="InternetService",
    title="Churn Rate by Internet Service",
    text_auto=".2f"
)

fig6.show()