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


# --- TENURE GROUP ANALYSIS ---

# Divide customers into tenure groups
bins = [0, 12, 24, 36, 48, 72]

labels = [
    "0-12 Months",
    "13-24 Months",
    "25-36 Months",
    "37-48 Months",
    "49-72 Months"
]

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# Calculate churn rate for each group
tenure_churn = df.groupby(
    "TenureGroup",
    observed=False
)["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
).reset_index(name="ChurnRate")

print("\n--- TENURE GROUP VS CHURN RATE ---")
print(tenure_churn)


# --- TENURE GROUP CUSTOMER COUNTS ---

tenure_summary = df.groupby(
    "TenureGroup",
    observed=False
).agg(
    TotalCustomers=("Churn", "size"),
    ChurnedCustomers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    ),
    ChurnRate=(
        "Churn",
        lambda x: (x == "Yes").mean() * 100
    )
).reset_index()

print("\n--- DETAILED TENURE ANALYSIS ---")
print(tenure_summary.round(2))


# --- TENURE + MONTHLY CHARGES ANALYSIS ---

# Divide monthly charges into 3 equal-sized groups
df["MonthlyChargeGroup"] = pd.qcut(
    df["MonthlyCharges"],
    q=3,
    labels=["Low", "Medium", "High"]
)

# Analyse both variables together
combined_analysis = df.groupby(
    ["TenureGroup", "MonthlyChargeGroup"],
    observed=True
).agg(
    TotalCustomers=("Churn", "size"),
    ChurnedCustomers=(
        "Churn",
        lambda x: (x == "Yes").sum()
    ),
    ChurnRate=(
        "Churn",
        lambda x: (x == "Yes").mean() * 100
    )
).reset_index()

print("\n--- TENURE + MONTHLY CHARGES ANALYSIS ---")
print(combined_analysis.round(2))

# Pivot table for heatmap
heatmap_data = combined_analysis.pivot(
    index="TenureGroup",
    columns="MonthlyChargeGroup",
    values="ChurnRate"
)

fig8 = px.imshow(
    heatmap_data,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="RdYlGn_r",
    title="Churn Rate: Tenure vs Monthly Charges",
    labels={
        "x": "Monthly Charge Group",
        "y": "Tenure Group",
        "color": "Churn Rate (%)"
    }
)

fig8.show()

# --- CUSTOMER COUNTS IN EACH SEGMENT ---

print("\n--- CUSTOMER COUNTS IN EACH SEGMENT ---")

customer_count_table = combined_analysis.pivot(
    index="TenureGroup",
    columns="MonthlyChargeGroup",
    values="TotalCustomers"
)

print(customer_count_table)

# --- CHURNED CUSTOMERS BY SEGMENT ---

churn_count_table = combined_analysis.pivot(
    index="TenureGroup",
    columns="MonthlyChargeGroup",
    values="ChurnedCustomers"
)

print("\n--- CHURNED CUSTOMERS BY SEGMENT ---")
print(churn_count_table)

# --- MONTHLY CHARGES ASSOCIATED WITH CHURNED CUSTOMERS ---

churned_df = df[df["Churn"] == "Yes"]

revenue_risk = churned_df.groupby(
    ["TenureGroup", "MonthlyChargeGroup"],
    observed=True
).agg(
    ChurnedCustomers=("customerID", "count"),
    MonthlyChargesAtRisk=("MonthlyCharges", "sum"),
    AverageMonthlyCharge=("MonthlyCharges", "mean")
).reset_index()

print("\n--- MONTHLY CHARGES AT RISK ---")
print(revenue_risk.round(2))

# --- MONTHLY CHARGES AT RISK HEATMAP ---

risk_heatmap = revenue_risk.pivot(
    index="TenureGroup",
    columns="MonthlyChargeGroup",
    values="MonthlyChargesAtRisk"
)

fig9 = px.imshow(
    risk_heatmap,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="Reds",
    title="Monthly Charges Associated with Churn by Segment",
    labels={
        "x": "Monthly Charge Group",
        "y": "Tenure Group",
        "color": "Monthly Charges"
    }
)

fig9.show()

# --- CHI-SQUARE TEST: TENURE VS CHURN ---

from scipy.stats import chi2_contingency

# Create a contingency table
contingency_table = pd.crosstab(
    df["TenureGroup"],
    df["Churn"]
)

print("\n--- CONTINGENCY TABLE ---")
print(contingency_table)

# Perform Chi-Square test
chi2, p_value, dof, expected = chi2_contingency(
    contingency_table
)

print("\n--- CHI-SQUARE TEST RESULTS ---")
print("Chi-Square Statistic:", chi2)
print("P-value:", p_value)
print("Degrees of Freedom:", dof)

# Interpret the result
alpha = 0.05

if p_value < alpha:
    print("Result: Reject the Null Hypothesis")
    print("There is a statistically significant association.")
else:
    print("Result: Fail to Reject the Null Hypothesis")
    print("There is not enough evidence of an association.")

# --- CRAMER'S V: ASSOCIATION STRENGTH ---

import numpy as np

n = contingency_table.to_numpy().sum()

min_dimension = min(
    contingency_table.shape[0] - 1,
    contingency_table.shape[1] - 1
)

cramers_v = np.sqrt(
    chi2 / (n * min_dimension)
)

print("\n--- CRAMER'S V RESULT ---")
print("Cramer's V:", cramers_v)

# Check expected frequency assumption
print(
    "Minimum expected frequency:",
    expected.min()
)
