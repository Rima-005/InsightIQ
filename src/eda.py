
import pandas as pd
import plotly.express as px


def explore_dataset(df):
    """Display basic dataset information."""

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

    print("\n--- DUPLICATE ROWS ---")
    print("Duplicates:", df.duplicated().sum())


def numerical_analysis(df):
    """Analyse numerical columns and their relationship with churn."""

    print("\n--- NUMERICAL DATA ANALYSIS ---")

    print(df[[
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]].describe())

    print("\n--- CHURN VS MONTHLY CHARGES ---")
    print(df.groupby("Churn")["MonthlyCharges"].mean())

    print("\n--- CHURN VS TENURE ---")
    print(df.groupby("Churn")["tenure"].mean())


def visualize_basic_eda(df):
    """Create basic EDA visualizations."""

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


def contract_churn_analysis(df):
    """Analyse churn rate by contract type."""

    contract_churn = df.groupby("Contract")["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    ).reset_index(name="ChurnRate")

    print("\n--- CONTRACT TYPE VS CHURN RATE ---")
    print(contract_churn)

    return contract_churn

def create_customer_segments(df):
    """Create tenure and monthly charge groups."""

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

    df["MonthlyChargeGroup"] = pd.qcut(
        df["MonthlyCharges"],
        q=3,
        labels=["Low", "Medium", "High"]
    )

    return df


def tenure_analysis(df):
    """Analyse churn across tenure groups."""

    tenure_summary = df.groupby(
        "TenureGroup",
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

    print("\n--- DETAILED TENURE ANALYSIS ---")
    print(tenure_summary.round(2))

    fig = px.bar(
        tenure_summary,
        x="TenureGroup",
        y="ChurnRate",
        title="Churn Rate by Tenure Group",
        text_auto=".2f"
    )

    fig.show()

    return tenure_summary


def tenure_charge_analysis(df):
    """Analyse churn by tenure and monthly charge segments."""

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

    print("\n--- TENURE + MONTHLY CHARGES ---")
    print(combined_analysis.round(2))

    heatmap_data = combined_analysis.pivot(
        index="TenureGroup",
        columns="MonthlyChargeGroup",
        values="ChurnRate"
    )

    fig = px.imshow(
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

    fig.show()

    print("\n--- CUSTOMER COUNTS ---")
    print(
        combined_analysis.pivot(
            index="TenureGroup",
            columns="MonthlyChargeGroup",
            values="TotalCustomers"
        )
    )

    print("\n--- CHURNED CUSTOMER COUNTS ---")
    print(
        combined_analysis.pivot(
            index="TenureGroup",
            columns="MonthlyChargeGroup",
            values="ChurnedCustomers"
        )
    )

    return combined_analysis


def revenue_risk_analysis(df):
    """Analyse monthly charges associated with churned customers."""

    churned_df = df[df["Churn"] == "Yes"]

    revenue_risk = churned_df.groupby(
        ["TenureGroup", "MonthlyChargeGroup"],
        observed=True
    ).agg(
        ChurnedCustomers=("customerID", "count"),
        MonthlyChargesAtRisk=("MonthlyCharges", "sum"),
        AverageMonthlyCharge=("MonthlyCharges", "mean")
    ).reset_index()

    print("\n--- MONTHLY CHARGES ASSOCIATED WITH CHURN ---")
    print(revenue_risk.round(2))

    risk_heatmap = revenue_risk.pivot(
        index="TenureGroup",
        columns="MonthlyChargeGroup",
        values="MonthlyChargesAtRisk"
    )

    fig = px.imshow(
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

    fig.show()

    return revenue_risk
