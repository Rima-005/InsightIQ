
from src.data_loader import load_data
from src.data_cleaning import clean_data

from src.eda import (
    explore_dataset,
    numerical_analysis,
    visualize_basic_eda,
    contract_churn_analysis,
    create_customer_segments,
    tenure_analysis,
    tenure_charge_analysis,
    revenue_risk_analysis
)

from src.statistical_analysis import analyze_tenure_churn


def main():

    # 1. Load dataset
    df = load_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    # 2. Clean dataset
    df = clean_data(df)

    # 3. Basic EDA
    explore_dataset(df)
    numerical_analysis(df)
    visualize_basic_eda(df)
    contract_churn_analysis(df)

    # 4. Create customer segments
    df = create_customer_segments(df)

    # 5. Advanced EDA
    tenure_analysis(df)
    tenure_charge_analysis(df)
    revenue_risk_analysis(df)

    # 6. Statistical analysis
    results = analyze_tenure_churn(df)

    print("\n--- FINAL STATISTICAL RESULTS ---")
    print(results)


if __name__ == "__main__":
    main()
