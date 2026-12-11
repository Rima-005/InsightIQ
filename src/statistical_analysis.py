import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency


def analyze_tenure_churn(df):
    """Test association between tenure group and customer churn."""

    contingency_table = pd.crosstab(
        df["TenureGroup"],
        df["Churn"]
    )

    print("\n--- CONTINGENCY TABLE ---")
    print(contingency_table)

    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    print("\n--- CHI-SQUARE TEST RESULTS ---")
    print("Chi-Square Statistic:", chi2)
    print("P-value:", p_value)
    print("Degrees of Freedom:", dof)

    alpha = 0.05

    if p_value < alpha:
        print("Result: Reject the Null Hypothesis")
        print("There is a statistically significant association.")
    else:
        print("Result: Fail to Reject the Null Hypothesis")
        print("There is not enough evidence of an association.")

    # Calculate Cramer's V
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

    print(
        "Minimum expected frequency:",
        expected.min()
    )

    return {
        "chi2": chi2,
        "p_value": p_value,
        "degrees_of_freedom": dof,
        "cramers_v": cramers_v,
        "minimum_expected_frequency": expected.min()
    }
