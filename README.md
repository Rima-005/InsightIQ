# InsightIQ – Customer Analytics & Churn Prediction Platform

## 1. About the Project

InsightIQ is a customer analytics and churn prediction project designed to analyse customer behaviour and identify patterns associated with customer churn.

Customer churn refers to customers discontinuing a company's services.

The goal of this project is to understand why customers may leave a company and use data analytics and machine learning to help businesses improve customer retention.

## 2. Project Objectives

- Analyse customer behaviour and patterns.
- Identify factors associated with customer churn.
- Perform Exploratory Data Analysis (EDA).
- Create interactive data visualizations.
- Build a machine learning model to predict customer churn.
- Provide useful business insights.

## 3. Technologies Used

- Python
- Pandas
- Plotly
- Git and GitHub

*More technologies will be added as the project develops.*

## 4. Dataset

This project uses the IBM Telco Customer Churn dataset.

Dataset Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Dataset Overview:
- Total records: 7,043
- Total columns: 21
- Contains customer demographics, services, contract details and billing information.

## 5. Exploratory Data Analysis (EDA)

The following analyses have been performed:

1. Customer Churn Distribution
2. Monthly Charges vs Customer Churn
3. Customer Tenure vs Churn
4. Contract Type vs Churn Rate
5. Payment Method vs Churn Rate
6. Internet Service vs Churn Rate

## 6. Key Insights

- Overall customer churn rate is approximately 26.54%.
- Customers who churned had higher average monthly charges ($74.44) compared with customers who stayed ($61.27).
- Customers who churned had lower average tenure (17.98 months) compared with customers who stayed (37.57 months).
- Month-to-month contract customers had the highest churn rate (42.71%).
- Electronic check users had the highest churn rate (45.29%).
- Fiber optic customers had a churn rate of 41.89%.

*These observations represent associations in the dataset and do not establish cause and effect.*

## 7. Current Project Status

### Completed
- Project environment setup
- Dataset loading using Pandas
- Initial data exploration
- Data type investigation and cleaning
- Exploratory Data Analysis
- Interactive visualizations using Plotly

### Upcoming
- Advanced customer behaviour analysis
- SQL-based data analysis
- Machine learning model development
- Churn prediction
- Model evaluation
- Model explainability using SHAP
- Interactive dashboard using Streamlit

## 8. Project Structure

```text
InsightIQ/
│
├── data/
│   └── Dataset CSV (download separately)
│
├── day1.py
├── README.md
└── .gitignore
```

## 9. Future Scope

The project will be expanded into an interactive customer analytics platform that can estimate customer churn risk, explain model predictions and provide useful business insights.

## 10. Author

Developed as a hands-on Data Analytics and Machine Learning project.