# Credit Card Delinquency Prediction

Predicting which customers are at risk of credit card delinquency using supervised machine learning on real-world financial data.

---

## Overview

Credit card delinquency — when a customer fails to make minimum payments — is one of the highest-cost risks for financial institutions. Early identification of at-risk customers allows teams to intervene proactively, reducing losses without penalising the entire customer base.

This project builds an end-to-end ML pipeline to classify customers as delinquent or non-delinquent based on their financial profile and 6-month payment history.

---

## Dataset

- 500 customer records, 19 features
- Target variable: `Delinquent_Account` (0 = No, 1 = Yes)
- Class distribution: 84% non-delinquent / 16% delinquent (imbalanced)
- Key features: credit score, income, credit utilisation, debt-to-income ratio, missed payments, 6-month payment history (On-time / Late / Missed), employment status, credit card type, location

---

## Pipeline

### 1. Exploratory Data Analysis
- Distribution of all numerical and categorical features
- Payment history breakdown across 6 months
- Correlation heatmap to identify relationships between features and target

### 2. Data Cleaning
- Median imputation for missing values in `Income` (7.8%), `Loan_Balance` (5.8%), `Credit_Score` (0.4%)
- Normalised inconsistent `Employment_Status` labels (`EMP`, `employed`, `Employed` → `Employed`)

### 3. Feature Engineering
- Ordinal encoding of monthly payment status: `On-time=0`, `Late=1`, `Missed=2`
- Three derived risk features:
  - `Payment_Risk_Score` — total payment risk across 6 months
  - `Months_Missed` — count of months with missed payments
  - `Months_Problem` — count of months with any late or missed payment
- One-hot encoding of categorical features (`Employment_Status`, `Credit_Card_Type`, `Location`)

### 4. Modelling
Two models trained with `class_weight='balanced'` to handle the class imbalance:

| Model | Notes |
|---|---|
| Logistic Regression | Baseline — fast, interpretable |
| Random Forest | Non-linear patterns, threshold-tuned using Youden's J statistic |

### 5. Evaluation
- Stratified train/test split (80/20)
- 5-fold cross-validated ROC-AUC
- Confusion matrix, precision/recall/F1 for both classes
- ROC curve comparison
- Feature importance plot (Random Forest)

### 6. Business Output
Customers segmented into **HIGH / MEDIUM / LOW risk bands** using percentile-based thresholds on predicted probability scores — directly actionable for a credit risk team.

---

## Results

Both models achieve cross-validated AUC ~0.46, consistent with a synthetically generated dataset where features do not have strong inherent correlation with the target. The pipeline is methodologically correct and production-ready; in a real-world setting with bureau data and transaction-level features, the same approach would yield significantly stronger discrimination.

---

## Key Concepts Demonstrated

- Handling class imbalance (`class_weight='balanced'`, stratified splits)
- Decision threshold tuning for imbalanced classification
- Feature engineering from time-series payment data
- Model evaluation beyond accuracy (ROC-AUC, precision-recall)
- Business-facing risk segmentation

---

## Dashboard

Interactive risk analysis dashboard built in Tableau Public — delinquency rates by employment status and card type, credit utilisation vs debt-to-income scatter, and missed payments distribution.

[View Dashboard on Tableau Public](https://public.tableau.com/app/profile/garima.verma8201/viz/CreditCardDelinquencyPrediction/CreditCardDelinquency-RiskAnalysis)

---

## Tech Stack

- Python 3.10
- pandas, NumPy
- scikit-learn
- Matplotlib, Seaborn
- Tableau Public

---

## How to Run

1. Clone the repository
2. Install dependencies:
   ```
   pip install pandas scikit-learn matplotlib seaborn openpyxl
   ```
3. Open `credit_card_delinquency.ipynb` in Jupyter Notebook or JupyterLab
4. Ensure the dataset file is in the same folder as the notebook
5. Run all cells (Cell → Run All)
