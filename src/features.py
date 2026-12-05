from pathlib import Path
import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "age", "dependents", "years_at_residence", "annual_income", "tenure_years",
    "credit_score", "num_open_accounts", "num_credit_inquiries_6m",
    "credit_utilization_ratio", "num_late_payments_30d", "num_late_payments_90d",
    "num_defaults_prior", "bankruptcies", "total_credit_limit", "total_outstanding_debt",
    "oldest_account_age_months", "debt_to_limit", "requested_amount", "loan_term_months",
    "interest_rate", "applicant_monthly_income", "existing_emi", "debt_to_income_ratio",
    "collateral_flag", "loan_to_income", "total_inflow", "total_outflow", "net_cash_flow",
    "emi_outflow", "avg_balance", "txn_count", "inflow_to_outflow_ratio", "credit_data_available",
]
CATEGORICAL_FEATURES = ["employment_type", "education", "residence_type", "loan_type", "loan_purpose", "state"]
LEAKAGE_COLUMNS = {"approval_status", "approved_amount", "decision_date", "disbursed_flag", "loan_default", "email", "phone", "first_name", "last_name"}

def build_feature_table(data_dir="datasets", include_unobserved=False):
    root = Path(data_dir)
    customers = pd.read_csv(root / "customers.csv", parse_dates=["date_of_birth", "customer_since"])
    credit = pd.read_csv(root / "credit_history.csv", parse_dates=["as_of_date"])
    loans = pd.read_csv(root / "loan_applications.csv", parse_dates=["application_date", "decision_date"])
    tx = pd.read_csv(root / "transactions.csv", parse_dates=["transaction_date"])
    # Aggregate transactions only through the application date; no future behavioural data is used.
    base = loans[["application_id", "customer_id", "application_date"]].merge(tx, on="customer_id", how="left")
    base = base[base["transaction_date"].isna() | (base["transaction_date"] <= base["application_date"])]
    base["inflow"] = np.where(base["transaction_type"].eq("Credit"), base["amount"], 0)
    base["outflow"] = np.where(base["transaction_type"].eq("Debit"), base["amount"], 0)
    base["emi"] = np.where(base["category"].eq("EMI"), base["amount"], 0)
    txagg = base.groupby("application_id", as_index=False).agg(
        total_inflow=("inflow", "sum"), total_outflow=("outflow", "sum"), emi_outflow=("emi", "sum"),
        avg_balance=("balance_after", "mean"), txn_count=("transaction_id", "count"))
    txagg["net_cash_flow"] = txagg["total_inflow"] - txagg["total_outflow"]
    txagg["inflow_to_outflow_ratio"] = txagg["total_inflow"] / txagg["total_outflow"].replace(0, np.nan)
    # The supplied bureau snapshot is future-dated relative to all applications. The conditional merge
    # intentionally yields missing bureau values rather than leaking the 2024-06-30 snapshot backwards.
    valid_credit = credit[["customer_id", "as_of_date"] + [c for c in credit.columns if c not in {"customer_id", "as_of_date", "credit_id"}]]
    out = loans.merge(customers.drop(columns=["email", "phone", "first_name", "last_name"]), on="customer_id", how="left", suffixes=("", "_customer"))
    out = out.merge(valid_credit, on="customer_id", how="left", suffixes=("", "_credit"))
    out.loc[out["as_of_date"].notna() & (out["as_of_date"] > out["application_date"]), [c for c in valid_credit.columns if c != "customer_id"]] = np.nan
    out = out.merge(txagg, on="application_id", how="left")
    out["tenure_years"] = (out["application_date"] - out["customer_since"]).dt.days.clip(lower=0) / 365.25
    out["debt_to_limit"] = out["total_outstanding_debt"] / out["total_credit_limit"].replace(0, np.nan)
    out["loan_to_income"] = out["requested_amount"] / out["annual_income"].replace(0, np.nan)
    out["credit_data_available"] = out["as_of_date"].notna().astype(int)
    out = out.replace([np.inf, -np.inf], np.nan)
    if not include_unobserved:
        out = out[out["loan_default"].notna()].copy()
    return out.reset_index(drop=True)

def model_matrix(df):
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

def available_numeric_features(df):
    """Return numeric predictors with at least one observed value in the training population."""
    return [c for c in NUMERIC_FEATURES if c in df.columns and df[c].notna().any()]
