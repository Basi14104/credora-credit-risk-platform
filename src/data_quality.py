from pathlib import Path
import json
import pandas as pd

DATASETS = ("customers", "credit_history", "loan_applications", "transactions")

def validate_datasets(data_dir="datasets"):
    root = Path(data_dir)
    frames = {name: pd.read_csv(root / f"{name}.csv") for name in DATASETS}
    report = {"datasets": {}, "referential_integrity": {}, "status": "PASS", "warnings": [], "decisions": []}
    for name, df in frames.items():
        report["datasets"][name] = {
            "rows": int(len(df)), "columns": int(len(df.columns)),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_values": int(df.isna().sum().sum()),
        }
    ids = set(frames["customers"]["customer_id"])
    for name in ("credit_history", "loan_applications", "transactions"):
        orphan = int((~frames[name]["customer_id"].isin(ids)).sum())
        report["referential_integrity"][name] = {"orphan_customer_ids": orphan}
        report["datasets"][name]["duplicate_customer_ids"] = int(frames[name]["customer_id"].duplicated().sum())
        if orphan:
            report["status"] = "FAIL"
    la, ch, tx = frames["loan_applications"], frames["credit_history"], frames["transactions"]
    checks = {
        "customers_unique": frames["customers"]["customer_id"].is_unique,
        "credit_customer_unique": ch["customer_id"].is_unique,
        "loan_target_matches_disbursed": bool((la["loan_default"].notna() == la["disbursed_flag"].eq(1)).all()),
        "credit_score_range": bool(ch["credit_score"].between(300, 900).all()),
        "utilization_range": bool(ch["credit_utilization_ratio"].between(0, 1).all()),
        "decision_after_application": bool((pd.to_datetime(la["decision_date"]).fillna(pd.to_datetime(la["application_date"])) >= pd.to_datetime(la["application_date"])).all()),
    }
    report["checks"] = {k: bool(v) for k, v in checks.items()}
    if not all(checks.values()) or any(v["duplicate_rows"] for v in report["datasets"].values()):
        report["status"] = "FAIL"
    report["missingness_interpretation"] = {
        "loan_applications_missing_values": int(la.isna().sum().sum()),
        "loan_default_null_rows": int(la.loan_default.isna().sum()),
        "loan_default_null_is_legitimate": bool((la.loan_default.isna() == la.disbursed_flag.eq(0)).all()),
        "decision_date_null_rows": int(la.decision_date.isna().sum()),
        "decision_date_null_is_legitimate": bool((la.decision_date.isna() == la.approval_status.eq("Under Review")).all()),
    }
    report["grain_and_coverage"] = {
        "customers": "one row per customer",
        "credit_history": "one row per customer; one snapshot date",
        "loan_applications": "one row per application; repeated customer_id is expected one-to-many grain",
        "transactions": "many rows per customer; aggregated to application_id after transaction_date cutoff",
        "application_date_min": str(pd.to_datetime(la.application_date).min().date()),
        "application_date_max": str(pd.to_datetime(la.application_date).max().date()),
        "bureau_snapshot_dates": sorted(pd.to_datetime(ch.as_of_date).dt.strftime("%Y-%m-%d").unique().tolist()),
        "bureau_snapshot_safe_for_application_rows": int((pd.to_datetime(ch.as_of_date).max() <= pd.to_datetime(la.application_date).min())),
        "transactions_date_min": str(pd.to_datetime(tx.transaction_date).min().date()),
        "transactions_date_max": str(pd.to_datetime(tx.transaction_date).max().date()),
    }
    if report["missingness_interpretation"]["loan_default_null_is_legitimate"]:
        report["decisions"].append("loan_default is null for non-disbursed applications by design; these rows are retained and excluded only from supervised target training.")
    if report["missingness_interpretation"]["decision_date_null_is_legitimate"]:
        report["decisions"].append("decision_date is null for Under Review applications by design; these rows are retained.")
    if pd.to_datetime(ch.as_of_date).min() > pd.to_datetime(la.application_date).max():
        report["warnings"].append("The bureau snapshot is after every application date; bureau fields are unavailable under the temporal leakage safeguard.")
    report["warnings"].append("Repeated customer_id values in loan_applications and transactions are expected one-to-many relationships, not duplicate primary keys.")
    return report

if __name__ == "__main__":
    out = validate_datasets()
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_quality_report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
