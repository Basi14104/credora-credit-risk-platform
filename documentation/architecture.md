# Credora platform architecture

```text
datasets/*.csv
    ├── src/data_quality.py ── reports/data_quality_report.json
    ├── src/features.py ───── application-grain, decision-time-safe feature table
    └── sql/credit_risk_platform.sql + sql/load_data.sql ── PostgreSQL foundation
                                      │
                                      ▼
                              src/train.py
                    ┌───────────────┴────────────────┐
                    ▼                                ▼
             models/default_model.joblib      reports/model_metrics.json
                    │                                │
                    ├── scored_applications.csv    ├── ROC/PR/confusion plots
                    ├── scored_customers.csv       └── CV/temporal CSVs
                    ├── customer_score_coverage.csv
                    └── feature_importance.csv + shap_summary.csv
                                      │
                                      ▼
                              dashboard/app.py
```

## Grain and leakage controls

`customers` and `credit_history` are one row per customer. `loan_applications` is one row per application, so repeated `customer_id` values are expected. Transactions are aggregated to `application_id` only after filtering `transaction_date <= application_date`. Bureau values are joined only when `as_of_date <= application_date`; the supplied 2024-06-30 snapshot is therefore excluded for all historical applications ending 2024-06-29.

The supervised population is disbursed applications with non-null `loan_default`. Post-decision columns and direct contact fields are excluded from predictors. Preprocessing is contained in each scikit-learn pipeline and fitted inside training/CV folds.

## Serving surfaces

- PostgreSQL: governed relational schema and analytical SQL.
- Python artifacts: reproducible model, scores, metrics, feature importance, SHAP summary.
- Streamlit: tabs for executive overview, portfolio, risk, customer, model, explainability, and individual assessment.
