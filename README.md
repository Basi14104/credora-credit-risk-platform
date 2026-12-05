# Credora Finance Credit Risk & Loan Approval Analytics Platform

An end-to-end, reproducible credit-risk analytics project built from the four supplied CSV datasets. It includes a PostgreSQL schema and ten analytical queries, decision-time-safe feature engineering, four classifiers, risk scoring, explainability, data-quality checks, notebooks, and a Streamlit dashboard.

## Objectives and key features

- Unify customer, bureau, application, and transaction data in a constrained relational foundation.
- Estimate loan-default probability using Logistic Regression, Decision Tree, Random Forest, and XGBoost.
- Convert probability to a 0–100 risk score with Low, Medium, and High bands.
- Surface portfolio approval, default, risk, geography, cash-flow, and watchlist analytics.
- Provide global feature importance, SHAP analysis, and individual prediction contributions.
- Preserve a reproducible workflow from raw CSVs to scored outputs and documented evaluation.

This is a decision-support project. It does not make automatic lending decisions or claim production deployment.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_quality
python -m src.train
python -m src.explain
pytest -q
streamlit run dashboard/app.py
```

The model pipeline writes `reports/model_metrics.json`, `reports/model_comparison.csv`, `reports/cross_validation_results.csv`, `reports/temporal_validation_results.csv`, ROC/PR/confusion-matrix PNGs, `models/default_model.joblib`, `models/scored_applications.csv`, `models/scored_customers.csv`, `models/customer_score_coverage.csv`, `models/feature_importance.csv`, and the SHAP summary. Direct customer contact fields are never used by the model or dashboard.

## Installation and environment setup

Python 3.10+ is recommended. The project was developed with a virtual environment and the dependencies in `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## PostgreSQL

Create a database, run `sql/credit_risk_platform.sql` for the schema/indexes/queries, then run `sql/load_data.sql` from the repository root with `psql`. The source SQL contains six representative seed rows per table followed by the bulk-load path; use either the seed rows for a smoke test or the CSV bulk-load path, not both in the same tables. After model training, load `models/scored_customers.csv` into the optional `scored_customers` table using `\copy` with matching columns.

The environment used for this delivery did not have `psql` or a PostgreSQL server, so PostgreSQL execution is documented but not claimed as tested.

## Model design

Only disbursed applications with non-null `loan_default` are used for supervised learning. The final test evaluation is an 80/20 stratified split. Model comparison uses five-fold stratified CV on the training partition; the test partition is not used for selection. The four models are Logistic Regression, Decision Tree, Random Forest, and XGBoost. The champion is selected by held-out ROC-AUC, then recall.

The feature pipeline includes transaction aggregates through each application date. It also enforces `credit_history.as_of_date <= application_date`. Because the supplied bureau snapshot is 2024-06-30 and applications end 2024-06-29, bureau features are unavailable under this safe rule. This is an explicit data limitation, not a fabricated historical feature. The champion is selected using training-only cross-validation ROC-AUC; the final test set is not used for model selection.

## Model evaluation summary

The observed training population contains 3,403 disbursed applications with a 23.42% default rate. Final metrics are generated in `reports/model_metrics.json`:

| Model | Held-out ROC-AUC | Recall | Five-fold CV ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.6772 | 0.6038 | 0.7060 |
| Decision Tree | 0.6447 | 0.4843 | 0.6565 |
| Random Forest | 0.6609 | 0.4906 | 0.7026 |
| XGBoost | 0.6585 | 0.1572 | 0.6953 |

The chronological diagnostic ROC-AUC values are 0.4744, 0.6624, 0.6842, and 0.6768 respectively. These results do not meet the PRD aspiration of 0.80 ROC-AUC; the limitation is reported honestly.

## Explainable AI

Global model importance is stored in `models/feature_importance.csv` and global SHAP importance in `models/shap_summary.csv`. The dashboard can show local Logistic Regression contributions for a selected application. These values describe model associations with estimated risk and must not be interpreted as causal effects.

## Screenshots

No screenshots are included in this repository. For the Internmo submission, capture these manually from `http://localhost:8501`:

1. Executive Overview with KPI cards and trends.
2. Portfolio Analytics with loan-type and geographic charts.
3. Credit Risk Intelligence with risk distribution and watchlist.
4. Model Performance with comparison and ROC/PR visuals.
5. Explainable AI or Individual Assessment with feature contributions.

## Dashboard

The Streamlit app is a dark navy fintech-style dashboard with tabs for Executive Overview, Portfolio Analytics, Credit Risk Intelligence, Customer Intelligence, Model Performance, Explainable AI, and Individual Assessment. It uses genuine project data and actual generated model outputs, with four compact sidebar filters and a reset control. Because the bureau snapshot is future-dated, the former empty credit-score trend is replaced by an explicit decision-time data-coverage view.

For a walkthrough, see `documentation/demo_guide.md`; the browser URL is `http://localhost:8501`.

## Project map

- `src/`: validation, features, training, scoring, and explainability
- `dashboard/app.py`: Streamlit BI dashboard
- `notebooks/`: EDA, feature engineering, modelling, and scoring workflows
- `sql/`: schema/load helpers; `reference/credit_risk_platform.sql` is the supplied authoritative SQL
- `models/`: generated model and explainability artifacts
- `reports/`: generated data-quality and model reports
- `documentation/`: data dictionary, architecture, demo guide, and final audit

See `documentation/FINAL_PROJECT_AUDIT.md`, `documentation/requirements_audit.md`, and `models/model_card.md` for the final audit, limitations, intended use, and explainability notes.

## Limitations and responsible use

- The supplied bureau snapshot is after every application date and is excluded from historical prediction.
- The application-level stratified split has 294 customers represented in both partitions; a customer-grouped holdout is recommended before production use.
- PostgreSQL runtime and interactive dashboard rendering must be verified in the user's local environment.
- No fairness certification, regulatory approval, API deployment, or production monitoring is claimed.
- Direct customer contact fields remain in the supplied synthetic/demo datasets but are excluded from modelling and dashboard output.

## Credits

The synthetic/demo project datasets were supplied by Internmo for this Credit Risk & Loan Approval Analytics project.
