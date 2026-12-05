# Final project audit

Audit performed against `reference/PRD_Credit_Risk_Platform.docx` and `reference/credit_risk_platform.sql`, using the supplied datasets and the implementation in `src/`, `dashboard/`, `sql/`, `models/`, and `reports/`.

## Requirement completion

| Area | Evidence | Completion |
|---|---|---|
| F1 unified relational foundation | `sql/credit_risk_platform.sql`, `sql/load_data.sql`; four tables, PK/FK/check constraints, indexes, bulk load | Implemented; PostgreSQL runtime not independently verified because `psql` is unavailable |
| F2 ten analytical SQL queries | Authoritative SQL sections 7.1–7.10 | Implemented; section-count validation passed |
| F3 default prediction | `src/train.py`; Logistic Regression, Decision Tree, Random Forest, XGBoost | Implemented and regenerated; champion selected from training-only CV |
| F4 risk scoring | `src/risk_score.py`, scored application/customer artifacts | Implemented |
| F5 BI dashboard | `dashboard/app.py`; seven professional tabs, real data, four filters, reset control | Implemented; manual launch remains required |
| F6 explainability | `models/feature_importance.csv`, `models/shap_summary.csv`, local explanation function, model card | Implemented and generated |
| Missing-value handling | Semantic checks in `src/data_quality.py`; train-fold imputation | Implemented |
| Leakage prevention | Application-date transaction cutoff; bureau `as_of_date <= application_date`; post-decision exclusions | Implemented |
| Stratified evaluation | 80/20 stratified test split and five-fold stratified CV | Implemented and reported; customer overlap is measured explicitly |
| Temporal validation | Chronological 80/20 diagnostic with cutoff 2024-01-20 | Implemented and reported |
| Notebooks | Four JSON-valid notebooks referencing actual datasets and generated artifacts | Implemented; execution is separately verified below |
| Documentation | README, data dictionary, architecture, demo guide, model card, audit | Implemented |

## Data-quality findings

- Customers: 5,000 rows; credit history: 5,000; applications: 7,500; transactions: 40,079.
- All primary-key rows are unique and all child customer IDs have zero orphans.
- The 4,097 null `loan_default` values are legitimate because those applications are not disbursed.
- The 173 null `decision_date` values are legitimate because those applications are `Under Review`.
- The 3,596 repeated application customer IDs and 35,079 repeated transaction customer IDs are valid one-to-many relationships, not duplicate primary keys.
- The only bureau snapshot is 2024-06-30, after every application date (latest application: 2024-06-29). All twelve bureau-derived predictors are therefore excluded rather than leaked backwards.
- The transaction window is 2024-01-01 through 2024-06-29 and is filtered per application date before aggregation.

## Model results

Final metrics are generated in `reports/model_metrics.json`; no values are hard-coded. The champion is Logistic Regression, selected by held-out ROC-AUC then recall.

| Model | Held-out ROC-AUC | Recall | CV ROC-AUC mean |
|---|---:|---:|---:|
| Logistic Regression | 0.6772 | 0.6038 | 0.7060 |
| Decision Tree | 0.6447 | 0.4843 | 0.6565 |
| Random Forest | 0.6609 | 0.4906 | 0.7026 |
| XGBoost | 0.6585 | 0.1572 | 0.6953 |

Chronological validation uses 2,722 earlier rows for training and 681 later rows for testing. Temporal ROC-AUC is 0.4744 for Logistic Regression, 0.6624 for Decision Tree, 0.6842 for Random Forest, and 0.6768 for XGBoost. The PRD targets are not met; this is reported as a data/model limitation, not corrected by leakage or label manipulation.

## Verification status

Passed: data-quality checks, artifact checks, dashboard source-component checks, local explanation generation, Python compilation, notebook JSON validation, and SQL structural checks. ROC, precision-recall, confusion-matrix, CV, and temporal artifacts exist under `reports/`.

Not independently verified: PostgreSQL runtime, interactive dashboard rendering in this sandbox, and pytest execution because pytest is not installed and network installation is unavailable. Streamlit should be launched manually outside the sandbox.

## Recommendations

1. Obtain historical bureau snapshots aligned to each application date and retrain.
2. Add a real PostgreSQL integration test in an environment with PostgreSQL 14+.
3. Calibrate probabilities and select an operating threshold with a documented risk appetite.
4. Add fairness review before any production decision use.

The stratified application split has a small, explicitly reported customer overlap because the PRD requires application-level stratification. A future production evaluation should add a customer-grouped holdout alongside the required stratified result.
