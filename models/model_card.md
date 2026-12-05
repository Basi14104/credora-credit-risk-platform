# Credora default-risk model card

## Intended use
Decision support for underwriting and portfolio monitoring. The model estimates observed loan-default probability; it does not make an automated approval decision.

## Training data and target
The target is `loan_default` on the 3,403 disbursed applications with observed outcomes. Contact fields and post-decision fields are excluded.

## Leakage and temporal controls
The feature pipeline includes transactions only when `transaction_date <= application_date` and bureau data only when `as_of_date <= application_date`. The supplied bureau snapshot is 2024-06-30 and all applications end 2024-06-29, so bureau features are unavailable by this safe rule. This limitation must be resolved with historical bureau snapshots before production use.

## Evaluation
An 80/20 stratified split is used for final test evaluation. Five-fold stratified cross-validation is run on the training partition for model comparison and champion selection; the held-out test set is not used for selection. Metrics are generated in `reports/model_metrics.json`; no metrics are hard-coded here.

## Explainability
`models/feature_importance.csv` contains ranked global importance for the selected champion. Per-prediction score and category are in `models/scored_applications.csv`. SHAP explanations are generated when the optional SHAP dependency is available by the explainability notebook.

The fitted model input list is stored in `models/default_model.joblib`. The 12 bureau-derived fields are explicitly listed as unavailable and excluded because their snapshot is future-dated. The dashboard's individual assessment view uses local linear contributions for the selected Logistic Regression champion; these are associations, not causal explanations.

## Limitations and risks
- The observed population is historical and may not represent future applicants.
- The required application-level stratified split has 294 customers appearing in both partitions; this is reported in `reports/model_metrics.json`. A customer-grouped holdout is recommended before production use.
- No fairness or regulatory certification is claimed.
- The fixed bureau snapshot cannot support safe historical bureau features.
- Dashboard output excludes names, email, phone, and other direct contact fields.
- Thresholds are business defaults (0.5 for classification and 0/33/66/100 risk bands), not a calibrated lending policy.
- Customer-level scores cover customers with at least one application; `models/customer_score_coverage.csv` identifies the remaining customers with no scoreable application rather than fabricating an application.
