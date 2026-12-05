# Data dictionary

The raw sources are preserved under `datasets/` and are joined by `customer_id`.

| Table | Grain | Key fields | Purpose |
|---|---|---|---|
| customers | one row/customer | `customer_id` | demographic, income, geography and relationship attributes |
| credit_history | one bureau snapshot/customer | `credit_id`, `customer_id` | bureau score, utilization, late payments and prior defaults |
| loan_applications | one row/application | `application_id`, `customer_id` | application attributes and observed `loan_default` target |
| transactions | one row/transaction | `transaction_id`, `customer_id` | cash-flow behaviour aggregated to application grain |

`email`, `phone`, `first_name`, and `last_name` are never modelling features and are not shown in the dashboard. `approval_status`, `approved_amount`, `decision_date`, `disbursed_flag`, and `loan_default` are excluded from predictors; the target is used only for observed disbursed outcomes.

## Missingness and grain decisions

The 4,270 application nulls are legitimate: 4,097 `loan_default` nulls correspond exactly to non-disbursed applications, and 173 `decision_date` nulls correspond exactly to `Under Review` applications. Repeated customer IDs are expected because applications and transactions are one-to-many child tables. No records or labels are manufactured or removed. Numeric missing values are imputed inside the training pipeline only; the twelve bureau-derived fields are completely unavailable at decision time and are excluded from the model input list.
