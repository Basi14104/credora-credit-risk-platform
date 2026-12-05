-- Run after the DDL in credit_risk_platform.sql with psql from the repository root.
\copy customers FROM 'datasets/customers.csv' CSV HEADER
\copy credit_history FROM 'datasets/credit_history.csv' CSV HEADER
\copy loan_applications FROM 'datasets/loan_applications.csv' CSV HEADER
\copy transactions FROM 'datasets/transactions.csv' CSV HEADER

-- Optional scored output table. Populate from models/scored_customers.csv after training.
CREATE TABLE IF NOT EXISTS scored_customers (
    customer_id VARCHAR(12) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    default_probability NUMERIC(8,6) NOT NULL CHECK (default_probability BETWEEN 0 AND 1),
    risk_score SMALLINT NOT NULL CHECK (risk_score BETWEEN 0 AND 100),
    risk_category VARCHAR(12) NOT NULL CHECK (risk_category IN ('Low Risk','Medium Risk','High Risk'))
);
