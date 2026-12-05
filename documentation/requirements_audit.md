# Final requirement-by-requirement audit

| Requirement | Evidence | Status |
|---|---|---|
| F1 relational foundation | `sql/credit_risk_platform.sql`, `sql/load_data.sql`; PK/FK/check constraints and indexes | Implemented; PostgreSQL execution depends on a local PostgreSQL service |
| F2 ten analytical queries | Sections 7.1–7.10 in the supplied SQL | Implemented |
| F3 four classifiers | `src/train.py` and `reports/model_metrics.json` | Implemented and run |
| F4 probability to score and bands | `src/risk_score.py`, scored outputs | Implemented |
| F5 dashboard | `dashboard/app.py` | Redesigned with executive, portfolio, risk, customer, model, explainability, and individual-assessment sections; source checks passed, interactive rendering requires manual launch |
| F6 importance, SHAP, model card | `models/feature_importance.csv`, `models/shap_summary.csv`, `models/model_card.md` | Implemented and generated |
| Four executable notebooks | `notebooks/01_eda.ipynb` through `04_risk_scoring.ipynb` | Implemented |
| Data quality reports | `src/data_quality.py`, `reports/data_quality_report.json` | Implemented |
| Leakage prevention | Decision-time cutoff logic in `src/features.py` | Implemented; bureau snapshot limitation documented |
| Temporal validation | Application-date cutoffs and `reports/temporal_validation_results.csv` | Implemented with chronological 80/20 diagnostic; source lacks historical bureau snapshots |
| Automated tests | `tests/test_platform.py` | Six test functions pass through direct harness; pytest command unavailable because pytest is not installed |

## Known limitations

The supplied bureau data has one snapshot on 2024-06-30, after every application date. Safe modelling therefore excludes bureau values rather than leaking them. PostgreSQL was not available in the execution environment, so database loading was not claimed as tested. Streamlit is implemented but was not runtime-tested in this sandbox because socket binding is restricted; launch it manually outside the sandbox.
