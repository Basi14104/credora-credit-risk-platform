import json
import os
import subprocess
import sys
from pathlib import Path
import pandas as pd
from src.data_quality import validate_datasets
from src.features import build_feature_table, LEAKAGE_COLUMNS, model_matrix
from src.risk_score import add_risk_score
from src.dashboard_utils import prepare_temporal_validation

def test_data_quality_passes():
    report = validate_datasets("datasets")
    assert report["status"] == "PASS"
    assert all(v["orphan_customer_ids"] == 0 for v in report["referential_integrity"].values())

def test_feature_table_is_application_grain_and_excludes_leakage():
    df = build_feature_table("datasets")
    assert df.application_id.is_unique
    assert not (set(LEAKAGE_COLUMNS) - {"loan_default"}) & set(model_matrix(df).columns)
    assert df.loan_default.notna().all()

def test_score_bands_are_bounded():
    out = add_risk_score(pd.DataFrame({"default_probability": [0, .33, .34, .66, .67, 1]}))
    assert out.risk_score.tolist() == [0, 33, 34, 66, 67, 100]
    assert out.risk_category.tolist() == ["Low Risk", "Low Risk", "Medium Risk", "Medium Risk", "High Risk", "High Risk"]

def test_sql_contains_ten_analytical_queries():
    text = Path("reference/credit_risk_platform.sql").read_text()
    assert sum(1 for i in range(1, 11) if f"7.{i}" in text) == 10

def test_dashboard_declares_required_components_and_filters():
    text = Path("dashboard/app.py").read_text()
    for label in ["Executive Overview", "Portfolio Analytics", "Credit Risk Intelligence", "Customer Intelligence", "Model Performance", "Explainable AI", "Individual Assessment", "Approval versus rejection trend", "Monthly application volume", "Risk distribution", "Geographic distribution", "High-risk application watchlist"]:
        assert label in text
    for label in ["Loan type", "Region / state", "Risk category", "Application month"]:
        assert label in text

def test_generated_artifacts_are_consistent():
    metrics = json.loads(Path("reports/model_metrics.json").read_text())
    assert set(metrics["metrics"]) == {"logistic_regression", "decision_tree", "random_forest", "xgboost"}
    assert metrics["temporal_validation"]["test_rows"] > 0
    assert Path("reports/roc_curves.png").exists()
    assert Path("reports/precision_recall_curves.png").exists()
    assert Path("reports/confusion_matrices.png").exists()
    assert Path("models/shap_summary.csv").exists()
    assert Path("models/customer_score_coverage.csv").exists()

def test_temporal_validation_formats_only_numeric_roc_auc():
    metrics = {"temporal_validation": {"metrics": {
        "logistic_regression": {"roc_auc": "0.474369", "recall": 0.512658, "f1": 0.304511},
        "invalid_row": {"roc_auc": "not-a-number", "recall": 0.1, "f1": 0.2},
    }}}
    temporal = prepare_temporal_validation(metrics)
    assert pd.api.types.is_string_dtype(temporal["model"])
    assert pd.api.types.is_numeric_dtype(temporal["roc_auc"])
    assert temporal["model"].tolist() == ["logistic_regression"]
    rendered = temporal.style.format({"roc_auc": "{:.3f}"}).to_html()
    assert "0.474" in rendered

def test_temporal_validation_empty_or_missing_data_is_safe():
    assert prepare_temporal_validation({}).empty
    assert prepare_temporal_validation({"temporal_validation": {"metrics": {"model": {"roc_auc": "bad"}}}}).empty

def test_dashboard_imports_src_from_any_working_directory():
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", "import runpy; runpy.run_path(r'%s', run_name='__main__')" % (project_root / "dashboard/app.py")],
        cwd=os.path.abspath(os.sep),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
