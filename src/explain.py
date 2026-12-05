from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from .features import build_feature_table, model_matrix

def generate_shap(data_dir="datasets", model_path="models/default_model.joblib", output_path="models/shap_summary.csv", sample_size=500):
    import shap
    bundle = joblib.load(model_path)
    pipe = bundle["model"]
    df = build_feature_table(data_dir)
    X = model_matrix(df).sample(min(sample_size, len(df)), random_state=42)
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    transformed = prep.transform(X)
    names = prep.get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(transformed)
        if isinstance(values, list): values = values[-1]
    else:
        explainer = shap.LinearExplainer(model, transformed)
        values = explainer.shap_values(transformed)
    result = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
    result.sort_values("mean_abs_shap", ascending=False).to_csv(output_path, index=False)
    return result

def local_explanation(application_id, data_dir="datasets", model_path="models/default_model.joblib", top_n=10):
    """Return local contribution values for one application; contributions are associations, not causes."""
    bundle = joblib.load(model_path)
    pipe = bundle["model"]
    df = build_feature_table(data_dir, include_unobserved=True)
    row = df[df.application_id.astype(str).eq(str(application_id))]
    if row.empty:
        raise ValueError(f"Unknown application_id: {application_id}")
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    transformed = prep.transform(model_matrix(row))
    names = prep.get_feature_names_out()
    if hasattr(model, "coef_"):
        values = transformed[0] * model.coef_[0]
    else:
        import shap
        values = shap.TreeExplainer(model).shap_values(transformed)
        if isinstance(values, list): values = values[-1]
        values = values[0]
    result = pd.DataFrame({"feature": names, "contribution": values})
    result["direction"] = np.where(result.contribution >= 0, "higher estimated risk", "lower estimated risk")
    return result.reindex(result.contribution.abs().sort_values(ascending=False).index).head(top_n).reset_index(drop=True)

if __name__ == "__main__":
    print(generate_shap().head(20).to_string(index=False))
