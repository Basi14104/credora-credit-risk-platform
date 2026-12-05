from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from .features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_feature_table, model_matrix, available_numeric_features
from .risk_score import add_risk_score

RANDOM_STATE = 42

def _preprocessor(numeric_features, scale=False):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler() if scale else "passthrough")])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numeric, numeric_features), ("categorical", categorical, CATEGORICAL_FEATURES)], remainder="drop", verbose_feature_names_out=False)

def _models(numeric_features):
    return {
        "logistic_regression": Pipeline([("prep", _preprocessor(numeric_features, True)), ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE))]),
        "decision_tree": Pipeline([("prep", _preprocessor(numeric_features)), ("model", DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE))]),
        "random_forest": Pipeline([("prep", _preprocessor(numeric_features)), ("model", RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1))]),
    }

def _xgb(numeric_features):
    try:
        from xgboost import XGBClassifier
        return Pipeline([("prep", _preprocessor(numeric_features)), ("model", XGBClassifier(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.8, colsample_bytree=.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2))])
    except ImportError:
        return None

def _metrics(y, p, threshold=.5):
    pred = (p >= threshold).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)), "roc_auc": float(roc_auc_score(y, p)), "confusion_matrix": confusion_matrix(y, pred).tolist()}

def train_and_save(data_dir="datasets", output_dir="models", reports_dir="reports"):
    warnings.filterwarnings("ignore", category=FutureWarning)
    out_dir, rep_dir = Path(output_dir), Path(reports_dir); out_dir.mkdir(exist_ok=True); rep_dir.mkdir(exist_ok=True)
    df = build_feature_table(data_dir)
    X, y = model_matrix(df), df["loan_default"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=RANDOM_STATE)
    train_customer_ids = set(df.loc[X_train.index, "customer_id"])
    test_customer_ids = set(df.loc[X_test.index, "customer_id"])
    customer_overlap = len(train_customer_ids & test_customer_ids)
    numeric_features = available_numeric_features(df)
    models = _models(numeric_features); xgb = _xgb(numeric_features)
    if xgb is not None: models["xgboost"] = xgb
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    metrics, fitted, test_probabilities, cv_records = {}, {}, {}, []
    for name, pipe in models.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        pipe.fit(X_train, y_train); p = pipe.predict_proba(X_test)[:, 1]
        metrics[name] = {**_metrics(y_test, p), "cv_roc_auc_mean": float(cv_auc.mean()), "cv_roc_auc_std": float(cv_auc.std())}
        test_probabilities[name] = p
        cv_records.extend({"model": name, "fold": i + 1, "roc_auc": float(v)} for i, v in enumerate(cross_val_score(fitted[name] if name in fitted else pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)))
        fitted[name] = pipe
    # Select only from training-fold CV results. The untouched test metrics are never used for selection.
    champion = max(metrics, key=lambda n: (metrics[n]["cv_roc_auc_mean"], metrics[n]["recall"]))
    final_model = fitted[champion]
    # Fit the selected architecture on all observed labels only for scoring future/unobserved rows.
    final_model.fit(X, y)
    bundle = {"model": final_model, "champion": champion, "features": numeric_features + CATEGORICAL_FEATURES, "unavailable_features": sorted(set(NUMERIC_FEATURES) - set(numeric_features)), "random_state": RANDOM_STATE, "leakage_columns": ["approval_status", "approved_amount", "decision_date", "disbursed_flag", "loan_default"]}
    joblib.dump(bundle, out_dir / "default_model.joblib")
    all_df = build_feature_table(data_dir, include_unobserved=True)
    all_probs = final_model.predict_proba(model_matrix(all_df))[:, 1]
    scored_apps = add_risk_score(all_df[["application_id", "customer_id", "application_date", "loan_type", "loan_default"]].assign(default_probability=all_probs))
    scored_apps.to_csv(out_dir / "scored_applications.csv", index=False)
    customer_scores = scored_apps.sort_values(["customer_id", "application_date"]).groupby("customer_id", as_index=False).tail(1)
    customer_scores[["customer_id", "default_probability", "risk_score", "risk_category"]].to_csv(out_dir / "scored_customers.csv", index=False)
    all_customers = pd.read_csv(Path(data_dir) / "customers.csv", usecols=["customer_id"])
    coverage = all_customers.merge(customer_scores[["customer_id", "default_probability", "risk_score", "risk_category"]], on="customer_id", how="left")
    coverage["score_status"] = np.where(coverage.default_probability.notna(), "Scored from latest application", "No application available")
    coverage.to_csv(out_dir / "customer_score_coverage.csv", index=False)
    importance = _feature_importance(final_model)
    importance.to_csv(out_dir / "feature_importance.csv", index=False)
    # Chronological diagnostic is separate from model selection and uses a later application period.
    temporal_metrics = {}
    ordered = df.sort_values("application_date")
    cutoff = ordered["application_date"].quantile(.8)
    temporal_train, temporal_test = ordered[ordered.application_date < cutoff], ordered[ordered.application_date >= cutoff]
    if temporal_train.loan_default.nunique() == 2 and temporal_test.loan_default.nunique() == 2:
        Xt, yt = model_matrix(temporal_train), temporal_train.loan_default.astype(int)
        Xv, yv = model_matrix(temporal_test), temporal_test.loan_default.astype(int)
        for name, pipe in _models(numeric_features).items():
            pipe.fit(Xt, yt)
            temporal_metrics[name] = _metrics(yv, pipe.predict_proba(Xv)[:, 1])
        if xgb is not None:
            xpipe = _xgb(numeric_features); xpipe.fit(Xt, yt)
            temporal_metrics["xgboost"] = _metrics(yv, xpipe.predict_proba(Xv)[:, 1])
    _write_evaluation_artifacts(rep_dir, y_test, test_probabilities, metrics, cv_records, temporal_metrics)
    report = {"champion": champion, "selection_rule": "highest training-only five-fold CV ROC-AUC, recall tie-break; held-out test not used for selection", "random_state": RANDOM_STATE, "observed_rows": int(len(df)), "default_rate": float(y.mean()), "split": {"test_size": .2, "stratified": True, "train_customers": len(train_customer_ids), "test_customers": len(test_customer_ids), "customer_overlap": customer_overlap, "customer_overlap_note": "Application-level stratification was required by the PRD; repeated customers are measured explicitly because static customer attributes can cross partitions."}, "cross_validation": {"folds": 5, "stratified": True}, "metrics": metrics, "temporal_validation": {"cutoff": str(cutoff.date()), "train_rows": int(len(temporal_train)), "test_rows": int(len(temporal_test)), "metrics": temporal_metrics}, "source_temporal_note": "Bureau snapshot excluded for applications before its as_of_date; transactions are cut off at application_date.", "feature_policy": {"model_numeric_features": numeric_features, "unavailable_features_excluded": sorted(set(NUMERIC_FEATURES) - set(numeric_features))}}
    (rep_dir / "model_metrics.json").write_text(json.dumps(report, indent=2))
    return report

def _feature_importance(pipe):
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = prep.get_feature_names_out()
    values = getattr(model, "feature_importances_", None)
    if values is None: values = np.abs(model.coef_[0])
    return pd.DataFrame({"feature": names, "importance": values}).sort_values("importance", ascending=False).reset_index(drop=True)

def _write_evaluation_artifacts(rep_dir, y_test, probabilities, metrics, cv_records, temporal_metrics):
    pd.DataFrame([{"model": k, **{m: v for m, v in value.items() if m != "confusion_matrix"}} for k, value in metrics.items()]).to_csv(rep_dir / "model_comparison.csv", index=False)
    pd.DataFrame(cv_records).to_csv(rep_dir / "cross_validation_results.csv", index=False)
    pd.DataFrame([{"model": k, **{m: v for m, v in value.items() if m != "confusion_matrix"}} for k, value in temporal_metrics.items()]).to_csv(rep_dir / "temporal_validation_results.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, p in probabilities.items(): RocCurveDisplay.from_predictions(y_test, p, name=name.replace("_", " ").title(), ax=ax)
    ax.set_title("Held-out ROC curves"); fig.tight_layout(); fig.savefig(rep_dir / "roc_curves.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, p in probabilities.items(): PrecisionRecallDisplay.from_predictions(y_test, p, name=name.replace("_", " ").title(), ax=ax)
    ax.set_title("Held-out precision-recall curves"); fig.tight_layout(); fig.savefig(rep_dir / "precision_recall_curves.png", dpi=150); plt.close(fig)
    names = list(metrics); fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for ax, name in zip(axes.ravel(), names):
        cm = np.asarray(metrics[name]["confusion_matrix"]); ax.imshow(cm, cmap="Blues"); ax.set_title(name.replace("_", " ").title()); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for (i, j), value in np.ndenumerate(cm): ax.text(j, i, int(value), ha="center", va="center")
    fig.tight_layout(); fig.savefig(rep_dir / "confusion_matrices.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    print(json.dumps(train_and_save(), indent=2))
