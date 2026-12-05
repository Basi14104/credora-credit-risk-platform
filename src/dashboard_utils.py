"""Pure helpers used by the Streamlit presentation layer."""
import pandas as pd


def prepare_temporal_validation(metrics):
    """Normalize temporal metrics for display without formatting text columns.

    Invalid or incomplete rows are discarded for presentation only; the source
    model report remains unchanged.
    """
    empty = pd.DataFrame(columns=["model", "roc_auc", "recall", "f1"])
    if not isinstance(metrics, dict):
        return empty
    raw = metrics.get("temporal_validation", {}).get("metrics", {})
    if not isinstance(raw, dict) or not raw:
        return empty
    frame = pd.DataFrame(raw).T.reset_index(names="model")
    required = {"model", "roc_auc"}
    if not required.issubset(frame.columns):
        return empty
    frame["roc_auc"] = pd.to_numeric(frame["roc_auc"], errors="coerce")
    frame = frame[frame["model"].notna() & frame["roc_auc"].notna()].copy()
    if frame.empty:
        return empty
    for column in ("recall", "f1"):
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[["model", "roc_auc", "recall", "f1"]]
