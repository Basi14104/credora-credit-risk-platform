import numpy as np
import pandas as pd

def probability_to_score(probability):
    score = np.clip(np.rint(np.asarray(probability, dtype=float) * 100), 0, 100).astype(int)
    return score

def score_category(score):
    return np.select([np.asarray(score) <= 33, np.asarray(score) <= 66], ["Low Risk", "Medium Risk"], default="High Risk")

def add_risk_score(frame, probability_column="default_probability"):
    out = frame.copy()
    out["risk_score"] = probability_to_score(out[probability_column])
    out["risk_category"] = score_category(out["risk_score"])
    return out
