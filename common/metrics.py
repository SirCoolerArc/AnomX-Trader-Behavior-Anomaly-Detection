"""Shared evaluation metrics for anomaly-detection scores.

Convention: a HIGHER score = MORE anomalous, for every model.
Labels are used ONLY here (evaluation), never in any model fit.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of true anomalies appearing in the top-k highest scores."""
    order = np.argsort(scores)[::-1][:k]
    return float(y_true[order].sum() / max(y_true.sum(), 1))


def core_metrics(y_true: np.ndarray, scores: np.ndarray, k: int) -> dict:
    return {
        "pr_auc":   float(average_precision_score(y_true, scores)),
        "roc_auc":  float(roc_auc_score(y_true, scores)),
        f"recall@{k}": recall_at_k(y_true, scores, k),
    }


def per_type_recall(df: pd.DataFrame, scores: np.ndarray, k: int) -> pd.Series:
    """Recall of each anomaly_type among the top-k flagged users."""
    order = np.argsort(scores)[::-1][:k]
    flagged_users = set(df.iloc[order]["user_id"])
    out = {}
    anom = df[df["is_anomalous"] == 1]
    for t, grp in anom.groupby("anomaly_type"):
        caught = grp["user_id"].isin(flagged_users).sum()
        out[t] = caught / len(grp)
    return pd.Series(out, name="recall").sort_values(ascending=False)
