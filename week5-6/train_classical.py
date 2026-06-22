import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
Fit IsolationForest and LOF on the per-user feature matrix (NO labels) and
return per-user anomaly scores (higher = more anomalous).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from common.io import load_config, resolve, log

CFG = load_config()
SEED = CFG["modeling"]["random_seed"]
NON_FEATURE = {"user_id", "is_anomalous", "anomaly_type"}


def load_matrix():
    df = pd.read_csv(resolve(CFG["modeling"]["user_features_path"]))
    feat_cols = [c for c in df.columns if c not in NON_FEATURE]
    X = df[feat_cols].to_numpy(dtype=float)
    # Guard against label leakage.
    assert "is_anomalous" not in feat_cols and "anomaly_type" not in feat_cols
    Xs = StandardScaler().fit_transform(X)
    return df, Xs


def scores_isolation_forest(Xs):
    clf = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED)
    clf.fit(Xs)
    # score_samples: higher = more normal -> negate so higher = more anomalous.
    return -clf.score_samples(Xs)


def scores_lof(Xs):
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
    lof.fit_predict(Xs)
    # negative_outlier_factor_: more negative = more anomalous -> negate.
    return -lof.negative_outlier_factor_


def compute_all_scores():
    df, Xs = load_matrix()
    return df, {
        "IsolationForest": scores_isolation_forest(Xs),
        "LOF":             scores_lof(Xs),
    }


if __name__ == "__main__":
    df, scores = compute_all_scores()
    for name, s in scores.items():
        log("classical", f"{name}: scored {len(s)} users  range=[{s.min():.3f}, {s.max():.3f}]")
