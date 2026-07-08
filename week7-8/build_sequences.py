import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import joblib

from common.io import load_config, resolve, log

CFG = load_config()
EVENTS_PATH = resolve(CFG["data"]["processed_path"])
SEQ_LEN = CFG["modeling"]["seq_len"]
OUT_PATH = resolve("data/sequences.npz")
# Where the LSTM artifacts live (the sequence scaler is one of them).
ART_DIR = resolve("week7-8/artifacts")
SCALER_PATH = ART_DIR / "lstm_scaler.pkl"

# Numeric per-event features fed to the autoencoder.
SEQ_FEATURES = [
    "trade_volume", "pnl", "amount", "failed_attempts", "click_rate_per_min",
    "burst_count_5min", "burst_count_30min", "timezone_gap_hours",
    "trade_vol_zscore", "amount_zscore", "time_since_last_event_sec",
]


def build():
    df = pd.read_csv(EVENTS_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["user_id", "timestamp"])
    for c in SEQ_FEATURES:
        df[c] = df[c].fillna(0.0)
    # Fit the sequence scaler and PERSIST it — the served LSTM must scale new
    # events with the exact same statistics it trained on.
    scaler = StandardScaler().fit(df[SEQ_FEATURES])
    df[SEQ_FEATURES] = scaler.transform(df[SEQ_FEATURES])
    ART_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    log("sequences", f"Saved sequence scaler -> {SCALER_PATH}")

    users, seqs, labels = [], [], []
    for uid, g in df.groupby("user_id"):
        arr = g[SEQ_FEATURES].to_numpy(dtype="float32")
        if len(arr) >= SEQ_LEN:
            arr = arr[-SEQ_LEN:]                      # keep most recent
        else:
            pad = np.zeros((SEQ_LEN - len(arr), len(SEQ_FEATURES)), dtype="float32")
            arr = np.vstack([pad, arr])
        users.append(uid)
        seqs.append(arr)
        labels.append(int(g["is_anomalous"].max()))

    X = np.stack(seqs)                                # (n_users, SEQ_LEN, n_feat)
    y = np.array(labels, dtype="int64")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_PATH, X=X, y=y, users=np.array(users))
    log("sequences", f"Wrote {OUT_PATH}  X={X.shape}  positives={int(y.sum())}")
    return X, y, users


if __name__ == "__main__":
    build()
