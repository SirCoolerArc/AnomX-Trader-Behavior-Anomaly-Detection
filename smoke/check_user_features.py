"""Invariant checks for the per-user table."""
import pandas as pd
from common.io import load_config, resolve

CFG = load_config()
df = pd.read_csv(resolve(CFG["modeling"]["user_features_path"]))

assert df["user_id"].is_unique, "user_id must be unique (one row per user)"
assert 900 <= len(df) <= 1000, f"expected ~1000 users, got {len(df)}"
assert df["is_anomalous"].sum() == 50, f"expected 50 anomalous users, got {df['is_anomalous'].sum()}"
assert df.isna().sum().sum() == 0, "no NaNs allowed in user features"
# label and anomaly_type are the ONLY non-feature columns besides user_id
print("OK: user_features invariants hold", df.shape)
