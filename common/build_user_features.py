"""
Collapse event-level features (week4/features.csv) into one row per user.

Output: data/user_features.csv  — ~1000 rows. The user-level label
`is_anomalous` is included as a column but is NEVER fed to any model.
"""
import numpy as np
import pandas as pd

from common.io import load_config, resolve, log

CFG = load_config()
EVENTS_PATH = resolve(CFG["data"]["processed_path"])          # week4/features.csv
OUT_PATH    = resolve(CFG["modeling"]["user_features_path"])  # data/user_features.csv


def build_user_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # User-level label: a user is anomalous if ANY of their events is.
    label = df.groupby("user_id")["is_anomalous"].max().rename("is_anomalous")
    # Dominant injected anomaly type per user (for per-type recall later).
    def dom_type(s):
        s = s[s != "none"]
        return s.mode().iloc[0] if len(s) else "none"
    atype = df.groupby("user_id")["anomaly_type"].apply(dom_type).rename("anomaly_type")

    aggs = {
        "trade_volume":                    ["mean", "max", "std"],
        "pnl":                             ["mean", "max", "min"],
        "amount":                          ["mean", "max"],
        "failed_attempts":                 ["sum", "max"],
        "click_rate_per_min":              ["mean", "max"],
        "burst_count_5min":                ["max", "mean"],
        "burst_count_30min":               ["max", "mean"],
        "unique_ips_last_10_logins":       ["max"],
        "unique_countries_last_10_logins": ["max"],
        "unique_devices_last_10_logins":   ["max"],
        "rolling_failed_attempts_5":       ["max"],
        "withdrawal_to_deposit_ratio":     ["max", "mean"],
        "trade_vol_zscore":                ["max", "min"],
        "amount_zscore":                   ["max"],
        "session_duration_zscore":         ["min"],
        "time_since_last_event_sec":       ["max", "mean"],
        "timezone_gap_hours":              ["max"],
        "is_night_trade":                  ["mean"],
        "account_age_days":                ["max"],
    }
    g = df.groupby("user_id").agg(aggs)
    g.columns = [f"{c}_{a}" for c, a in g.columns]

    # Per-event-type counts.
    type_counts = (df.groupby(["user_id", "event_type"]).size()
                     .unstack(fill_value=0)
                     .add_prefix("n_"))
    # Total events.
    total = df.groupby("user_id").size().rename("n_events")

    out = g.join(type_counts).join(total).join(atype).join(label)
    out = out.fillna(0).reset_index()
    return out


def main():
    log("user_features", f"Loading {EVENTS_PATH}...")
    df = pd.read_csv(EVENTS_PATH)
    out = build_user_features(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    n_anom = int(out["is_anomalous"].sum())
    log("user_features", f"Wrote {OUT_PATH}  shape={out.shape}  anomalous_users={n_anom}")
    print(out["anomaly_type"].value_counts())


if __name__ == "__main__":
    main()
