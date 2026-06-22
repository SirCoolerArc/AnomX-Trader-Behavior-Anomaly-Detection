"""
AnomX — Feature Engineering Pipeline
====================================

Transforms the raw event log (week3/events.csv) into model-ready behavioural
features (week4/features.csv). Each row remains a single event, but is now
enriched with context about the user's recent behaviour.

Feature families:
    1. Time-delta features      (gaps between events)
    2. Rolling-window features  (recent trade / pnl / click-rate stats)
    3. Burst-count features     (events within recent time windows)
    4. Login-anomaly features   (unique ips/countries/devices, failed attempts)
    5. Deposit/withdrawal ratio (financial-flow signal)
    6. Z-score features         (per-user statistical outliers)

Run from anywhere:
    python week4/feature_engineering.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── Standalone path + config handling ─────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

ROLLING_WINDOWS = config["features"]["rolling_windows"]
Z_THRESH        = config["features"]["z_score_threshold"]
RAW_PATH        = REPO_ROOT / config["data"]["raw_path"]
PROCESSED_PATH  = REPO_ROOT / config["data"]["processed_path"]


def log(msg: str) -> None:
    print(f"[feature_engineering] {msg}")


def _safe_zscore(series: pd.Series) -> pd.Series:
    """Z-score that returns 0 instead of NaN/inf when the group has no spread."""
    std = series.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    log("Starting feature engineering...")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    orig_cols = set(df.columns)

    # ── 1. Time-delta features ────────────────────────────────────────────────
    log("  Building time-delta features...")

    # Seconds since the previous event of any type, per user.
    df["time_since_last_event_sec"] = (
        df.groupby("user_id")["timestamp"]
          .diff()
          .dt.total_seconds()
          .fillna(0)
    )

    def time_since_etype(group, etype):
        """Seconds since the last event of a specific type, per user."""
        mask    = group["event_type"] == etype
        last_ts = group["timestamp"].where(mask).ffill().shift(1)
        delta   = (group["timestamp"] - last_ts).dt.total_seconds().fillna(0).clip(lower=0)
        return delta

    df["time_since_last_login_sec"] = (
        df.groupby("user_id", group_keys=False)
          .apply(lambda g: time_since_etype(g, "login"))
    )
    df["time_since_last_deposit_sec"] = (
        df.groupby("user_id", group_keys=False)
          .apply(lambda g: time_since_etype(g, "deposit"))
    )

    # ── 2. Rolling-window features ────────────────────────────────────────────
    log("  Building rolling-window features...")

    trade_df = df[df["event_type"] == "trade"].copy()
    sess_df  = df[df["event_type"] == "session"].copy()

    for w in ROLLING_WINDOWS:
        for col, agg in [("trade_volume", "mean"), ("trade_volume", "std"), ("pnl", "mean")]:
            col_name = f"roll_{w}_{col.replace('_volume', '_vol')}_{agg}"
            rolled = (
                trade_df.groupby("user_id")[col]
                        .rolling(w, min_periods=1)
                        .agg(agg)
                        .reset_index(level=0, drop=True)
                        .rename(col_name)
            )
            trade_df = trade_df.join(rolled)

        cr_col = f"roll_{w}_click_rate_mean"
        rolled_cr = (
            sess_df.groupby("user_id")["click_rate_per_min"]
                   .rolling(w, min_periods=1)
                   .mean()
                   .reset_index(level=0, drop=True)
                   .rename(cr_col)
        )
        sess_df = sess_df.join(rolled_cr)

    trade_roll_cols = [c for c in trade_df.columns if c.startswith("roll_")]
    sess_roll_cols  = [c for c in sess_df.columns  if c.startswith("roll_")]

    df = df.merge(trade_df[trade_roll_cols], left_index=True, right_index=True, how="left")
    df = df.merge(sess_df[sess_roll_cols],   left_index=True, right_index=True, how="left")

    # ── 3. Burst-count features ───────────────────────────────────────────────
    log("  Building burst-count features...")

    def burst_count(group: pd.DataFrame, window_min: int) -> pd.Series:
        ts_list = group["timestamp"].tolist()
        counts  = []
        for i, t in enumerate(ts_list):
            cutoff = t - pd.Timedelta(minutes=window_min)
            counts.append(sum(1 for x in ts_list[: i + 1] if x >= cutoff))
        return pd.Series(counts, index=group.index)

    df["burst_count_5min"]  = df.groupby("user_id", group_keys=False).apply(lambda g: burst_count(g, 5))
    df["burst_count_30min"] = df.groupby("user_id", group_keys=False).apply(lambda g: burst_count(g, 30))

    # ── 4. Login-anomaly features ─────────────────────────────────────────────
    log("  Building login-anomaly features...")

    login_df = df[df["event_type"] == "login"].copy()

    # Rolling number of distinct ips / countries / devices over the last 10 logins.
    for col, new_col in [("ip_address", "unique_ips_last_10_logins"),
                         ("country",    "unique_countries_last_10_logins"),
                         ("device",     "unique_devices_last_10_logins")]:
        login_df[col + "_enc"] = login_df.groupby("user_id")[col].transform(
            lambda s: pd.factorize(s)[0]
        )
        rolled = (
            login_df.groupby("user_id")[col + "_enc"]
                    .rolling(10, min_periods=1)
                    .apply(lambda x: len(set(x)), raw=False)
                    .reset_index(level=0, drop=True)
                    .rename(new_col)
        )
        login_df = login_df.join(rolled)

    rolling_fails = (
        login_df.groupby("user_id")["failed_attempts"]
                .rolling(5, min_periods=1)
                .sum()
                .reset_index(level=0, drop=True)
                .rename("rolling_failed_attempts_5")
    )
    login_df = login_df.join(rolling_fails)

    login_feat_cols = ["unique_ips_last_10_logins", "unique_countries_last_10_logins",
                       "unique_devices_last_10_logins", "rolling_failed_attempts_5"]
    df = df.merge(login_df[login_feat_cols], left_index=True, right_index=True, how="left")

    # ── 5. Deposit / withdrawal ratio ─────────────────────────────────────────
    log("  Building deposit/withdrawal ratio features...")

    fin_df = df[df["event_type"].isin(["deposit", "withdrawal"])].copy()

    dep_roll = (
        fin_df[fin_df["event_type"] == "deposit"]
        .groupby("user_id")["amount"]
        .rolling(5, min_periods=1).sum()
        .reset_index(level=0, drop=True)
        .rename("roll_5_deposit_sum")
    )
    fin_df = fin_df.join(dep_roll)
    fin_df["roll_5_deposit_sum"] = fin_df.groupby("user_id")["roll_5_deposit_sum"].ffill().fillna(0)

    # Ratio of a withdrawal to the user's recent (rolling-5) deposit total.
    # When there is NO prior deposit baseline (roll_5_deposit_sum == 0) the ratio
    # is undefined — a tiny epsilon would otherwise blow it up to ~1e12 and drown
    # the genuinely suspicious cases. We treat "no deposit baseline" as ratio 0.
    has_deposit_base = fin_df["roll_5_deposit_sum"] > 0
    fin_df["withdrawal_to_deposit_ratio"] = np.where(
        (fin_df["event_type"] == "withdrawal") & has_deposit_base,
        fin_df["amount"] / fin_df["roll_5_deposit_sum"].where(has_deposit_base, 1.0),
        0.0,
    )

    df = df.merge(
        fin_df[["roll_5_deposit_sum", "withdrawal_to_deposit_ratio"]],
        left_index=True, right_index=True, how="left",
    )

    # ── 6. Z-score features ───────────────────────────────────────────────────
    log("  Building z-score features...")

    for col, name in [("trade_volume",          "trade_vol_zscore"),
                      ("pnl",                    "pnl_zscore"),
                      ("amount",                 "amount_zscore"),
                      ("session_duration_mins",  "session_duration_zscore")]:
        df[name] = df.groupby("user_id")[col].transform(_safe_zscore)

    # ── 7. Fill NaNs in the newly-created columns only ────────────────────────
    new_cols = [c for c in df.columns if c not in orig_cols]
    df[new_cols] = df[new_cols].fillna(0)

    log(f"Feature engineering done. Shape: {df.shape}")
    return df


def run_feature_pipeline():
    log(f"Loading raw data from {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)
    log(f"Raw shape: {df.shape}")

    orig_cols = set(df.columns)
    df_feat   = build_features(df)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_csv(PROCESSED_PATH, index=False)

    new_cols = [c for c in df_feat.columns if c not in orig_cols]
    print(f"\nFeatures saved to {PROCESSED_PATH}")
    print(f"   Original columns : {len(orig_cols)}")
    print(f"   New columns added: {len(new_cols)}")
    print(f"   Total columns    : {len(df_feat.columns)}")
    print("\nNew features:")
    for c in new_cols:
        print(f"  + {c}")
    return df_feat


if __name__ == "__main__":
    run_feature_pipeline()
