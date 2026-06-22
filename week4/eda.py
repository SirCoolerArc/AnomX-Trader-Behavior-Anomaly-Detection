"""
AnomX — Exploratory Data Analysis (EDA)
=======================================

Explores the engineered feature dataset (week4/features.csv) to build intuition
about user behaviour before any model is trained. Saves figures to
week4/plots/ and prints a set of written observations to the console.

Covers the Week-4 EDA tasks:
    1. Event distribution
    2. Temporal behaviour (inter-event gaps)
    3. Burst activity
    4. Login behaviour (ips / countries / devices)
    5. Financial behaviour (withdrawal-to-deposit ratio)
    6. Z-score outlier analysis
    7. Correlation analysis
    + Normal vs anomalous comparison

Run from anywhere:
    python week4/eda.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # headless backend — render straight to PNG files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

REPO_ROOT   = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

FEATURES_PATH = REPO_ROOT / config["data"]["processed_path"]
Z_THRESH      = config["features"]["z_score_threshold"]
PLOTS_DIR     = REPO_ROOT / "week4" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save(fig, name: str) -> None:
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved plot -> {path.relative_to(REPO_ROOT)}")


def section(title: str) -> None:
    print(f"\n{'-' * 60}\n{title}\n{'-' * 60}")


def main():
    print(f"Loading features from {FEATURES_PATH}...")
    df = pd.read_csv(FEATURES_PATH)
    print(f"Loaded shape: {df.shape}")

    # ── 1. Event distribution ─────────────────────────────────────────────────
    section("1. Event distribution")
    counts = df["event_type"].value_counts()
    print(counts.to_string())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(data=df, x="event_type",
                  order=counts.index, ax=ax, color="#4C72B0")
    ax.set_title("Event type distribution")
    ax.set_xlabel("event type")
    ax.set_ylabel("count")
    save(fig, "01_event_distribution.png")

    # ── 2. Temporal behaviour ─────────────────────────────────────────────────
    section("2. Temporal behaviour (time since last event)")
    tsl = df["time_since_last_event_sec"]
    print(f"median gap : {tsl.median():,.0f} s")
    print(f"mean gap   : {tsl.mean():,.0f} s")
    print(f"max gap    : {tsl.max():,.0f} s  ({tsl.max()/86400:.1f} days)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # log1p keeps the long tail readable
    sns.histplot(np.log1p(tsl), bins=60, ax=ax, color="#55A868")
    ax.set_title("Inter-event gap distribution (log scale)")
    ax.set_xlabel("log(1 + seconds since last event)")
    save(fig, "02_inter_event_gap.png")

    # ── 3. Burst activity ─────────────────────────────────────────────────────
    section("3. Burst activity")
    print("burst_count_5min  describe:")
    print(df["burst_count_5min"].describe().to_string())
    top_burst = (df.groupby("user_id")["burst_count_5min"].max()
                   .sort_values(ascending=False).head(5))
    print("\nTop 5 users by max 5-min burst:")
    print(top_burst.to_string())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="is_anomalous", y="burst_count_5min", ax=ax,
                hue="is_anomalous", legend=False, palette=["#4C72B0", "#C44E52"])
    ax.set_title("5-minute burst count: normal (0) vs anomalous (1)")
    ax.set_xlabel("is_anomalous")
    save(fig, "03_burst_activity.png")

    # ── 4. Login behaviour ────────────────────────────────────────────────────
    section("4. Login behaviour")
    logins = df[df["event_type"] == "login"]
    for col in ["unique_ips_last_10_logins",
                "unique_countries_last_10_logins",
                "unique_devices_last_10_logins"]:
        print(f"{col}: mean={logins[col].mean():.2f}  max={logins[col].max():.0f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=logins, x="is_anomalous", y="unique_countries_last_10_logins",
                ax=ax, hue="is_anomalous", legend=False, palette=["#4C72B0", "#C44E52"])
    ax.set_title("Unique countries in last 10 logins: normal vs anomalous")
    ax.set_xlabel("is_anomalous")
    save(fig, "04_login_countries.png")

    # ── 5. Financial behaviour ────────────────────────────────────────────────
    section("5. Financial behaviour (withdrawal-to-deposit ratio)")
    wd = df[df["event_type"] == "withdrawal"]
    print(f"withdrawal_to_deposit_ratio  mean={wd['withdrawal_to_deposit_ratio'].mean():.2f}  "
          f"max={wd['withdrawal_to_deposit_ratio'].max():.2f}")
    top_ratio = (wd.sort_values("withdrawal_to_deposit_ratio", ascending=False)
                   [["user_id", "amount", "withdrawal_to_deposit_ratio", "anomaly_type"]]
                   .head(5))
    print("\nTop 5 withdrawals by ratio:")
    print(top_ratio.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(np.log1p(wd["withdrawal_to_deposit_ratio"].clip(0, 50)),
                 bins=40, ax=ax, color="#8172B3")
    ax.set_title("Withdrawal-to-deposit ratio (log scale, clipped at 50)")
    ax.set_xlabel("log(1 + ratio)")
    save(fig, "05_withdrawal_deposit_ratio.png")

    # ── 6. Z-score outlier analysis ───────────────────────────────────────────
    section("6. Z-score outlier analysis")
    for col in ["trade_vol_zscore", "amount_zscore", "session_duration_zscore"]:
        n2 = int((df[col].abs() > 2).sum())
        n3 = int((df[col].abs() > Z_THRESH).sum())
        print(f"{col}: |z|>2 -> {n2:,}   |z|>{Z_THRESH:g} -> {n3:,}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df["trade_vol_zscore"].clip(-5, 5), bins=60, ax=ax, color="#CCB974")
    ax.axvline( Z_THRESH, color="red", ls="--", lw=1)
    ax.axvline(-Z_THRESH, color="red", ls="--", lw=1)
    ax.set_title("Trade-volume z-score distribution (clipped at ±5)")
    ax.set_xlabel("z-score")
    save(fig, "06_trade_vol_zscore.png")

    # ── 7. Correlation analysis ───────────────────────────────────────────────
    section("7. Correlation analysis")
    corr_cols = ["trade_volume", "pnl", "amount", "burst_count_5min",
                 "burst_count_30min", "unique_countries_last_10_logins",
                 "rolling_failed_attempts_5", "withdrawal_to_deposit_ratio",
                 "trade_vol_zscore", "is_anomalous"]
    corr = df[corr_cols].corr(numeric_only=True)
    print("Correlation with is_anomalous (sorted):")
    print(corr["is_anomalous"].sort_values(ascending=False).to_string())

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature correlation heatmap")
    save(fig, "07_correlation_heatmap.png")

    # ── 8. Normal vs anomalous comparison ─────────────────────────────────────
    section("8. Normal vs anomalous comparison")
    n_anom = int(df["is_anomalous"].sum())
    print(f"Total events     : {len(df):,}")
    print(f"Anomalous events : {n_anom:,}  ({100 * n_anom / len(df):.2f}%)")
    trades = df[df["event_type"] == "trade"]
    print("\nMean trade volume:")
    print(f"  normal    : {trades[trades['is_anomalous'] == 0]['trade_volume'].mean():,.0f}")
    print(f"  anomalous : {trades[trades['is_anomalous'] == 1]['trade_volume'].mean():,.0f}")

    print(f"\nAll plots written to: {PLOTS_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
