# Week 4 : Feature Engineering & EDA

Raw event logs describe *what happened*, but a model can't learn suspicious
behaviour from a single isolated row. This module turns raw events into
**behavioural features** that put each event in the context of the user's recent
history, then explores the result with EDA.

**Run it:**
```bash
python week4/feature_engineering.py   # week3/events.csv -> week4/features.csv
python week4/eda.py                    # week4/features.csv -> week4/plots/*.png + observations
```

Result: the dataset grows from **31 raw columns to 54** — **23 engineered
features** added. Each row still represents one event, but now carries context
about the user's recent behaviour.

---

## The Six Feature Families

**1. Time-delta** — `time_since_last_event_sec`, `time_since_last_login_sec`,
`time_since_last_deposit_sec`. How long since the user last did something. Tiny
gaps = bursty/automated; huge gaps = dormancy.

**2. Rolling-window** — `roll_5/10_trade_vol_mean`, `roll_5/10_trade_vol_std`,
`roll_5/10_pnl_mean`, `roll_5/10_click_rate_mean`. Summaries of recent trades and
sessions, capturing trend and consistency (e.g. a `consistent_winner`'s
suspiciously steady positive PnL).

**3. Burst-count** — `burst_count_5min`, `burst_count_30min`. Number of events in
the last N minutes — spikes flag bot/automated activity.

**4. Login-anomaly** — `unique_ips_last_10_logins`,
`unique_countries_last_10_logins`, `unique_devices_last_10_logins`,
`rolling_failed_attempts_5`. Classic fraud signals: an `ip_hopper` lights up
unique countries; a `brute_forcer` lights up rolling failed attempts.

**5. Deposit/withdrawal ratio** — `roll_5_deposit_sum`,
`withdrawal_to_deposit_ratio`. How large a withdrawal is relative to recent
deposits — high values suggest cashing out fast.

**6. Z-scores** — `trade_vol_zscore`, `pnl_zscore`, `amount_zscore`,
`session_duration_zscore`. How unusual a value is **for that specific user**.
This is the key idea: anomalies are relative, not absolute.

---

## EDA — What the Data Shows

Plots are saved in [`plots/`](plots/). Highlights from my run (`seed=42`):

- **Class balance:** 2,885 / 50,000 events are anomalous (**5.77%**) — a
  realistically imbalanced problem.
- **Normal vs anomalous trades:** mean trade volume is **15,278 (normal) vs
  46,827 (anomalous)** — roughly **3×** higher, exactly what we'd hope a feature
  captures.
- **Burst activity:** most users sit at a 5-min burst count of 1; a handful reach
  6, and those high-burst users are the bot-like accounts.
- **Login behaviour:** unique countries in the last 10 logins averages ~1.0 but
  reaches **7** — the `ip_hopper` tail.
- **Z-scores:** 596 events exceed |z|>2 on trade volume (11 exceed |z|>3); these
  per-user outliers are prime anomaly candidates.
- **Correlation with `is_anomalous`** (strongest first): `trade_volume` 0.26,
  `burst_count_30min` 0.21, `burst_count_5min` 0.21, `pnl` 0.18, `amount` 0.16.
  No single feature is decisive — which is *why* we'll need a model in Week 5.

![Correlation heatmap](plots/07_correlation_heatmap.png)

---

## A Bug I Found and Fixed (Key Observation)

While doing the EDA I noticed `withdrawal_to_deposit_ratio` was producing absurd
values — up to **~2.3 trillion** — and worse, the "most suspicious" withdrawals
by this metric were all **normal** users. Tracing it back, the feature divided a
withdrawal amount by `(rolling_deposit_sum + 1e-9)`. When a user withdrew with
**no prior deposit**, the denominator was effectively the tiny epsilon, so the
ratio exploded — pure noise drowning the real signal.

I changed it to treat "no deposit baseline" as ratio **0** (the comparison is
undefined when there's nothing to compare against). After the fix:
- max ratio dropped to a sane **120.4**,
- the top offenders are now all **`kyc_manipulator`** anomalies (USER_0014) —
  i.e. the feature points the right way,
- its correlation with `is_anomalous` flipped from **−0.007 to +0.057**.

This was the most valuable part of the week for me: a feature can look "done" and
still be quietly useless until you actually plot it.

---

## What I Took Away

- Feature engineering is where domain knowledge enters the pipeline — each
  feature is a hypothesis about how fraud looks.
- Per-user normalisation (rolling stats, z-scores) matters more than raw values.
- EDA isn't a formality; it's how you catch broken features before they poison a
  model. In Week 5 these features feed the first anomaly detection models.

> Adapted from the AnomX mentor resource (Sugandh Kumar); made standalone and run
> locally, with the ratio fix above as my own contribution.
