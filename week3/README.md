# Week 3 : Synthetic Event Generation

This module builds the synthetic financial-activity dataset that the whole
project runs on. Real transaction data is locked away behind privacy and
compliance walls, so we generate realistic fake data instead — data we can
freely experiment on, and where we already **know** which users are suspicious
(the ground-truth `is_anomalous` / `anomaly_type` labels).

**Run it:**
```bash
python week3/generate_events.py      # writes week3/events.csv
```

---

## The Pipeline

```
User Profiles  →  Normal Events  →  Anomaly Injection  →  events.csv
```

### Step 1 — User Profiles (`build_user_profiles`)
Creates 1,000 users. Each profile is the user's *baseline* — home country, home
IP, preferred device, the instruments they trade, their typical trade volume and
deposit size, and account-creation date. The first 5% of users are secretly
marked anomalous and assigned one of ten anomaly types.

### Step 2 — Normal Events (`generate_normal_event`)
Generates ordinary activity. Each event is one of six types — **login, trade,
deposit, withdrawal, session, kyc_change** — sampled with realistic weights
(trades are most common). Every event carries a timestamp plus type-specific
fields (e.g. a trade has `trade_volume`, `pnl`, `lot_size`; a session has
`page_clicks`, `click_rate_per_min`). Values are drawn around the user's
baseline so normal behaviour stays consistent per user.

### Step 3 — Anomaly Injection
For each anomalous user, a dedicated generator injects a recognisable suspicious
pattern. The ten implemented anomalies:

| Anomaly | Pattern | Real-world signal |
|---|---|---|
| `ip_hopper` | Rapid country/IP switching in minutes | Impossible travel |
| `wash_trader` | 10–20× volume, one instrument, always profits | Market manipulation |
| `deposit_withdrawal_cycler` | Deposit → immediate withdrawal, repeated | Money laundering |
| `bot_trader` | Hundreds of clicks/min, sub-minute sessions at 2–4 AM | Automated bot |
| `structurer` | Many deposits just under 1,000 | Transaction structuring |
| `brute_forcer` | Escalating failed logins → sudden success | Account takeover |
| `dormant_withdrawer` | Long inactivity → sudden large withdrawal | Compromised account |
| `consistent_winner` | Always-positive PnL, sub-10s huge trades | Latency exploitation |
| `device_switcher` | New device fingerprint every login | Credential sharing |
| `kyc_manipulator` | KYC change → large withdrawal minutes later | Fraudulent identity change |

### Step 4 — Export
All events are combined, sorted by timestamp, and written to `events.csv`.

---

## My Generated Dataset

Running the script with `seed=42` (from `configs/config.yaml`) produced:

- **50,000 events** across **1,000 users** (50 anomalous), **31 columns**.
- Event breakdown:

  | event_type | count |
  |---|---|
  | trade | 17,426 |
  | login | 11,045 |
  | deposit | 7,598 |
  | session | 6,024 |
  | withdrawal | 5,071 |
  | kyc_change | 2,836 |

- Anomaly breakdown (most common first): structurer 446, device_switcher 378,
  wash_trader 377, bot_trader 331, kyc_manipulator 292, ip_hopper 284,
  consistent_winner 252, brute_forcer 234, dormant_withdrawer 166,
  deposit_withdrawal_cycler 125.

---

## Key Columns to Know

`user_id`, `event_type`, `timestamp`, `ip_address`, `country`, `device`,
`trade_volume`, `pnl`, `amount`, `failed_attempts`, `click_rate_per_min`, and
the labels `is_anomalous` / `anomaly_type`.

## What I Took Away

- How to design synthetic data so that "normal" is defined **per user**, which
  is what makes anomalies meaningful rather than just "large numbers".
- That each anomaly type maps to a concrete, explainable real-world fraud signal
  — the dataset isn't random noise, it encodes intent.
- A useful exercise from the mentor that I did: open `events.csv` alongside the
  code and trace which generator produced a given row (e.g. spotting a
  `wash_trader` by its 10–20× `trade_volume_vs_baseline`).

> Adapted from the AnomX mentor resource (Sugandh Kumar). I rewrote the script to
> be standalone/runnable (it originally depended on files not shipped in the
> resource repo) and generated this dataset myself.
