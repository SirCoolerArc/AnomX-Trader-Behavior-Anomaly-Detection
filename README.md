# AnomX — Trader Behavior Anomaly Detection Engine

> My submission repository for **Seasons of Code (SOC) 2026**, Web & Coding Club,
> IIT Bombay — project **AnomX**, mentored by **Sugandh Kumar**.

AnomX is a beginner-friendly but industry-style project that builds an
end-to-end anomaly detection system for suspicious trading and user behaviour.
The full programme spans 10 weeks (synthetic data → feature engineering →
classical ML → deep learning → streaming → FastAPI serving). **This repository
covers the complete programme, Weeks 1–10** — from synthetic data all the way to
a live scoring API. The midterm deliverables (Weeks 1–4) are a subset.

---

## Repository Structure

```
AnomX/
├── README.md                  ← you are here (project overview)
├── requirements.txt
├── docker-compose.yml          # Redpanda (Kafka) broker for Week 9 streaming
├── configs/
│   └── config.yaml            # seed, dataset size, rolling windows, modeling + streaming params
├── common/                    # shared across the modeling weeks
│   ├── io.py                  # config/path helpers
│   ├── build_user_features.py # events → per-user profile table
│   └── metrics.py             # PR-AUC, ROC-AUC, recall@k, per-type recall
├── data/                      # generated per-user table, sequences, model scores
├── week_1-2/
│   └── README.md              # Python, Git, Pandas/NumPy & anomaly-detection foundations
├── week3/
│   ├── README.md
│   ├── generate_events.py     # synthetic event generator
│   └── events.csv             # generated dataset (50,000 events)
├── week4/
│   ├── README.md
│   ├── feature_engineering.py # raw events → behavioural features
│   ├── eda.py                 # exploratory data analysis → plots
│   ├── features.csv           # engineered dataset (54 columns)
│   └── plots/                 # saved EDA figures
├── week5-6/
│   ├── README.md
│   ├── train_classical.py     # Isolation Forest + LOF (unsupervised)
│   ├── evaluate.py            # PR-AUC / recall@k / per-type recall + plots
│   └── plots/
├── week7-8/
│   ├── README.md
│   ├── build_sequences.py     # per-user event sequences
│   ├── lstm_autoencoder.py    # LSTM encoder→decoder
│   ├── train_ae.py            # trains on normal users only
│   ├── evaluate_ae.py         # unified IsoForest vs LOF vs LSTM-AE comparison
│   └── plots/
└── week9/
    ├── README.md
    ├── export_model.py        # persist served IsolationForest + scaler
    ├── producer.py            # replay events → Kafka 'events' topic
    ├── consumer.py            # stateful real-time scoring → 'alerts' topic
    ├── run_demo.py            # end-to-end streaming demo + overlap report
    └── artifacts/             # model.joblib, scaler.joblib, feature_cols.json
```

Weeks 1 and 2 are combined into one folder: my Python/Git foundations were
already in place, so (with the mentor's go-ahead) that folder is a written
foundations report and the hands-on code starts at Week 3.

## Quick Start

```bash
pip install -r requirements.txt

# Weeks 3–4: data + features
python week3/generate_events.py        # -> week3/events.csv
python week4/feature_engineering.py    # -> week4/features.csv
python week4/eda.py                     # -> week4/plots/*.png + observations

# Weeks 5–8: modeling
python -m common.build_user_features    # -> data/user_features.csv
python "week5-6/evaluate.py"            # Isolation Forest + LOF + metrics
python "week7-8/build_sequences.py"    # -> data/sequences.npz
python "week7-8/train_ae.py"           # train LSTM autoencoder
python "week7-8/evaluate_ae.py"        # unified model comparison
```

All scripts are standalone and resolve paths from `configs/config.yaml`, so they
run from any working directory.

---

## Week 1–2 : Python, Git & Foundations
*(full report in [`week_1-2/`](week_1-2/README.md))*

- **Python basics** — types, control flow, functions, modules, file I/O, and
  seeded randomness (`random` / `numpy.random`) for reproducible data.
- **Git & GitHub** — `init`, logical commits, remotes, push, `.gitignore`, and
  why a clean, meaningful commit history matters.
- **Pandas & NumPy** — `DataFrame`, `groupby`, `rolling`, `diff/shift/transform`,
  `merge`, `value_counts`, `corr`; NumPy random distributions for realistic data.
- **Anomaly detection** — finding rare deviations from "normal", where normal is
  defined **per user**; the data is heavily imbalanced (~5–6% anomalous).
- **Project overview** — the end-to-end AnomX pipeline and the midterm scope.
- **Documentation practices** — a README per folder, docstrings, one central
  config instead of scattered magic numbers.

## Week 3 : Event Generation
*(details in [`week3/`](week3/README.md))*

A synthetic dataset is generated through the pipeline
**User Profiles → Normal Events → Anomaly Injection → CSV**. Six event types
(login, trade, deposit, withdrawal, session, kyc_change) are produced around each
user's baseline, and **10 distinct anomaly patterns** are injected (ip_hopper,
wash_trader, deposit_withdrawal_cycler, bot_trader, structurer, brute_forcer,
dormant_withdrawer, consistent_winner, device_switcher, kyc_manipulator), each
mapping to a real fraud signal.

**My generated dataset:** 50,000 events, 1,000 users (50 anomalous), 31 columns.
Event mix — trade 17,426 · login 11,045 · deposit 7,598 · session 6,024 ·
withdrawal 5,071 · kyc_change 2,836.

## Week 4 : Feature Engineering & EDA
*(details in [`week4/`](week4/README.md))*

Raw events are enriched with **23 behavioural features** (31 → 54 columns) across
six families: time-delta, rolling-window, burst-count, login-anomaly,
deposit/withdrawal ratio, and per-user z-scores. A full EDA (7 saved plots +
written observations) confirms the signals separate normal from anomalous
behaviour.

**Key observations**
- Anomalous events: 2,885 / 50,000 (**5.77%**) — realistically imbalanced.
- Mean trade volume: **15,278 (normal) vs 46,827 (anomalous)** — ~3× higher.
- Strongest correlations with the anomaly label: trade_volume (0.26),
  burst_count (0.21), pnl (0.18), amount (0.16) — no single feature is decisive,
  motivating an actual model in Week 5.
- **Bug I caught & fixed:** `withdrawal_to_deposit_ratio` was exploding to ~10^12
  for withdrawals with no prior deposit (epsilon-division), making normal users
  look suspicious. After fixing it (no-deposit baseline → ratio 0), the top
  offenders became genuine `kyc_manipulator` anomalies and the feature's
  correlation with the label flipped from −0.007 to +0.057.

## Week 5–6 : Classical Anomaly Detection
*(details in [`week5-6/`](week5-6/README.md))*

Event features are aggregated into a **per-user profile table** (1,000 users,
38 features), then scored by **Isolation Forest** and **LOF** — both
unsupervised (labels used only for evaluation). Detecting the 50 hidden
fraudulent users:

| Model | PR-AUC | ROC-AUC | recall@50 |
|---|---|---|---|
| **LOF** | **0.971** | **0.998** | **0.92** |
| Isolation Forest | 0.844 | 0.981 | 0.72 |

LOF catches **9 of 10 anomaly types at perfect recall**; the lone blind spot is
**structurers** (0.43) — fraud that hides *just under* thresholds and barely
deviates on aggregate statistics.

## Week 7–8 : Deep Sequence Modeling
*(details in [`week7-8/`](week7-8/README.md))*

An **LSTM autoencoder** trained on **normal users only** flags anomalies by
reconstruction error (worst-timestep). The honest result: it **loses** to the
classical baseline (PR-AUC **0.605** vs LOF's 0.971) — and stays there even
after tuning epochs and capacity. The anomalies are largely point/aggregate
patterns that a density method captures directly, so the simpler model wins.
But the AE earns one narrow victory: it catches **deposit-withdrawal cyclers
perfectly (1.00, vs Isolation Forest's 0.50)** — the inherently *sequential*
fraud an LSTM is built to model.

## Week 9 : Real-Time Streaming Pipeline
*(details in [`week9/`](week9/README.md))*

A **Redpanda (Kafka-compatible) broker** streams events through a **stateful
consumer** that scores each event in real time against a served IsolationForest
and emits **explainable alerts**. The served model is IsolationForest, not the
better-offline LOF — LOF can't score new points, so this is the deployable
choice (an honest offline-best vs online-servable tradeoff). A stateful
per-user aggregator reproduces the offline features **exactly** (0.000% parity).

Streaming all 50,000 events at the tuned threshold: **~0.93 alert precision**
(≈2 false positives), catching 25 of 50 fraudsters live — and each alert names
the contributing features (e.g. `failed_attempts` → brute-forcer,
`click_rate_per_min` → bot).

## Week 10 : FastAPI Serving Layer
*(code in [`api/`](api/); model notes in [`model_notes.md`](model_notes.md))*

A **FastAPI** service serves the trained model over HTTP. It loads the served
IsolationForest once at startup (shared `ForexGuardScorer` in
[`models/scorer.py`](models/scorer.py) — the same scorer the streaming consumer
uses) and exposes:

- **`GET /health`** → `{"status":"ok","model_loaded":true}` (HTTP 503 if the model
  failed to load).
- **`POST /score`** → send a user's 38 features; get back the anomaly score,
  severity (CRITICAL/HIGH/MEDIUM/LOW, calibrated to training-score percentiles),
  a verdict, plain-English **reasons**, and the top contributing features.
- **`/docs`** → auto-generated interactive Swagger UI.

Run it:
```bash
uvicorn api.main:app                 # then open http://127.0.0.1:8000/docs
python api/test_client.py            # sample /health + /score call
python -m pytest tests/test_api.py   # endpoint tests (health, score, 422, ordering)
```

A sample `POST /score` on a known fraudster returns `severity: CRITICAL`,
`verdict: ANOMALY`, with reasons like *"Unusual profit/loss pattern"* and the
top features that triggered it.

---

## Repository layout (weekwise) ↔ the spec's functional folders

The core work is organised **weekwise** (mentor-sanctioned). The spec's
recommended functional folders (`data/`, `models/`, `streaming/`, `api/`) all
exist too: `models/` and `api/` hold real code, while `data/` and `streaming/`
expose the spec-named entry points as thin re-export shims onto the weekwise
implementation (so the pipeline is reachable under either layout, with no
duplicated logic).

| Spec's functional folder | This repo |
|---|---|
| `data/generate_dataset.py`, `data/feature_engineering.py` | shims → `week3/generate_events.py`, `week4/feature_engineering.py` |
| `models/isolation_forest.py`, `lstm_autoencoder.py`, `scorer.py` | real code (`scorer.py`) + shims → `week5-6/`, `week7-8/` |
| `streaming/producer.py`, `consumer.py`, `stream_config.py` | shims → `week9/producer.py`, `consumer.py` + shared config |
| `api/main.py`, `schemas.py`, `test_client.py` | real code |

**Model artifacts** are **committed** (not gitignored): `models/isolation_forest.pkl`
(fitted scaler+model pipeline), `week9/artifacts/{model.joblib, scaler.joblib,
feature_cols.json}` (the served IsolationForest the API/consumer load), and
`week7-8/artifacts/{lstm_autoencoder.pt, lstm_scaler.pkl, lstm_threshold.pkl}`
(the LSTM autoencoder). They are small, and committing them lets the API and
streaming layer run immediately without a training step — everything is also
fully reproducible via the scripts above.

Notes: the Kafka topic is named **`events`** (the spec suggested `anomx-events`;
own name, documented here and aliased in `streaming/stream_config.py`). The LSTM
autoencoder uses a **sequence length of 40 events/user** (the spec suggested 10;
40 was chosen because the median user has ~50 events, so a longer window uses more
real history with minimal padding).

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · PyTorch · Kafka/Redpanda · FastAPI · Matplotlib · Seaborn · PyYAML

## Roadmap (and where this submission sits)

| Weeks | Topic | Status |
|---|---|---|
| 1–2 | Python, Git, Pandas, foundations | ✅ documented |
| 3 | Synthetic event generation | ✅ done |
| 4 | Feature engineering & EDA | ✅ done |
| 5–6 | Isolation Forest / LOF, evaluation | ✅ done |
| 7–8 | LSTM autoencoder, sequence modeling | ✅ done |
| 9 | Kafka / Redpanda real-time streaming | ✅ done |
| 10 | FastAPI serving, integration, demo | ✅ done |

---

The Week 3–4 scripts are adapted from the mentor's resource repo: I made them
standalone/runnable (the originals depended on files not shipped in that repo)
and generated all datasets and plots myself.
