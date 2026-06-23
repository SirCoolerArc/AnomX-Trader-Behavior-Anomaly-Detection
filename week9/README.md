# Week 9 : Real-Time Streaming Detection Pipeline

Weeks 5–8 built and benchmarked anomaly models **offline**, on a static CSV.
This week makes AnomX's core promise real: a **streaming pipeline** that scores
trader activity event-by-event as it arrives and raises explainable fraud alerts
in real time.

**Run it:**
```bash
docker compose up -d                     # start the Redpanda (Kafka) broker
python "week9/export_model.py"           # persist the served model + scaler
python "week9/run_demo.py" 50000         # stream events, score live, report alerts
```

---

## Architecture

```
week4/features.csv ──► producer.py ──► [Redpanda topic: events] ──► consumer.py
  (engineered event stream)                                          │  stateful per-user
                                                                     │  feature aggregator
                                                                     │  + served IsolationForest
                                                                     ▼
                                                          score every event in real time
                                                                     │
                                                         score > threshold (0.62)?
                                                                     ▼
                                                  [Redpanda topic: alerts] ──► printed + logged
```

- **Broker:** [Redpanda](https://redpanda.com/) — a Kafka-API-compatible
  streaming platform — running in Docker (`docker-compose.yml`), single node.
- **Client:** `kafka-python`, two topics: `events` (ingest) → `alerts` (output).
- **Producer** ([producer.py](producer.py)) replays the 50,000 engineered events
  in timestamp order as JSON messages keyed by `user_id`.
- **Consumer** ([consumer.py](consumer.py)) is **stateful**: it keeps a running
  per-user feature profile, updates it on every event, re-scores that user with
  the served model, and emits an explainable alert when the score crosses the
  threshold.

## Why IsolationForest is served (not LOF)

LOF won the Week 5–6 benchmark (PR-AUC 0.971), so why serve the weaker
IsolationForest (0.844) here?

**Because LOF cannot score new points.** It is a memory-based method that only
assigns outlier factors to its *training set* — it has no `predict` /
`score_samples` for unseen data, so it cannot score a user as their events
stream in. IsolationForest is a trained model with real inference on new feature
vectors, making it the **deployable** choice for online scoring.

This is the classic *offline-best vs online-servable* tradeoff that real ML
systems face constantly. The model + `StandardScaler` are persisted with joblib
([export_model.py](export_model.py)) and loaded by the consumer at startup —
genuine model-serving from artifacts.

## Stateful feature parity (the hard part)

The served model was trained on **per-user aggregate** features, but a stream is
**per-event**. The consumer's [`UserAggregator`](../common/online_features.py)
maintains incremental running statistics (count/sum/sum-of-squares → mean/std,
plus running max/min and event-type counts) that reproduce the offline feature
table exactly.

"Exactly" is not a figure of speech: the parity smoke test
([check_online_features.py](../smoke/check_online_features.py)) replays each
user's full history through the aggregator and asserts the online vector matches
the offline row — it passes at **0.000% difference**. Without this, the served
model would score noise.

## Results — it detects real fraud, in real time

Streaming all 50,000 events with the alert threshold at **0.62**:

| Metric | Value |
|---|---|
| Users alerted | 27 |
| Truly anomalous among them | 25 |
| **Alert precision** | **≈0.93** |
| Anomalous users caught | 25 / 50 (recall 0.50) |

Only ~2 false positives across the whole stream — the alerts concentrate sharply
on real fraud. (Lowering the threshold trades precision for recall: at 0.58,
recall rises to ~0.64 but precision drops to ~0.57; at 0.55 the alert stream
floods. 0.62 sits at the high-precision knee.) Recall is naturally lower than the
offline benchmark because the stream scores users **incrementally** — a user can
only be flagged once their profile has built up enough signal, exactly like a
real monitoring system.

## Explainable alerts

Every alert carries the **top contributing features** (how many standard
deviations above the norm each is), which map cleanly onto the injected fraud
types. Real alerts from a run:

```json
{"user_id": "USER_0044", "score": 0.669, "triggered_on_event": "login",
 "top_features": [["rolling_failed_attempts_5_max", 13.95],
                  ["failed_attempts_sum", 13.48], ["burst_count_5min_mean", 11.99]]}
   → a brute_forcer: escalating failed logins.

{"user_id": "USER_0041", "score": 0.6514, "triggered_on_event": "session",
 "top_features": [["click_rate_per_min_mean", 23.82],
                  ["click_rate_per_min_max", 15.55], ["burst_count_30min_mean", 10.78]]}
   → a bot_trader: inhuman click rate.

{"user_id": "USER_0022", "score": 0.6534, "triggered_on_event": "login",
 "top_features": [["timezone_gap_hours_max", 14.51],
                  ["burst_count_5min_mean", 12.45], ["unique_ips_last_10_logins_max", 10.23]]}
   → an ip_hopper: impossible travel across IPs.
```

The explanation is not generic — it names the behaviour that triggered the flag,
which is exactly what a compliance analyst needs to act. This previews the
"explainable alerts" goal of the full project.

## Takeaways

- A working real-time pipeline (Kafka-compatible broker → stateful scoring →
  alert stream) turns AnomX from an offline benchmark into the "near real-time
  detection engine" the project set out to build.
- The interesting engineering was **serving discipline**: choosing the deployable
  model over the best offline one, and proving online/offline feature parity so
  the served model scores meaningfully.
- High-precision real-time alerting (~0.93) with explanations that pinpoint the
  fraud type is the shape of a real monitoring system.

> Scope: single broker, single partition, at-least-once — the right altitude for
> a learning artifact. Consumer groups, partitioning, and exactly-once semantics
> are deliberately out of scope.
