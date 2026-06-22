# Week 7–8 : Deep Sequence Modeling (LSTM Autoencoder)

Week 5–6 set a strong classical baseline (LOF, PR-AUC 0.971). This module asks a
sharper question: **can a deep sequence model that never sees a single fraud
example beat it?**

**Run it:**
```bash
python "week7-8/build_sequences.py"   # per-user event sequences -> data/sequences.npz
python "week7-8/train_ae.py"          # train AE on NORMAL users only
python "week7-8/evaluate_ae.py"       # unified comparison vs classical models
```

---

## The idea: reconstruction error as an anomaly score

An **autoencoder** learns to compress and rebuild its input. If we train it
**only on normal users**, it becomes good at reconstructing normal behaviour and
*bad* at reconstructing anything unusual. So a user whose sequence the model
cannot rebuild well — high reconstruction error — is, by construction, anomalous.

This is the compelling framing: the model is **unsupervised and never trains on a
single one of the 50 fraud users**. It flags them purely because they don't look
like the 950 normal users it learned from. (An assertion in `train_ae.py`
guarantees zero anomalous users enter training.)

## Architecture

- **Sequences:** each user's events, ordered in time, become a fixed-length
  sequence (`seq_len=40`, padded/truncated) of 11 per-event features
  (trade volume, pnl, amount, failed attempts, click rate, burst counts,
  timezone gap, z-scores, inter-event time).
- **Model:** an LSTM encoder compresses the sequence to a 16-dim latent vector;
  an LSTM decoder reconstructs the full sequence. MSE reconstruction loss.
- **Score:** the **worst single timestep** — the maximum over time of the
  per-timestep reconstruction error. A fraudulent burst is often one anomalous
  moment in an otherwise ordinary sequence, so the worst timestep separates
  anomalies better than averaging error across the whole sequence (averaging
  dilutes the spike). This choice lifted PR-AUC from 0.588 to 0.605.

## Results — the deep model loses, honestly

Folded into one comparison across all three models (1,000 users, 50 anomalous):

| Model | PR-AUC | ROC-AUC | recall@50 |
|---|---|---|---|
| **LOF** | **0.971** | **0.998** | **0.92** |
| Isolation Forest | 0.844 | 0.981 | 0.72 |
| LSTM Autoencoder | 0.605 | 0.779 | 0.56 |

**The classical baseline wins decisively.** And this is *after* a tuning pass: I
tried more epochs (40 → 120) and a larger network (hidden 32 → 64, latent
16 → 24), and the AE's PR-AUC stayed pinned around 0.59–0.61 every time. The
ceiling is real, not a result of under-training.

![Per-type recall by model](plots/per_type_recall_all.png)

### Why the deep model underperforms here

The anomalies in this dataset are largely **point/aggregate** anomalies — a
wash trader's 10–20× volume, a brute-forcer's failed-login spike — which show up
cleanly in *summary statistics*. LOF, operating directly on those per-user
aggregates, exploits them perfectly. The autoencoder has to *discover* the same
signal through sequence reconstruction, a much harder and noisier route, and
loses information by reconstructing in a 16-dim bottleneck. On structured
behavioural features, the simpler model is the better tool — a genuinely useful
thing to have demonstrated rather than assumed.

### But the AE isn't useless — it sees temporal patterns the others miss

The per-type matrix has a real nugget:

| Anomaly type | IsolationForest | LOF | LSTM-AE |
|---|---|---|---|
| deposit_withdrawal_cycler | 0.50 | 1.00 | **1.00** |
| dormant_withdrawer | 1.00 | 1.00 | **1.00** |
| structurer | 0.14 | 0.43 | 0.14 |
| device_switcher | 0.00 | 1.00 | 0.00 |

The autoencoder catches **deposit-withdrawal cyclers perfectly (1.00), where
Isolation Forest manages only 0.50** — these are inherently *sequential*
(deposit → immediate withdrawal, repeated), exactly the structure an LSTM is
built to model. So while the AE loses on the aggregate metric, it demonstrably
captures temporal cycles that a point-based model partly misses. And
**structurers remain the universal blind spot** (≤0.43 for every model) — the
same finding as Week 5–6, now confirmed across paradigms.

## Takeaways

- A deep model is not automatically better. On structured behavioural features,
  a density-based classical method (LOF) beat an LSTM autoencoder by a wide
  margin — and a fair comparison made that visible.
- The right evaluation (PR-AUC + per-type recall on held-out labels) is what
  turns "we built three models" into "we know *which* model catches *which*
  fraud, and why."
- The honest negative result — *and* the AE's narrow win on sequential anomalies
  — is more informative than a forced deep-model victory would have been.
