# Week 5–6 : Classical Anomaly Detection

With behavioural features built (Week 4), this module trains the first actual
detection models and—crucially—**evaluates** them against the ground-truth
labels. The goal is no longer "make a feature"; it's "how well can we actually
catch the 50 fraudulent users hidden among 1,000?"

**Run it:**
```bash
python -m common.build_user_features     # -> data/user_features.csv (per-user table)
python "week5-6/train_classical.py"      # fit IsolationForest + LOF
python "week5-6/evaluate.py"             # metrics + plots
```

---

## From events to users

Anomaly labels exist per-event, but the natural unit of fraud here is the
**user**. `common/build_user_features.py` collapses the 50,000 event rows into
**one profile row per user** (1,000 rows, 38 numeric features): aggregates like
mean/max/std trade volume, max burst counts, max unique countries/IPs/devices,
total failed logins, withdrawal-ratio extremes, z-score peaks, and per-event-type
counts. A user is labelled anomalous if *any* of their events is.

## The models

- **Isolation Forest** — isolates points with random splits; anomalies need
  fewer splits to isolate, so they get higher scores.
- **Local Outlier Factor (LOF)** — compares each user's local density to their
  neighbours'; users in sparse regions of feature space score as outliers.

Both are **unsupervised**: they never see a label during `.fit()`. The labels
are used **only** for evaluation. (An assertion in `train_classical.py` guards
against any label column leaking into the feature matrix.) Scores are oriented so
that **higher = more anomalous** for every model.

## Results

Evaluated on all 1,000 users (50 truly anomalous):

| Model | PR-AUC | ROC-AUC | recall@50 |
|---|---|---|---|
| **LOF** | **0.971** | **0.998** | **0.92** |
| Isolation Forest | 0.844 | 0.981 | 0.72 |

**LOF wins clearly.** At a budget of 50 flagged users (recall@50), LOF recovers
46 of the 50 true anomalies. PR-AUC is the honest headline here because the
problem is so imbalanced (5% positives) — ROC-AUC looks near-perfect for both
models but flatters them; PR-AUC separates the two.

![PR curves](plots/pr_curves_classical.png)

## Per-anomaly-type recall — where the catch fails

Breaking LOF's recall@50 down by the 10 injected fraud patterns is the most
revealing view:

| Anomaly type | LOF recall |
|---|---|
| bot_trader, brute_forcer, consistent_winner, deposit_withdrawal_cycler, device_switcher, dormant_withdrawer, ip_hopper, kyc_manipulator, wash_trader | **1.00** |
| **structurer** | **0.43** |

LOF catches **9 of 10 anomaly types perfectly**, but only 43% of
**structurers**. That makes sense: a structurer makes many deposits *just under*
a reporting threshold — behaviour that looks almost normal on aggregate
statistics (the amounts are small and consistent). They don't blow out trade
volume, burst counts, or login diversity the way the other patterns do, so they
sit close to the normal cloud in feature space. **Structuring is the hardest
pattern to detect**, and it stays hard for every model we try.

![Per-type recall](plots/per_type_recall_classical.png)

## Takeaways

- Evaluation, not just training, is the point — and PR-AUC is the metric that
  tells the truth on imbalanced fraud data.
- A density-based method (LOF) beats a tree-based one (Isolation Forest) here,
  because the anomalies form tight, low-density pockets that LOF's neighbourhood
  view captures well.
- The per-type breakdown turns a single number into an actionable finding:
  *structuring* is the blind spot to address next.

In Week 7–8 we ask whether a deep sequence model can beat this strong classical
baseline.
