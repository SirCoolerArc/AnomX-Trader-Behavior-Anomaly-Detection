# Model Notes

## 1. Why is an unsupervised approach preferred for this problem?

Fraud is rare (50 of 1,000 users, 5%) and open-ended. A supervised classifier
trained on 50 positives would overfit and could only recognise fraud shaped like
its training labels. Unsupervised anomaly detection learns "normal" from the data
and flags anything that deviates -- including novel patterns -- and needs no clean
fraud labels at serve time, which is the realistic production setting. Labels here
are used only for evaluation, never in any model's fit.

## 2. Advantage of the LSTM Autoencoder over Isolation Forest for sequential data

Isolation Forest scores a static per-user feature snapshot; it has no notion of
event order. The LSTM autoencoder consumes the user's ordered event sequence, so
it can model temporal patterns -- e.g. deposit-then-immediate-withdrawal cycling --
that only reveal themselves in sequence. In this project the AE was the only model
to catch `deposit_withdrawal_cycler` at perfect recall (1.00 vs Isolation Forest's
0.50), which is exactly its sequential advantage showing through.

On this dataset the AE nonetheless underperformed on aggregate PR-AUC (0.605 vs
LOF 0.971 / IF 0.844), because most injected anomalies are point/aggregate
patterns (huge volume, high click rate) that surface cleanly in summary statistics
the density models read directly. The mentor noted that on a more sequence-heavy
dataset the AE outperforms LOF -- consistent with the AE's sequential strength; the
ranking is dataset-dependent, not a fixed verdict on deep vs classical.

## 3. What does the reconstruction-error threshold represent, and how was it chosen?

The autoencoder trains only on normal users, so it reconstructs normal behaviour
well and anomalous behaviour poorly. Reconstruction error (worst-timestep MSE) is
therefore the anomaly score: high error = "does not look normal". The decision
threshold is chosen from the score distribution -- an operating point on the
precision/recall curve -- rather than an absolute constant, so it adapts to the
error scale the trained model produces.

## Which model is served, and why

The API and streaming layer serve the **Isolation Forest**, not LOF (the best
offline model at 0.971 PR-AUC) and not the LSTM. Reason: LOF is *transductive* --
scikit-learn's default LOF only scores the points it was fit on and cannot score a
new, unseen event, because its outlier factors are defined relative to
training-set neighbourhood densities. A serving endpoint scores new points, so LOF
is structurally un-servable here. Isolation Forest is *inductive* -- it scores any
new point via `score_samples` -- making it the deployable choice. This is the
offline-best vs online-servable trade-off, made deliberately. (Mentor approved
serving the Isolation Forest.)

## Severity thresholds (calibration)

The served Isolation Forest anomaly scores sit in ~0.36-0.67 (not the 0-10 scale
of the spec's illustrative example), so severities are calibrated to percentiles
of the training-score distribution:

| Severity | Cutoff | Training percentile |
|---|---|---|
| CRITICAL | >= 0.60 | ~ p99 |
| HIGH | >= 0.46 | ~ p95 |
| MEDIUM | >= 0.437 | ~ p90 |
| LOW | < 0.437 | below p90 |

`is_anomaly` is true at HIGH or above (score >= 0.46). These cutoffs live in
`configs/config.yaml` under `serving:` and can be retuned to an operator's alert
budget.
