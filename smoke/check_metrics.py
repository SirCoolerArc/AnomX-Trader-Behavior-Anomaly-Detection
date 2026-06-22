"""Sanity-check metrics on a trivially separable toy case."""
import numpy as np
from common.metrics import core_metrics, recall_at_k

y = np.array([0, 0, 0, 1, 1])
perfect = np.array([0.1, 0.2, 0.3, 0.9, 0.95])  # anomalies score highest
m = core_metrics(y, perfect, k=2)
assert m["pr_auc"] > 0.99, m
assert m["roc_auc"] > 0.99, m
assert recall_at_k(y, perfect, 2) == 1.0
print("OK: metrics behave on toy separable case", m)
