import numpy as np
from common.io import resolve

d = np.load(resolve("data/sequences.npz"), allow_pickle=True)
X, y = d["X"], d["y"]
assert X.ndim == 3, X.shape
assert X.shape[0] == len(y) == 1000, X.shape
assert X.shape[1] == 40, "seq_len mismatch"
assert int(y.sum()) == 50, f"expected 50 positives, got {int(y.sum())}"
assert not np.isnan(X).any(), "no NaNs in sequences"
print("OK: sequence tensor invariants hold", X.shape)
