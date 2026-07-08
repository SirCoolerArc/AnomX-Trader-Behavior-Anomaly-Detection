"""Assert ForexGuardScorer reproduces the existing consumer scoring math."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import pandas as pd

from common.io import load_config, resolve
from models.scorer import ForexGuardScorer

CFG = load_config()
sc = ForexGuardScorer()

# Take a real anomalous user's feature row and score it two ways.
df = pd.read_csv(resolve(CFG["modeling"]["user_features_path"]))
feat = json.loads((resolve(CFG["streaming"]["artifacts_dir"]) / "feature_cols.json").read_text())
row = df[df["is_anomalous"] == 1].iloc[0]
features = {c: row[c] for c in feat}

vec = sc._vector(features)
# Reference math (identical to week9/consumer.anomaly_score)
Xs = sc.scaler.transform(vec.reshape(1, -1))
ref = float(-sc.model.score_samples(Xs)[0])
got = sc.anomaly_score(vec)
assert abs(got - ref) < 1e-9, (got, ref)

out = sc.score(features, user_id=row["user_id"], event_type="trade")
assert set(out) >= {"anomaly_score", "severity", "verdict", "reasons", "top_features"}
assert out["severity"] in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
assert len(out["top_features"]) == 3
print(f"OK: scorer parity {got:.4f}; severity={out['severity']}; reasons={out['reasons']}")
