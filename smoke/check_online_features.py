"""Assert online UserAggregator reproduces the offline per-user feature row."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import pandas as pd

from common.io import load_config, resolve
from common.online_features import UserAggregator

CFG = load_config()
feat_cols = json.loads((resolve(CFG["streaming"]["artifacts_dir"]) / "feature_cols.json").read_text())

events = pd.read_csv(resolve(CFG["streaming"]["source_path"]))
events["timestamp"] = pd.to_datetime(events["timestamp"])
events = events.sort_values(["user_id", "timestamp"])

offline = pd.read_csv(resolve(CFG["modeling"]["user_features_path"])).set_index("user_id")

agg = UserAggregator(feat_cols)
for row in events.to_dict("records"):
    agg.update(row)

sample = list(offline.index)[::50]
max_diff = 0.0
worst = None
for uid in sample:
    online_vec = np.array(agg.vector(uid), dtype=float)
    offline_vec = offline.loc[uid, feat_cols].to_numpy(dtype=float)
    denom = np.maximum(np.abs(offline_vec), 1.0)
    rel = np.abs(online_vec - offline_vec) / denom
    if rel.max() > max_diff:
        max_diff = rel.max()
        worst = (uid, feat_cols[int(rel.argmax())], online_vec[int(rel.argmax())], offline_vec[int(rel.argmax())])

assert max_diff < 0.01, f"online/offline parity off by {max_diff:.4f} at {worst}"
print(f"OK: online features match offline within {max_diff*100:.3f}% over {len(sample)} users")
