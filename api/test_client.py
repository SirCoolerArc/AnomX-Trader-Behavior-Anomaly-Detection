"""Manual smoke client: start the server, then run this to hit /health and /score.

    uvicorn api.main:app        # in one terminal
    python api/test_client.py   # in another
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import pandas as pd
import requests

from common.io import load_config, resolve

CFG = load_config()
BASE = "http://127.0.0.1:8000"
FEAT = json.loads((resolve(CFG["streaming"]["artifacts_dir"]) / "feature_cols.json").read_text())


def sample_anomalous():
    df = pd.read_csv(resolve(CFG["modeling"]["user_features_path"]))
    row = df[df["is_anomalous"] == 1].iloc[0]
    body = {"user_id": str(row["user_id"]), "event_type": "withdrawal"}
    body.update({c: float(row[c]) for c in FEAT})
    return body


def main():
    print("GET /health ->", requests.get(f"{BASE}/health").json())
    r = requests.post(f"{BASE}/score", json=sample_anomalous())
    print("POST /score ->")
    print(json.dumps(r.json(), indent=2))


if __name__ == "__main__":
    main()
