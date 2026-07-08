"""Endpoint tests using FastAPI's TestClient.

The client is provided via a fixture that enters TestClient as a context
manager, which is what triggers the app's lifespan startup (loading the model).
A bare module-level TestClient(app) would skip lifespan and leave the model
unloaded, so scoring would return 503.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from common.io import load_config, resolve
from api.main import app

CFG = load_config()
FEAT = json.loads((resolve(CFG["streaming"]["artifacts_dir"]) / "feature_cols.json").read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # context manager -> runs lifespan (loads model)
        yield c


def _sample(anomalous=True):
    df = pd.read_csv(resolve(CFG["modeling"]["user_features_path"]))
    row = df[df["is_anomalous"] == (1 if anomalous else 0)].iloc[0]
    body = {"user_id": str(row["user_id"]), "event_type": "trade"}
    body.update({c: float(row[c]) for c in FEAT})
    return body


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_score_anomalous_user(client):
    r = client.post("/score", json=_sample(anomalous=True))
    assert r.status_code == 200
    body = r.json()
    assert body["severity"] in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
    assert isinstance(body["reasons"], list) and body["reasons"]
    assert len(body["top_features"]) == 3
    assert set(body["top_features"][0]) == {"feature", "raw_value", "scaled_value"}


def test_score_missing_field_422(client):
    bad = _sample()
    bad.pop("n_events")  # drop a required feature
    r = client.post("/score", json=bad)
    assert r.status_code == 422


def test_anomalous_scores_higher_than_normal(client):
    a = client.post("/score", json=_sample(anomalous=True)).json()["anomaly_score"]
    n = client.post("/score", json=_sample(anomalous=False)).json()["anomaly_score"]
    assert a > n, (a, n)
