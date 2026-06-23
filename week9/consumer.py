import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import joblib
import numpy as np
from kafka import KafkaConsumer, KafkaProducer

from common.io import load_config, resolve, log
from common.online_features import UserAggregator

CFG = load_config()
S = CFG["streaming"]
ART = resolve(S["artifacts_dir"])


def load_artifacts():
    model = joblib.load(ART / "model.joblib")
    scaler = joblib.load(ART / "scaler.joblib")
    feat_cols = json.loads((ART / "feature_cols.json").read_text())
    return model, scaler, feat_cols


def anomaly_score(model, scaler, vec):
    Xs = scaler.transform(np.array(vec, dtype=float).reshape(1, -1))
    return float(-model.score_samples(Xs)[0])


def top_contributors(feat_cols, vec, scaler, k=3):
    """The features furthest above this user's training-set mean (in std units)."""
    z = (np.array(vec, dtype=float) - scaler.mean_) / np.sqrt(scaler.var_ + 1e-9)
    idx = np.argsort(z)[::-1][:k]
    return [(feat_cols[i], round(float(z[i]), 2)) for i in idx]


def main(max_events=None):
    model, scaler, feat_cols = load_artifacts()
    agg = UserAggregator(feat_cols)
    consumer = KafkaConsumer(
        S["events_topic"],
        bootstrap_servers=S["bootstrap_servers"],
        auto_offset_reset="earliest",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        consumer_timeout_ms=8000,
    )
    producer = KafkaProducer(
        bootstrap_servers=S["bootstrap_servers"],
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    thr = S["anomaly_threshold"]
    alerted = set()
    n = 0
    log("consumer", f"scoring stream; threshold={thr}")
    for msg in consumer:
        event = msg.value
        uid = agg.update(event)
        score = anomaly_score(model, scaler, agg.vector(uid))
        if score > thr and uid not in alerted:
            alerted.add(uid)
            alert = {
                "user_id": uid,
                "score": round(score, 4),
                "triggered_on_event": event.get("event_type"),
                "top_features": top_contributors(feat_cols, agg.vector(uid), scaler),
            }
            producer.send(S["alerts_topic"], value=alert)
            log("ALERT", json.dumps(alert))
        n += 1
        if max_events and n >= max_events:
            break
    producer.flush()
    log("consumer", f"processed {n} events; {len(alerted)} unique users alerted")
    return alerted


if __name__ == "__main__":
    main()
