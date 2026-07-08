import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from kafka import KafkaConsumer, KafkaProducer

from common.io import load_config, resolve, log
from common.online_features import UserAggregator
from models.scorer import ForexGuardScorer

CFG = load_config()
S = CFG["streaming"]


def main(max_events=None):
    scorer = ForexGuardScorer()
    agg = UserAggregator(scorer.feature_cols)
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
        vec = np.array(agg.vector(uid), dtype=float)
        score = scorer.anomaly_score(vec)
        if score > thr and uid not in alerted:
            alerted.add(uid)
            result = scorer.score(
                {c: v for c, v in zip(scorer.feature_cols, vec)},
                user_id=uid, event_type=event.get("event_type"))
            producer.send(S["alerts_topic"], value=result)
            log("ALERT", json.dumps({"user_id": uid,
                                     "score": result["anomaly_score"],
                                     "severity": result["severity"],
                                     "reasons": result["reasons"]}))
        n += 1
        if max_events and n >= max_events:
            break
    producer.flush()
    log("consumer", f"processed {n} events; {len(alerted)} unique users alerted")
    return alerted


if __name__ == "__main__":
    main()
