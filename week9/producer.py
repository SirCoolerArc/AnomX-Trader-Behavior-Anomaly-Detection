import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
import math
import pandas as pd
from kafka import KafkaProducer

from common.io import load_config, resolve, log

CFG = load_config()
S = CFG["streaming"]


def clean(v):
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def main(limit=None):
    df = pd.read_csv(resolve(S["source_path"]))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    if limit:
        df = df.head(limit)

    producer = KafkaProducer(
        bootstrap_servers=S["bootstrap_servers"],
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8"),
    )
    delay = S["replay_delay_sec"]
    n = 0
    for row in df.to_dict("records"):
        row = {k: clean(v) for k, v in row.items()}
        row["timestamp"] = str(row["timestamp"])
        producer.send(S["events_topic"], key=row["user_id"], value=row)
        n += 1
        if delay:
            time.sleep(delay)
        if n % 5000 == 0:
            log("producer", f"sent {n} events")
    producer.flush()
    log("producer", f"done: streamed {n} events to '{S['events_topic']}'")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(lim)
