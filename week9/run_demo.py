import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util
import pandas as pd

from common.io import load_config, resolve, log

CFG = load_config()


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(resolve(rel)))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(limit=20000):
    producer = _load("producer", "week9/producer.py")
    consumer = _load("consumer", "week9/consumer.py")

    log("demo", f"streaming {limit} events...")
    producer.main(limit)
    alerted = consumer.main()

    users = pd.read_csv(resolve(CFG["modeling"]["user_features_path"]))
    truth = set(users[users["is_anomalous"] == 1]["user_id"])
    hits = alerted & truth
    log("demo", f"alerted users: {len(alerted)}")
    log("demo", f"  truly anomalous among them: {len(hits)} / {len(alerted)}")
    log("demo", f"  of all {len(truth)} anomalous users, caught: {len(hits)}")
    if alerted:
        precision = len(hits) / len(alerted)
        log("demo", f"  alert precision: {precision:.2f}")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    main(lim)
