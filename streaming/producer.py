"""Streaming producer (spec-expected location).

The producer implementation lives in `week9/producer.py`; this module re-exports
it so the pipeline is reachable under the spec's `streaming/` layout. It replays
the engineered event stream into the Redpanda/Kafka events topic.

Run:  python streaming/producer.py [limit]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "week9_producer", str(Path(__file__).resolve().parents[1] / "week9" / "producer.py"))
_producer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_producer)

main = _producer.main   # main(limit=None): replays features.csv -> events topic


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)
