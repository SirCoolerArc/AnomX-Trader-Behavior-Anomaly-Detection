"""Streaming consumer (spec-expected location).

The consumer implementation lives in `week9/consumer.py`; this module re-exports
it so the pipeline is reachable under the spec's `streaming/` layout. It subscribes
to the events topic, scores each event with the shared `ForexGuardScorer`, and
prints/publishes an alert for every event flagged anomalous.

Run:  python streaming/consumer.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "week9_consumer", str(Path(__file__).resolve().parents[1] / "week9" / "consumer.py"))
_consumer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_consumer)

main = _consumer.main   # main(max_events=None): consume, score, alert


if __name__ == "__main__":
    main()
