"""Synthetic dataset generation (spec-expected location).

The implementation lives in `week3/generate_events.py`; this module re-exports it
so the data pipeline is reachable under the spec's `data/` layout. Running it
produces the ~50,000-event labelled dataset.

Run:  python data/generate_dataset.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "week3_generate_events", str(Path(__file__).resolve().parents[1] / "week3" / "generate_events.py"))
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)

generate_dataset = _gen.generate_dataset


if __name__ == "__main__":
    generate_dataset()
