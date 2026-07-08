"""Feature engineering (spec-expected location).

The implementation lives in `week4/feature_engineering.py`; this module re-exports
it so the data pipeline is reachable under the spec's `data/` layout. Running it
turns the raw events into the engineered feature set (features.csv).

Run:  python data/feature_engineering.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "week4_feature_engineering", str(Path(__file__).resolve().parents[1] / "week4" / "feature_engineering.py"))
_fe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fe)

build_features = _fe.build_features
run_feature_pipeline = _fe.run_feature_pipeline


if __name__ == "__main__":
    run_feature_pipeline()
