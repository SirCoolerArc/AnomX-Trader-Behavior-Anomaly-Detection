"""Isolation Forest entry points (spec-required file location).

The training/scoring implementation lives in the weekwise files; this module
re-exports it so the model code is reachable under models/ as the spec expects.
"""
import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(_ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Training + per-user scoring (fit IsolationForest + LOF, return scores).
train_classical = _load("train_classical", "week5-6/train_classical.py")
compute_all_scores = train_classical.compute_all_scores
scores_isolation_forest = train_classical.scores_isolation_forest

# Artifact export (persist the served IsolationForest + scaler).
export_model = _load("export_model", "week9/export_model.py")
export_artifacts = export_model.main
