"""LSTM autoencoder entry points (spec-required file location).

Re-exports the model class and training entry point from the weekwise files.
"""
import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(_ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_ae = _load("lstm_autoencoder_impl", "week7-8/lstm_autoencoder.py")
LSTMAutoencoder = _ae.LSTMAutoencoder

_train = _load("train_ae", "week7-8/train_ae.py")
train_and_score = _train.train_and_score
