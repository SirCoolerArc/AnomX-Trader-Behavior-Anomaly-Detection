import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.util, torch

_spec = importlib.util.spec_from_file_location(
    "lstm_autoencoder", str(Path(__file__).resolve().parents[1] / "week7-8" / "lstm_autoencoder.py"))
mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mod)

m = mod.LSTMAutoencoder(n_features=11, hidden=32, latent=16, seq_len=40)
x = torch.randn(8, 40, 11)
out = m(x)
assert out.shape == x.shape, out.shape
print("OK: autoencoder forward returns matching shape", tuple(out.shape))
