import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.util

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common.io import load_config, resolve, log

_spec = importlib.util.spec_from_file_location(
    "lstm_autoencoder", str(Path(__file__).resolve().parent / "lstm_autoencoder.py"))
ae_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ae_mod)

CFG = load_config()
M = CFG["modeling"]
torch.manual_seed(M["random_seed"]); np.random.seed(M["random_seed"])
SCORES_PATH = resolve("data/ae_scores.npz")
# LSTM serving artifacts (alongside the sequence scaler saved by build_sequences).
ART_DIR = resolve("week7-8/artifacts")
WEIGHTS_PATH = ART_DIR / "lstm_autoencoder.pt"
THRESHOLD_PATH = ART_DIR / "lstm_threshold.pkl"


def load():
    d = np.load(resolve("data/sequences.npz"), allow_pickle=True)
    return d["X"].astype("float32"), d["y"].astype("int64"), d["users"]


def train_and_score():
    X, y, users = load()
    X_t = torch.from_numpy(X)

    # Train ONLY on normal users (label 0). Assert no positives leak in.
    normal_idx = np.where(y == 0)[0]
    assert y[normal_idx].sum() == 0, "training set must contain zero anomalies"
    train_X = X_t[normal_idx]
    log("train_ae", f"Training on {len(normal_idx)} normal users (0 anomalies).")

    model = ae_mod.LSTMAutoencoder(
        n_features=X.shape[2], hidden=M["ae_hidden"],
        latent=M["ae_latent"], seq_len=X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=M["ae_lr"])
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(TensorDataset(train_X), batch_size=M["ae_batch_size"], shuffle=True)

    losses = []
    model.train()
    for ep in range(M["ae_epochs"]):
        tot = 0.0
        for (xb,) in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        ep_loss = tot / len(train_X)
        losses.append(ep_loss)
        if ep % 5 == 0 or ep == M["ae_epochs"] - 1:
            log("train_ae", f"epoch {ep:3d}  loss={ep_loss:.5f}")

    # Per-user reconstruction error over ALL users = anomaly score.
    # Score = the single worst-reconstructed timestep (max over time of the
    # per-timestep mean-squared error). A fraudulent burst is often one
    # anomalous moment in an otherwise normal sequence, so the worst timestep
    # separates anomalies slightly better than averaging error across the
    # whole sequence (which dilutes that spike).
    model.eval()
    with torch.no_grad():
        recon = model(X_t)
        per_step_mse = ((recon - X_t) ** 2).mean(dim=2)   # (N, T)
        err = per_step_mse.max(dim=1).values.numpy()       # (N,)

    np.savez(SCORES_PATH, scores=err, y=y, users=users)

    # --- Persist the served-LSTM artifacts (spec: .pt weights + threshold) ---
    # Threshold = 95th percentile of the reconstruction error over all users, i.e.
    # "flag the worst ~5%". A percentile operating point adapts to the model's own
    # error scale rather than a hard-coded constant (see model_notes.md).
    threshold = float(np.percentile(err, 95))
    ART_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    joblib.dump({"threshold": threshold,
                 "seq_len": X.shape[1],
                 "n_features": X.shape[2],
                 "hidden": M["ae_hidden"],
                 "latent": M["ae_latent"]},
                THRESHOLD_PATH)

    log("train_ae", f"Saved scores -> {SCORES_PATH}. "
                    f"first_loss={losses[0]:.5f} last_loss={losses[-1]:.5f}")
    log("train_ae", f"Saved LSTM weights -> {WEIGHTS_PATH}")
    log("train_ae", f"Saved threshold ({threshold:.5f}, p95) -> {THRESHOLD_PATH}")
    return losses, err, y


if __name__ == "__main__":
    losses, err, y = train_and_score()
    assert losses[-1] < losses[0], "training loss did not decrease"
    print("OK: AE trained, loss decreased "
          f"{losses[0]:.4f} -> {losses[-1]:.4f}")
