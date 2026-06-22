import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """Encode a sequence to a latent vector, then reconstruct the whole sequence."""

    def __init__(self, n_features: int, hidden: int, latent: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.enc = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x):                      # x: (B, T, F)
        _, (h, _) = self.enc(x)                # h: (1, B, hidden)
        z = self.to_latent(h[-1])              # (B, latent)
        dec_in = self.from_latent(z)           # (B, hidden)
        dec_seq = dec_in.unsqueeze(1).repeat(1, self.seq_len, 1)  # (B, T, hidden)
        dec_out, _ = self.dec(dec_seq)
        return self.out(dec_out)               # (B, T, F)
