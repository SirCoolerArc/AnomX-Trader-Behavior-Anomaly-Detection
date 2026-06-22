import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common.io import load_config, resolve
from common.metrics import core_metrics, per_type_recall

CFG = load_config()
K = 50
PLOTS = Path(__file__).resolve().parent / "plots"
PLOTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

# Reuse classical scores for a single unified comparison table.
_spec = importlib.util.spec_from_file_location(
    "train_classical",
    str(Path(__file__).resolve().parents[1] / "week5-6" / "train_classical.py"))
train_classical = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(train_classical)


def main():
    # AE scores aligned to the per-user table by user id.
    d = np.load(resolve("data/ae_scores.npz"), allow_pickle=True)
    ae_scores = pd.Series(d["scores"], index=d["users"])

    df, classical = train_classical.compute_all_scores()
    df = df.set_index("user_id")
    ae_aligned = ae_scores.reindex(df.index).to_numpy()
    df = df.reset_index()

    all_scores = dict(classical)
    all_scores["LSTM-AE"] = ae_aligned
    y = df["is_anomalous"].to_numpy()

    rows = []
    for name, s in all_scores.items():
        m = core_metrics(y, s, K); m["model"] = name
        rows.append(m)
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(PLOTS / "unified_metrics.csv")
    print("\n=== Unified comparison (per-user) ===")
    print(table.round(3).to_string())

    # Per-type recall for every model, side by side.
    ptr = pd.DataFrame({name: per_type_recall(df, s, K) for name, s in all_scores.items()})
    ptr.to_csv(PLOTS / "per_type_recall_all.csv")
    print(f"\nPer-anomaly-type recall@{K} by model:")
    print(ptr.round(2).to_string())

    fig, ax = plt.subplots(figsize=(9, 6))
    ptr.plot.barh(ax=ax)
    ax.set_title(f"Per-anomaly-type recall@{K} by model")
    ax.set_xlabel("recall")
    fig.savefig(PLOTS / "per_type_recall_all.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
