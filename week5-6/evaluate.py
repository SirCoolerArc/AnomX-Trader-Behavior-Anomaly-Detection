import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve

from common.io import resolve, log
from common.metrics import core_metrics, per_type_recall

# Import scoring from the hyphenated-folder sibling module by path.
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "train_classical", str(Path(__file__).resolve().parent / "train_classical.py"))
train_classical = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_classical)

PLOTS = Path(__file__).resolve().parent / "plots"
PLOTS.mkdir(exist_ok=True)
K = 50

sns.set_theme(style="whitegrid")


def main():
    df, scores = train_classical.compute_all_scores()
    y = df["is_anomalous"].to_numpy()

    rows = []
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, s in scores.items():
        m = core_metrics(y, s, K)
        m["model"] = name
        rows.append(m)
        prec, rec, _ = precision_recall_curve(y, s)
        ax.plot(rec, prec, label=f"{name} (PR-AUC={m['pr_auc']:.3f})")
        log("evaluate", f"{name}: {m}")
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_title("Per-user PR curves — classical models"); ax.legend()
    fig.savefig(PLOTS / "pr_curves_classical.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(PLOTS / "classical_metrics.csv")
    print("\n=== Classical model comparison ===")
    print(table.round(3).to_string())

    # Per-type recall for the better model (by PR-AUC).
    best = table["pr_auc"].idxmax()
    ptr = per_type_recall(df, scores[best], K)
    print(f"\nPer-anomaly-type recall@{K} ({best}):")
    print(ptr.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    ptr.sort_values().plot.barh(ax=ax, color="#C44E52")
    ax.set_title(f"Per-anomaly-type recall@{K} — {best}")
    ax.set_xlabel("recall")
    fig.savefig(PLOTS / "per_type_recall_classical.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
