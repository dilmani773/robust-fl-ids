"""Make figures from results/summary.csv.

Usage:
    python scripts/summarize_results.py
    python scripts/make_figures.py

Saves PNG files to figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("figures")

# Colours. Grey for FedAvg, blue for equal weighting, green for robust rules.
GREY = "#8c8c8c"
BLUE = "#3b6ea8"
GREEN = "#4f9a6b"
RED = "#c0504d"
DARK = "#333333"

# Main comparison: (run name, label on the plot, colour).
MAIN = [
    ("centralised", "Centralised\n(upper bound)", DARK),
    ("fedavg_iid", "FedAvg\nIID", GREY),
    ("fedavg_dirichlet_a0.5", "FedAvg\nalpha 0.5", GREY),
    ("fedavg_dirichlet_a0.1_r100", "FedAvg\nalpha 0.1", GREY),
    ("mean_dirichlet_a0.1_r100", "Equal weight\nmean, alpha 0.1", BLUE),
    ("median_dirichlet_a0.1_r100", "Median\nalpha 0.1", GREEN),
    ("trimmed_mean_dirichlet_a0.1_r100", "Trimmed mean\nalpha 0.1", GREEN),
    ("krum_dirichlet_a0.1_r100", "Krum\nalpha 0.1", RED),
]

# Methods for the per class heatmap.
HEAT = [
    ("centralised", "Centralised"),
    ("fedavg_dirichlet_a0.1_r100", "FedAvg"),
    ("mean_dirichlet_a0.1_r100", "Equal weight mean"),
    ("median_dirichlet_a0.1_r100", "Median"),
    ("trimmed_mean_dirichlet_a0.1_r100", "Trimmed mean"),
    ("krum_dirichlet_a0.1_r100", "Krum"),
]

# 100 vs 200 rounds check.
ROUNDS = [
    ("FedAvg", "fedavg_dirichlet_a0.1_r100", "fedavg_dirichlet_a0.1_r200", GREY),
    ("Equal weight mean", "mean_dirichlet_a0.1_r100", "mean_dirichlet_a0.1_r200", BLUE),
    ("Median", "median_dirichlet_a0.1_r100", "median_dirichlet_a0.1_r200", GREEN),
]


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def plot_macro_f1(df):
    rows = [r for r in MAIN if r[0] in df.index]
    names = [r[0] for r in rows]
    mean = df.loc[names, "macro_f1_mean"].values
    std = df.loc[names, "macro_f1_std"].values

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(rows))
    ax.bar(x, mean, yerr=std, capsize=4, color=[r[2] for r in rows], width=0.65)
    for i, m in enumerate(mean):
        ax.text(i, m + std[i] + 0.015, f"{m:.2f}", ha="center", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in rows], fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Test macro F1 (mean of 5 seeds)")
    ax.set_title("Federated intrusion detection on 5G-NIDD, 20 clients, no attack",
                 fontsize=13, loc="left")
    ax.text(0, -0.2, "Lower alpha means each client sees more different attack types. "
            "Error bars: standard deviation over seeds.",
            transform=ax.transAxes, fontsize=9, color="#555555")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "macro_f1.png", dpi=200)
    plt.close(fig)


def plot_recall_heatmap(df):
    rows = [r for r in HEAT if r[0] in df.index]
    cols = [c for c in df.columns if c.startswith("recall_")]
    data = df.loc[[r[0] for r in rows], cols].values

    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("recall_", "") for c in cols])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if v < 0.3 else "black")
    ax.set_title("Recall per traffic class (alpha 0.1, 100 rounds, 5 seeds)",
                 fontsize=13, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "recall_per_class.png", dpi=200)
    plt.close(fig)


def plot_rounds(df):
    rows = [r for r in ROUNDS if r[1] in df.index and r[2] in df.index]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(rows))
    w = 0.36
    a = df.loc[[r[1] for r in rows], "macro_f1_mean"].values
    b = df.loc[[r[2] for r in rows], "macro_f1_mean"].values
    colours = [r[3] for r in rows]
    ax.bar(x - w / 2, a, w, color=colours, alpha=0.55, label="100 rounds (5 seeds)")
    ax.bar(x + w / 2, b, w, color=colours, label="200 rounds (2 seeds)")
    for i in range(len(rows)):
        ax.text(x[i] - w / 2, a[i] + 0.015, f"{a[i]:.2f}", ha="center", fontsize=10)
        ax.text(x[i] + w / 2, b[i] + 0.015, f"{b[i]:.2f}", ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test macro F1")
    ax.set_title("More rounds do not fix FedAvg (alpha 0.1)", fontsize=13, loc="left")
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "rounds_check.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv("results/summary.csv", index_col="run")
    plot_macro_f1(df)
    plot_recall_heatmap(df)
    plot_rounds(df)
    print(f"Saved figures to {OUT}/")


if __name__ == "__main__":
    main()
