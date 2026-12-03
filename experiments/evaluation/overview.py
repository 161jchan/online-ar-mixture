"""Summarize paired gate performance across settings from score.py's output."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "stationary/n1": "Stationary AR(4) · 1 channel",
    "switching/n1/T500": "Switch every 500 · 1 channel",
    "switching/n1/T2000": "Switch every 2,000 · 1 channel",
    "drifting/n1": "Drifting AR(1) · 1 channel",
    "stationary/n3": "Stationary AR(4) · 3 channels",
    "switching/n3/T500": "Switch every 500 · 3 channels",
    "switching/n3/T2000": "Switch every 2,000 · 3 channels",
    "etth1": "ETTh1 · 7 channels",
    "sunspots": "Monthly sunspots · 1 channel",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing run_metrics.csv")
    folder = parser.parse_args().folder
    errors = defaultdict(lambda: defaultdict(dict))
    with (folder / "run_metrics.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            errors[row["setting"]][int(row["seed"])][row["method"]] = float(row["mse_standardized"])
    fig, ax = plt.subplots(figsize=(8.8, 5.5), layout="constrained")
    summary = []
    for i, (setting, label) in enumerate(LABELS.items()):
        runs = list(errors[setting].values())
        fixed = np.array([r["fixed_share"] for r in runs])
        residual = np.array([r["residual"] for r in runs])
        gain = 100 * (1 - residual.mean() / fixed.mean())
        paired = 100 * (1 - residual / fixed)
        color = "#147461" if gain > 0 else "#a14c2a"
        if len(runs) > 1:
            ax.scatter(paired, i + np.linspace(-.16, .16, len(runs)), marker="o", s=25,
                       facecolor="none", edgecolor="#718295", linewidth=.9, zorder=3)
        ax.scatter(gain, i, s=55, marker="D", color=color, zorder=4)
        ax.text(1.41, i, f"{gain:+.3f}%", ha="right", va="center", color=color, fontsize=10)
        online = {m: np.mean([r[m] for r in runs]) for m in ("uniform","hedge","fixed_share","residual","rls","fpe")}
        summary.append(dict(setting=setting, seeds=len(runs), fixed_share_mse=fixed.mean(), residual_mse=residual.mean(),
                            relative_mse_reduction_pct=gain, residual_wins_vs_fixed=int((paired>0).sum()),
                            lowest_mean_mse_online_method=min(online, key=online.get)))
    ax.set_yticks(range(len(LABELS)), LABELS.values())
    ax.set_ylim(len(LABELS)-.35, -.8)
    ax.set_xlim(-.43, 1.46)
    ax.set_xticks([-.25, 0, .25, .5, .75, 1, 1.25], labels=["−0.25","0","0.25","0.50","0.75","1.00","1.25"])
    ax.axvline(0, lw=1.15, color="#4c5764")
    ax.grid(axis="x", alpha=.15)
    ax.axhline(6.5, color="#a9afb4", lw=.8)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Reduction in standardized mean squared error versus fixed-share (%)", labelpad=10)
    ax.set_title("Where did the learned residual improve the forecast?", loc="left", fontsize=16, pad=25)
    ax.text(0,1.014,"Diamonds show changes in mean error. Circles show individual synthetic seeds.",
            transform=ax.transAxes, fontsize=9, color="#44515a")
    fig.savefig(folder / "gate-comparison.png", dpi=165)
    plt.close(fig)
    with (folder / "gate-comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
