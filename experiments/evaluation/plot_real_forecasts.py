"""Rebuild the report's real-data loss figure from the scorer's output."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.ticker import StrMethodFormatter

from experiments.evaluation.figures import plt

SEEDS = (685, 686, 687)
METHODS = (
    ("uniform", "Uniform", "#989898", "-", .63),
    ("step_oracle", "Step oracle", "#488573", "-", .68),
    ("fixed_share", "Fixed-share", "#b94e13", "-", 1.1),
    ("residual", "Residual gate", "#163e70", "--", .78),
)
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6,
    "ytick.major.width": .6, "xtick.major.size": 3, "ytick.major.size": 3,
    "pdf.fonttype": 42,
}


def load_losses(root, dataset):
    methods, indices = None, None
    decayed_losses, gains = [], []
    for seed in SEEDS:
        path = root / "per_run" / "real" / dataset / f"seed_{seed}" / "losses.npz"
        with np.load(path) as scores:
            seed_indices = scores["target_indices"]
            seed_methods = scores["methods"].tolist()
            if indices is None:
                indices, methods = seed_indices, seed_methods
            elif not np.array_equal(indices, seed_indices) or methods != seed_methods:
                raise ValueError(f"Inconsistent target indices or method order in {path}")
            decayed_losses.append(scores["decayed_standardized"])
            losses = scores["standardized"]
            gains.append(np.cumsum(losses[:, methods.index("fixed_share")] -
                                   losses[:, methods.index("residual")]))
    return indices - indices[0] + 1, methods, np.mean(decayed_losses, axis=0), np.stack(gains)


def plot(root):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7, 3.12), sharex="col",
                                 height_ratios=[1.45, 1])
        fig.subplots_adjust(left=.092, right=.985, bottom=.155, top=.813,
                            wspace=.24, hspace=.17)
        for column, (dataset, title) in enumerate(
            (("etth1", "(a) ETTh1"), ("sunspots", "(b) Monthly sunspots"))
        ):
            x, methods, losses, gains = load_losses(root, dataset)
            loss_ax, gain_ax = axes[:, column]
            for method, label, color, linestyle, width in METHODS:
                loss_ax.plot(x, losses[:, methods.index(method)], color=color,
                             label=label, linewidth=width, linestyle=linestyle)
            loss_ax.set_title(title, fontsize=10.5, pad=3.5)
            if dataset == "etth1":
                loss_ax.set_yscale("log")
                loss_ax.set_ylim(.023, 180)
                loss_ax.set_yticks([.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
                loss_ax.minorticks_off()
                gain_ax.set_xlabel("Hours since split", labelpad=1)
                gain_ax.set_xticks(range(0, 12001, 3000))
            else:
                loss_ax.set_ylim(0, .82)
                loss_ax.set_yticks([0, .2, .4, .6, .8])
                gain_ax.set_xlabel("Months since split", labelpad=1)
                gain_ax.set_xticks(range(0, 2501, 500))

            gain_ax.axhline(0, color=".35", linewidth=.55, linestyle=":")
            gain_ax.fill_between(x, gains.min(axis=0), gains.max(axis=0),
                                 color="#b8cedf", linewidth=0)
            gain_ax.plot(x, gains.mean(axis=0), color="#163e70", linewidth=.85)
            gain_ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            gain_ax.set_xlim(0, x[-1])
            for ax in (loss_ax, gain_ax):
                ax.tick_params(pad=2)
                ax.grid(axis="y", color=".9", linewidth=.4)
                ax.set_axisbelow(True)

        axes[0, 0].set_ylabel("Decayed loss", labelpad=3)
        axes[1, 0].set_ylabel("Cumulative gain", labelpad=3)
        fig.align_ylabels(axes[:, 0])
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
                   bbox_to_anchor=(.5, 1.017), handlelength=2.6,
                   handletextpad=.5, columnspacing=1.9)
        fig.savefig(root / "real-forecast-loss.pdf", bbox_inches="tight", pad_inches=.025)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Output folder from the integrated scorer")
    plot(parser.parse_args().folder)


if __name__ == "__main__":
    main()
