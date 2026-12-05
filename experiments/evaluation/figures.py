"""Matplotlib defaults and paired comparisons for the evaluation figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "axes.linewidth": .65,
    "xtick.labelsize": 9, "ytick.labelsize": 9.5, "xtick.direction": "in", "ytick.direction": "in",
    "legend.fontsize": 9, "legend.frameon": False, "lines.linewidth": 1,
    "savefig.dpi": 260, "savefig.bbox": "tight", "savefig.pad_inches": .06,
}
LABELS = {
    "stationary/n1": "Stationary AR(4), $n=1$",
    "switching/n1/T500": "Switching, $n=1$, $T=500$",
    "switching/n1/T2000": "Switching, $n=1$, $T=2000$",
    "drifting/n1": "Drifting AR(1), $n=1$",
    "stationary/n3": "Stationary AR(4), $n=3$",
    "switching/n3/T500": "Switching, $n=3$, $T=500$",
    "switching/n3/T2000": "Switching, $n=3$, $T=2000$",
    "etth1": "ETTh1", "sunspots": "Monthly sunspots",
}


def paired_figure(panels, xlabel, path):
    """Show individual changes and the relative change in mean MSE."""
    heights = [len(rows) + .45 for _, rows in panels]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(panels), 1, squeeze=False, height_ratios=heights,
                                figsize=(7.15, .35 * sum(heights) + .94 * len(panels) + .35))
        fig.subplots_adjust(hspace=.36, left=.33, right=.98, top=.88, bottom=.12)
        for ax, (title, rows) in zip(axes[:, 0], panels):
            ax.axvline(0, color="0.25", lw=.75, ls="--", zorder=1)
            for i, (_, gain, pairs) in enumerate(rows):
                if len(pairs) > 1:
                    # Offset seeds vertically so nearly equal scores remain visible.
                    ax.scatter(pairs, i + np.linspace(-.33, .11, len(pairs)), marker="o", s=13,
                               facecolors="white", edgecolors="#245889", linewidths=.85,
                               label="Individual seeds" if i == 0 else None, zorder=3)
                ax.scatter(gain, i + (.33 if len(pairs) > 1 else 0), marker="s", s=15, c="black", zorder=4,
                           label="Change in mean MSE" if i == 0 else None)
            for boundary in np.arange(.5, len(rows) - 1, 1):
                ax.axhline(boundary, color="0.83", lw=.38, zorder=0)
            ax.set_yticks(range(len(rows)), [row[0] for row in rows])
            ax.set_ylim(len(rows)-.42, -.58)
            ax.margins(x=.08)
            ax.tick_params(axis="y", length=0, pad=5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
            ax.grid(axis="x", lw=.35, color="0.86")
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left", pad=6)
        axes[-1, 0].set_xlabel(xlabel, labelpad=5)
        axes[0, 0].legend(loc="lower right", bbox_to_anchor=(.98, .88 + .26 / fig.get_figheight()),
                          bbox_transform=fig.transFigure, ncol=2,
                          handletextpad=.2, columnspacing=1.5, borderaxespad=0)
        fig.savefig(path)
        plt.close(fig)
