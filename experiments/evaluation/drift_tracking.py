"""Compare forecast-time AR(1) coefficient estimates with the known drifting coefficient."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.evaluation.figures import STYLE, plt


@plt.rc_context(STYLE)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.25, 4.85), layout="constrained")
    rows = []
    for ax, seed in zip(axes, (685, 686, 687)):
        stream = Path(f"drifting/n1/seed_{seed}")
        truth = json.loads((args.repo / "data/generated" / stream / "ground_truth.json").read_text())
        with np.load(args.repo / "outputs/experts_fpe/synthetic" / stream / "forecasts.npz") as data:
            idx = data["coefficient_target_indices"]
            estimate = data["coefficients_raw"][:, 0, 0, 0, 0]
        jump = truth["jump_index"]
        target = np.array(truth["coefficients"])[idx]
        ax.plot(idx, estimate, color="#245889", linewidth=.9, label="AR(1) expert estimate")
        ax.plot(idx, target, color="black", linestyle="--", linewidth=1.05, label="Generating coefficient")
        ax.axvline(jump, color="0.35", ls=":", linewidth=.85)
        ax.set_ylim(-1.1,1.1)
        ax.set_ylabel(f"Seed {seed}")
        ax.margins(x=.005)
        ax.tick_params(top=True, right=True)
        for interval, mask in (("drift", idx < jump), ("first_100_after_jump", (idx >= jump) & (idx < jump + 100)),
                               ("rest", idx >= jump + 100)):
            rows.append(dict(seed=seed, interval=interval, archived_snapshots=int(mask.sum()),
                             coefficient_rmse=float(np.sqrt(np.mean(np.square(estimate[mask] - target[mask]))))))
    fig.supylabel(r"AR(1) coefficient $a_t$", fontsize=11)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
    axes[-1].set_xlabel("Target index")
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "drifting-ar1.png")
    plt.close(fig)
    with (args.output / "drifting-ar1.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
