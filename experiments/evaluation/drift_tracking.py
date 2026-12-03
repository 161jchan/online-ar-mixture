"""Compare forecast-time AR(1) coefficient estimates with the known drifting coefficient."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.5, 6.0), layout="constrained")
    rows = []
    for ax, seed in zip(axes, (685, 686, 687)):
        stream = Path(f"drifting/n1/seed_{seed}")
        truth = json.loads((args.repo / "data/generated" / stream / "ground_truth.json").read_text())
        with np.load(args.repo / "outputs/experts_fpe/synthetic" / stream / "forecasts.npz") as data:
            idx = data["coefficient_target_indices"]
            estimate = data["coefficients_raw"][:, 0, 0, 0, 0]
        jump = truth["jump_index"]
        target = np.array(truth["coefficients"])[idx]
        ax.plot(idx, estimate, color="#2477a8", linewidth=1.15, label="AR(1) expert estimate")
        ax.plot(idx, target, color="#493e36", linestyle="--", linewidth=1.5, label="Generating coefficient")
        ax.axvline(jump, color="#888888", linewidth=.6)
        ax.set_ylim(-1.1,1.1)
        ax.set_ylabel(f"Seed {seed}")
        ax.spines[["top","right"]].set_visible(False)
        for interval, mask in (("drift", idx < jump), ("first_100_after_jump", (idx >= jump) & (idx < jump + 100)),
                               ("rest", idx >= jump + 100)):
            rows.append(dict(seed=seed, interval=interval, archived_snapshots=int(mask.sum()),
                             coefficient_rmse=float(np.sqrt(np.mean(np.square(estimate[mask] - target[mask]))))))
    axes[0].set_title("How the scalar AR(1) expert follows drift and a sudden jump", loc="left", fontsize=14)
    axes[0].legend(loc="lower left", fontsize=9, ncol=2)
    axes[-1].set_xlabel("Target index")
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "drifting-ar1.png", dpi=145)
    plt.close(fig)
    with (args.output / "drifting-ar1.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
