"""Compare forecast-time gate weights with the known switching AR order."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def diagnostics(gate_file, truth_file, plot_file):
    truth = json.loads(truth_file.read_text())
    regimes = truth["regimes"]
    with np.load(gate_file, allow_pickle=False) as data:
        indices = data["target_indices"]
        models = {name: data[f"{name}_weights"] for name in ("fixed_share", "residual")}
    starts = np.array([regime["start_index"] for regime in regimes])
    orders = np.array([regime["order"] for regime in regimes])
    true_order = orders[np.searchsorted(starts, indices, side="right") - 1]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 5.8), layout="constrained")
    rows = []
    for ax, (name, weights) in zip(axes, models.items()):
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-6)
        image = ax.imshow(weights.T, origin="lower", aspect="auto", interpolation="nearest",
                          extent=(indices[0]-.5, indices[-1]+.5, .5, weights.shape[1]+.5),
                          vmin=0, vmax=1, cmap="viridis")
        ax.step(indices, true_order, where="mid", color="white", ls="--", lw=1.2)
        ax.set(yticks=range(1, weights.shape[1]+1), ylabel="AR order",
               title="Algorithm 1 (fixed-share)" if name == "fixed_share" else "Learned residual gate")
        # A hit requires the true order to lead all other experts for 20
        # consecutive pre-target predictions, entirely within the new regime.
        for regime in regimes[1:]:
            start, stop, order = (regime[k] for k in ("start_index", "stop_index", "order"))
            mask = (indices >= start) & (indices < stop)
            w = weights[mask]
            other = np.delete(w, order - 1, axis=1).max(axis=1)
            leads = (w[:, order-1] > other + 1e-7).astype(int)
            matches = np.flatnonzero(np.convolve(leads, np.ones(20, dtype=int), mode="valid") == 20)
            rows.append(dict(method=name, switch_index=start, true_order=order,
                             first_lead_lag=int(indices[mask][matches[0]]-start) if matches.size else "",
                             reached=int(bool(matches.size))))
    axes[-1].set_xlabel("Target index (dashed white line = generating order)")
    fig.colorbar(image, ax=axes, label="Prediction-time weight")
    fig.suptitle(f"Switching AR weights, n={truth['channels']}, T={truth['regime_length']}, seed {truth['configuration']['seed']}")
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=140)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--synthetic-gates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for truth in sorted((args.repo / "data/generated/switching").rglob("ground_truth.json")):
        stream = truth.parent.relative_to(args.repo / "data/generated")
        gate_file = args.synthetic_gates / stream / "predictions.npz"
        plot = args.output / stream / "weights.png"
        for row in diagnostics(gate_file, truth, plot):
            rows.append(dict(stream=str(stream), **row))
    if len(set(row["stream"] for row in rows)) != 12:
        raise ValueError("Expected all twelve switching streams")
    with (args.output / "post_switch_tracking.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
