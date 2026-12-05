"""Compare baselines on Jenny's saved prediction-time forecast archives."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


class RLSStacker:
    """Unconstrained stacking with one weight per expert shared by all channels."""

    def __init__(self, n_experts):
        self.weights = np.full(n_experts, 1.0 / n_experts)
        self.inverse_covariance = np.eye(n_experts)

    def predict(self, expert_forecasts):
        """Return all channel forecasts using the same pre-target weights."""
        return self.weights @ expert_forecasts

    def update(self, expert_forecasts, target, observed):
        """Assimilate observed channels after predicting, with RLS forgetting factor 1."""
        for regressor, value in zip(expert_forecasts[:, observed].T, target[observed]):
            projected = self.inverse_covariance @ regressor
            gain = projected / (1.0 + regressor @ projected)
            self.weights += gain * (value - regressor @ self.weights)
            self.inverse_covariance -= np.outer(gain, projected)


def rls_predictions(archive):
    """Use predictions made in the joint loop, or replay older expert-only exports."""
    if "rls_predictions_standardized" in archive:
        return archive["rls_predictions_standardized"]
    forecasts = archive["forecasts_standardized"]
    targets = archive["targets_standardized"]
    stacker = RLSStacker(forecasts.shape[1])
    rls = np.empty_like(targets)
    for row, (expert_forecasts, target, observed) in enumerate(
        zip(forecasts, targets, archive["observed_mask"])
    ):
        rls[row] = stacker.predict(expert_forecasts)
        stacker.update(expert_forecasts, target, observed)
    return rls


def compare(archive, segments, *, score_start=0):
    """Score RLS and the reference methods on the same fully observed targets.

    RLS learns from observed values in the prefix and continues updating after
    each prediction in the scoring interval. Hindsight experts are selected
    only from the scored interval. Loss is summed across standardized channels.
    """
    forecasts = archive["forecasts_standardized"]
    targets = archive["targets_standardized"]
    indices = archive["target_indices"]
    score = archive["scoring_mask"] & (indices >= score_start)
    if not score.any():
        raise ValueError("No fully observed targets in the scoring interval")

    rls = rls_predictions(archive)

    scored_targets = targets[score]
    expert_losses = np.square(forecasts[score] - scored_targets[:, None, :]).sum(axis=2)
    best_expert = int(expert_losses.sum(axis=0).argmin())
    segment_losses = np.empty(len(scored_targets))
    scored_segments = segments[score]
    for segment in np.unique(scored_segments):
        in_segment = scored_segments == segment
        losses = expert_losses[in_segment]
        segment_losses[in_segment] = losses[:, losses.sum(axis=0).argmin()]

    losses = {
        "rls": np.square(rls[score] - scored_targets).sum(axis=1),
        "fpe": np.square(archive["fpe_forecasts_standardized"][score] - scored_targets).sum(axis=1),
        "uniform": np.square(forecasts[score].mean(axis=1) - scored_targets).sum(axis=1),
        "best_fixed": expert_losses[:, best_expert],
        "segment_oracle": segment_losses,
        "step_oracle": expert_losses.min(axis=1),
    }
    # Include only scored observations in the decayed loss, starting at zero.
    decayed = np.empty((len(scored_targets), len(losses)))
    running = np.zeros(len(losses))
    for row, current_losses in enumerate(zip(*losses.values())):
        running = 0.99 * running + 0.01 * np.asarray(current_losses)
        decayed[row] = running

    totals = {method: values.sum() for method, values in losses.items()}
    summary = [
        {
            "method": method,
            "scored_targets": len(scored_targets),
            "cumulative_mse": total / len(scored_targets),
            "regret_best_fixed": total - totals["best_fixed"],
            "regret_segment_oracle": total - totals["segment_oracle"],
            "regret_step_oracle": total - totals["step_oracle"],
            "best_fixed_ar_order": best_expert + 1,
        }
        for method, total in totals.items()
    ]
    return indices[score], losses, decayed, summary


def save_results(output, indices, losses, decayed, summary):
    """Save the summary, aligned loss series, and comparison figure."""
    from matplotlib import pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    with (output / "losses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["target_index", *losses, *(method + "_decayed" for method in losses)]
        )
        writer.writerows(zip(indices, *losses.values(), *decayed.T))

    fig, (per_step, running) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for column, (method, values) in enumerate(losses.items()):
        label = method.replace("_", " ").replace("rls", "RLS").replace("fpe", "FPE")
        line, = per_step.plot(indices, values, linewidth=0.7, alpha=0.55)
        running.plot(indices, decayed[:, column], color=line.get_color(), label=label)
    per_step.set_ylabel("Squared vector loss")
    running.set_ylabel("Decayed loss (β = 0.99)")
    running.set_xlabel("Target index")
    running.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output / "losses.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecasts", type=Path, help="Saved forecasts.npz")
    protocol = parser.add_mutually_exclusive_group(required=True)
    protocol.add_argument("--ground-truth", type=Path, help="Synthetic ground_truth.json")
    protocol.add_argument("--real-protocol", type=Path, help="Real-data frozen_protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.forecasts, allow_pickle=False) as archive:
        indices = archive["target_indices"]
        if args.real_protocol:
            real = json.loads(args.real_protocol.read_text(encoding="utf-8"))
            score_start = real["split_index"]
            # Use consecutive 500-step blocks of the held-out interval.
            segments = (indices - score_start) // 500
        else:
            truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
            switches = truth.get("switch_indices", [])
            if truth["kind"] == "drifting":
                switches = [truth["jump_index"]]
            score_start = 0
            segments = np.searchsorted(switches, indices, side="right")
        results = compare(archive, segments, score_start=score_start)
    save_results(args.output, *results)
    print(f"Scored {len(results[0])} targets. Wrote results to {args.output}")


if __name__ == "__main__":
    main()
