"""Tune gate hyperparameters without evaluating real held-out data."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from data.real import load_real
from experts.online import ExpertConfig
from gates.backbone import FixedShareBackbone
from gates.ablation_gate import OnlineAblationGate
from gates.warmup import build_warmup_errors


ETA_GRID = (0.01, 0.05, 0.1, 0.3, 1.0)
ALPHA_GRID = (0.0, 0.001, 0.005, 0.01, 0.05)
LR_GRID = (1e-4, 3e-4, 1e-3)
WD_GRID = (0.0, 0.01, 0.1, 0.3)


def load_stream(directory, values, split=None):

    directory = Path(directory)

    summary = json.loads(
        (directory / "summary.json").read_text()
    )

    config = ExpertConfig(
        **summary["configuration"]
    )

    L = config.max_order
    warmup = values[:5 * L]

    with np.load(directory / "forecasts.npz") as data:

        indices = data["target_indices"]

        end = len(indices)

        if split is not None:
            end = np.searchsorted(indices, split)

        forecasts = data[
            "forecasts_standardized"
        ][:end]

        targets = data[
            "targets_standardized"
        ][:end]

        observed = data[
            "observed_mask"
        ][:end].astype(bool)

        scoring = data[
            "scoring_mask"
        ][:end].astype(bool)

        indices = indices[:end]

    T, L, n = forecasts.shape

    targets = targets.reshape(T, n)
    observed = observed.reshape(T, n)

    scoring &= observed.all(axis=1)

    assert len(indices) > 0
    assert indices[0] == 5 * L
    assert np.all(np.diff(indices) == 1)

    if split is not None:
        assert indices.max() < split

    history = build_warmup_errors(
        warmup,
        config=config,
        K=5,
    )

    return {
        "forecasts": forecasts,
        "targets": targets,
        "observed": observed,
        "scoring": scoring,
        "history": history,
        "L": L,
        "n": n,
    }


def score_gate(gate, stream):

    if hasattr(gate, "initialize_history"):

        gate.initialize_history(
            stream["history"]
        )

    total_loss = 0.0
    count = 0

    for t, forecasts in enumerate(
        stream["forecasts"]
    ):

        prediction = gate.predict(forecasts)

        target = stream["targets"][t]

        if stream["scoring"][t]:

            total_loss += float(
                np.sum((target - prediction) ** 2)
            )

            count += 1

        if stream["observed"][t].all():

            gate.update(
                target,
                forecasts,
                mixture=prediction,
            )

        elif hasattr(gate, "discard_pending"):

            gate.discard_pending()

    if count == 0:
        raise RuntimeError("No scored observations.")

    mse = total_loss / count

    if not np.isfinite(mse):
        raise RuntimeError("Nonfinite MSE.")

    return mse, count


def tune_stream(stream, dataset, seed=685):

    L = stream["L"]
    n = stream["n"]

    rows = []

    # Stage 1: tune the mathematical backbone.

    backbone_trials = []

    for eta, alpha in product(
        ETA_GRID, ALPHA_GRID
    ):

        gate = FixedShareBackbone(
            L=L,
            eta=eta,
            alpha=alpha,
        )

        mse, count = score_gate(gate, stream)

        row = {
            "dataset": dataset,
            "seed": seed,
            "model": "backbone",
            "eta": eta,
            "alpha": alpha,
            "lr": None,
            "weight_decay": None,
            "mse": mse,
            "scored_steps": count,
        }

        backbone_trials.append(row)
        rows.append(row)

        print(
            f"Backbone eta={eta:g} "
            f"alpha={alpha:g} "
            f"MSE={mse:.6f}",
            flush=True,
        )

    best_backbone = min(
        backbone_trials,
        key=lambda row: row["mse"],
    )

    best_hedge = min(
        (
            row for row in backbone_trials
            if row["alpha"] == 0
        ),
        key=lambda row: row["mse"],
    )

    best_fixed_share = min(
        (
            row for row in backbone_trials
            if row["alpha"] > 0
        ),
        key=lambda row: row["mse"],
    )

    # Stage 2: tune the residual optimizer using
    # the strongest positive-share backbone.

    residual_trials = []

    for lr, wd in product(LR_GRID, WD_GRID):

        gate = OnlineAblationGate(
            L=L,
            K=5,
            n=n,
            eta=best_fixed_share["eta"],
            alpha=best_fixed_share["alpha"],
            lr=lr,
            weight_decay=wd,
            seed=seed,
            architecture="residual",
            feature_mode="window_ewma",
        )

        mse, count = score_gate(gate, stream)

        row = {
            "dataset": dataset,
            "seed": seed,
            "model": "residual",
            "eta": best_fixed_share["eta"],
            "alpha": best_fixed_share["alpha"],
            "lr": lr,
            "weight_decay": wd,
            "mse": mse,
            "scored_steps": count,
        }

        residual_trials.append(row)
        rows.append(row)

        print(
            f"Residual lr={lr:g} "
            f"wd={wd:g} "
            f"MSE={mse:.6f}",
            flush=True,
        )

    best_residual = min(
        residual_trials,
        key=lambda row: row["mse"],
    )

    selected = {
        "hedge": best_hedge,
        "fixed_share": best_fixed_share,
        "best_mathematical_gate": best_backbone,
        "residual": best_residual,
    }

    return rows, selected


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=("real", "synthetic"),
        required=True,
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    output = Path("results/gates")
    output.mkdir(parents=True, exist_ok=True)

    all_rows = []
    selections = {}

    if args.mode == "real":

        for name in ("etth1", "sunspots"):

            values, _, _, _ = load_real(name)

            directory = (
                Path("outputs/experts_fpe/real")
                / name
            )

            summary = json.loads(
                (directory / "summary.json").read_text()
            )

            split = int(summary["split_index"])

            assert split == int(0.2 * len(values))

            print(
                f"\n===== {name} =====",
                flush=True,
            )

            print(
                f"Tuning only before index {split}",
                flush=True,
            )

            stream = load_stream(
                directory,
                values,
                split=split,
            )

            rows, selected = tune_stream(
                stream,
                dataset=name,
            )

            all_rows.extend(rows)

            selections[name] = {
                "split_index": split,
                "expert_configuration":
                    summary["configuration"],
                "selected": selected,
            }

    else:

        root = Path("data/generated")

        # Use seed 685 for synthetic development.
        # Do not select parameters on seeds 686/687.

        datasets = sorted(
            root.rglob("seed_685/observations.npz")
        )

        if not datasets:
            raise RuntimeError("No synthetic data found.")

        for path in datasets:

            relative = path.parent.relative_to(root)

            directory = (
                Path("outputs/experts_fpe/synthetic")
                / relative
            )

            with np.load(path) as data:
                values = data["observations_raw"]

            print(
                f"\n===== {relative} =====",
                flush=True,
            )

            stream = load_stream(
                directory,
                values,
            )

            rows, selected = tune_stream(
                stream,
                dataset=str(relative),
                seed=685,
            )

            all_rows.extend(rows)
            selections[str(relative)] = selected

    csv_path = output / f"tuning_{args.mode}.csv"

    with csv_path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_rows[0]),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    json_path = (
        output
        / f"selected_{args.mode}_hyperparameters.json"
    )

    json_path.write_text(
        json.dumps(selections, indent=2) + "\n"
    )

    print("\n===== SELECTED PARAMETERS =====")

    print(json.dumps(selections, indent=2))

    print("\nSaved:", csv_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()