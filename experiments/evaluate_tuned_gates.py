"""Evaluate gates using locked hyperparameters."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data.real import load_real
from experiments.tune_gates import load_stream
from gates.backbone import FixedShareBackbone
from gates.ablation_gate import OnlineAblationGate


def build_gates(stream, selected, seed):

    L = stream["L"]
    n = stream["n"]

    hedge = selected["hedge"]
    fixed = selected["fixed_share"]
    residual = selected["residual"]

    return {
        "uniform": FixedShareBackbone(
            L=L,
            eta=0.1,
            alpha=1.0,
        ),

        "hedge": FixedShareBackbone(
            L=L,
            eta=hedge["eta"],
            alpha=0.0,
        ),

        "fixed_share": FixedShareBackbone(
            L=L,
            eta=fixed["eta"],
            alpha=fixed["alpha"],
        ),

        "residual": OnlineAblationGate(
            L=L,
            K=5,
            n=n,
            eta=residual["eta"],
            alpha=residual["alpha"],
            lr=residual["lr"],
            weight_decay=residual["weight_decay"],
            hidden_dim=64,
            seed=seed,
            architecture="residual",
            feature_mode="window_ewma",
        ),
    }


def evaluate_stream(
    directory,
    values,
    selected,
    seed,
    evaluation_start=None,
    max_steps=None,
):

    directory = Path(directory)

    stream = load_stream(directory, values)

    with np.load(directory / "forecasts.npz") as data:
        indices = data["target_indices"].copy()
        mean = data["normalization_mean"].copy()
        scale = data["normalization_scale"].copy()

    gates = build_gates(stream, selected, seed)

    for gate in gates.values():
        if hasattr(gate, "initialize_history"):
            gate.initialize_history(stream["history"])

    T = len(indices)

    if max_steps is not None:
        T = min(T, max_steps)

    indices = indices[:T]

    scoring = stream["scoring"][:T].copy()

    if evaluation_start is not None:
        scoring &= indices >= evaluation_start

    predictions = {
        name: [] for name in gates
    }

    weights = {
        name: [] for name in gates
    }

    for t in range(T):

        forecasts = stream["forecasts"][t]

        current_predictions = {}

        # Predict before observing the target.

        for name, gate in gates.items():

            prediction = gate.predict(forecasts)

            if not np.isfinite(prediction).all():
                raise RuntimeError(
                    f"Nonfinite prediction: {name}"
                )

            current_predictions[name] = prediction

            predictions[name].append(
                prediction.copy()
            )

            weights[name].append(
                gate.get_weights().copy()
            )

            np.testing.assert_allclose(
                weights[name][-1].sum(),
                1.0,
                atol=1e-6,
            )

            # Verify uniform baseline.

            if name == "uniform":
                np.testing.assert_allclose(
                    weights[name][-1],
                    np.ones(stream["L"]) / stream["L"],
                    atol=1e-6,
                )

        # Observe the target and update causally.

        target = stream["targets"][t]

        if stream["observed"][t].all():

            for name, gate in gates.items():

                gate.update(
                    target,
                    forecasts,
                    mixture=current_predictions[name],
                )

        else:

            for gate in gates.values():

                if hasattr(gate, "discard_pending"):
                    gate.discard_pending()

    targets = stream["targets"][:T]

    if not scoring.any():
        raise RuntimeError(
            "No scored evaluation observations."
        )

    predictions = {
        name: np.asarray(value)
        for name, value in predictions.items()
    }

    weights = {
        name: np.asarray(value)
        for name, value in weights.items()
    }

    rows = []

    for name, prediction in predictions.items():

        errors = targets - prediction

        losses = np.sum(
            errors ** 2,
            axis=1,
        )

        raw_losses = np.sum(
            (errors * scale) ** 2,
            axis=1,
        )

        rows.append({
            "model": name,
            "seed": seed,
            "mse_standardized": float(
                losses[scoring].mean()
            ),
            "mse_raw": float(
                raw_losses[scoring].mean()
            ),
            "scored_steps": int(scoring.sum()),
        })

    baseline = next(
        row["mse_standardized"]
        for row in rows
        if row["model"] == "fixed_share"
    )

    for row in rows:

        row["improvement_pct"] = (
            100
            * (baseline - row["mse_standardized"])
            / baseline
            if baseline > 0
            else float("nan")
        )

    artifacts = {
        "target_indices": indices,
        "scoring_mask": scoring,
        "observed_mask": stream["observed"][:T],
        "targets_standardized": targets,
        "targets_raw": targets * scale + mean,
        "normalization_mean": mean,
        "normalization_scale": scale,
    }

    for name, prediction in predictions.items():

        artifacts[
            f"{name}_predictions_standardized"
        ] = prediction

        artifacts[
            f"{name}_predictions_raw"
        ] = prediction * scale + mean

        artifacts[
            f"{name}_weights"
        ] = weights[name]

        artifacts[
            f"{name}_losses_standardized"
        ] = np.sum(
            (targets - prediction) ** 2,
            axis=1,
        )

        artifacts[
            f"{name}_losses_raw"
        ] = np.sum(
            ((targets - prediction) * scale) ** 2,
            axis=1,
        )

    return rows, artifacts


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=("synthetic", "real"),
        required=True,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--confirm-heldout",
        action="store_true",
    )

    args = parser.parse_args()

    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive.")

    if args.mode == "real":

        if not args.confirm_heldout:
            parser.error(
                "Real held-out evaluation requires "
                "--confirm-heldout."
            )

        if args.max_steps is not None:
            parser.error(
                "Do not truncate held-out evaluation."
            )

    torch.set_num_threads(1)

    results_dir = Path("results/gates")
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_path = (
        results_dir
        / f"selected_{args.mode}_hyperparameters.json"
    )

    selections = json.loads(
        selected_path.read_text()
    )

    output_root = (
        Path("outputs/tuned_gates") / args.mode
    )

    if args.max_steps is not None:
        output_root = output_root / "smoke_test"

    if args.mode == "real":

        if output_root.exists():
            raise RuntimeError(
                "Real evaluation output already exists. "
                "Check existing results before rerunning."
            )

    all_rows = []

    def run_one(
        name,
        directory,
        values,
        selected,
        seed,
        evaluation_start=None,
    ):

        print(
            f"\n===== {name} =====",
            flush=True,
        )

        rows, artifacts = evaluate_stream(
            directory=directory,
            values=values,
            selected=selected,
            seed=seed,
            evaluation_start=evaluation_start,
            max_steps=args.max_steps,
        )

        for row in rows:

            row["dataset"] = name

            all_rows.append(row)

            print(
                f"{row['model']:15s} "
                f"MSE={row['mse_standardized']:.6f} "
                f"Improvement="
                f"{row['improvement_pct']:.4f}% "
                f"Steps={row['scored_steps']}",
                flush=True,
            )

        destination = output_root / name

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.savez_compressed(
            destination / "predictions.npz",
            **artifacts,
        )

    if args.mode == "synthetic":

        root = Path("data/generated")

        datasets = sorted(
            root.rglob("observations.npz")
        )

        if args.max_steps is not None:

            datasets = [
                root
                / "stationary/n1/seed_685"
                / "observations.npz"
            ]

        if not datasets:
            raise RuntimeError(
                "No synthetic datasets found."
            )

        for path in datasets:

            relative = path.parent.relative_to(root)

            seed = int(
                path.parent.name.split("_")[-1]
            )

            # Reuse hyperparameters selected
            # on development seed 685.

            selection_key = str(
                relative.parent / "seed_685"
            )

            selected = selections[selection_key]

            directory = (
                Path("outputs/experts_fpe/synthetic")
                / relative
            )

            with np.load(path) as data:
                values = data["observations_raw"]

            run_one(
                name=str(relative),
                directory=directory,
                values=values,
                selected=selected,
                seed=seed,
            )

    else:

        for name in ("etth1", "sunspots"):

            values, _, _, _ = load_real(name)

            directory = (
                Path("outputs/experts_fpe/real")
                / name
            )

            configuration = selections[name]

            split = configuration["split_index"]

            assert split == int(0.2 * len(values))

            # Verify that expert configurations
            # have not changed since tuning.

            summary = json.loads(
                (directory / "summary.json").read_text()
            )

            if (
                summary["configuration"]
                != configuration["expert_configuration"]
            ):
                raise RuntimeError(
                    f"Expert configuration changed: {name}"
                )

            run_one(
                name=name,
                directory=directory,
                values=values,
                selected=configuration["selected"],
                seed=685,
                evaluation_start=split,
            )

    suffix = (
        "_smoke_test"
        if args.max_steps is not None
        else ""
    )

    csv_path = (
        results_dir
        / f"tuned_{args.mode}_results{suffix}.csv"
    )

    with csv_path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(all_rows[0]),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\nTotal model runs:", len(all_rows))
    print("Saved:", csv_path)
    print("Predictions:", output_root)


if __name__ == "__main__":
    main()