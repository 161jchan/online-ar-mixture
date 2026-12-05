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


REAL_SEEDS = (685, 686, 687)
REAL_DATASETS = ("etth1", "sunspots")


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
    stop_before=None,
):

    directory = Path(directory)

    np.random.seed(seed)
    torch.manual_seed(seed)

    stream = load_stream(
        directory,
        values,
        split=stop_before,
    )

    with np.load(directory / "forecasts.npz") as data:
        indices = data["target_indices"].copy()
        mean = data["normalization_mean"].copy()
        scale = data["normalization_scale"].copy()

    gates = build_gates(stream, selected, seed)

    for gate in gates.values():
        if hasattr(gate, "initialize_history"):
            gate.initialize_history(stream["history"])

    T = len(stream["forecasts"])

    if max_steps is not None:
        T = min(T, max_steps)

    indices = indices[:T]

    if T == 0:
        raise RuntimeError(
            "No evaluation steps available."
        )

    # Ensure development evaluation never crosses
    # the holdout boundary.
    if stop_before is not None:
        if np.any(indices >= stop_before):
            raise RuntimeError(
                "Development evaluation crossed "
                "the holdout boundary."
            )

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

    return package_predictions(seed, indices, scoring, stream["observed"][:T],
                               stream["targets"][:T], mean, scale, predictions, weights)


def package_predictions(seed, indices, scoring, observed, targets, mean, scale, predictions, weights):
    """Export the same losses and archive schema for individual and joint runs."""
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
        "seed": np.asarray(seed),
        "target_indices": indices,
        "scoring_mask": scoring,
        "observed_mask": observed,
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


def write_csv(path, rows):

    if not rows:
        raise RuntimeError("No results to save.")

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize_real_results(rows):

    summary_rows = []

    models = (
        "uniform",
        "hedge",
        "fixed_share",
        "residual",
    )

    for dataset in REAL_DATASETS:

        for model in models:

            group = [
                row for row in rows
                if row["dataset"] == dataset
                and row["model"] == model
            ]

            seeds = sorted(
                row["seed"] for row in group
            )

            if seeds != sorted(REAL_SEEDS):
                raise RuntimeError(
                    f"Incomplete seed results: "
                    f"{dataset}, {model}"
                )

            counts = {
                row["scored_steps"]
                for row in group
            }

            if len(counts) != 1:
                raise RuntimeError(
                    f"Inconsistent scoring counts: "
                    f"{dataset}, {model}"
                )

            standardized = np.asarray([
                row["mse_standardized"]
                for row in group
            ])

            raw = np.asarray([
                row["mse_raw"]
                for row in group
            ])

            improvements = np.asarray([
                row["improvement_pct"]
                for row in group
            ])

            summary_rows.append({
                "dataset": dataset,
                "model": model,
                "num_seeds": len(group),
                "seeds": ",".join(map(str, seeds)),
                "mse_standardized_mean": float(
                    standardized.mean()
                ),
                "mse_standardized_std": float(
                    standardized.std(ddof=1)
                ),
                "mse_raw_mean": float(
                    raw.mean()
                ),
                "mse_raw_std": float(
                    raw.std(ddof=1)
                ),
                "improvement_pct_mean": float(
                    improvements.mean()
                ),
                "improvement_pct_std": float(
                    improvements.std(ddof=1)
                ),
                "scored_steps_per_seed": counts.pop(),
            })

    return summary_rows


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
        help="Authorize final real-data holdout evaluation.",
    )

    parser.add_argument(
        "--development-only",
        action="store_true",
        help="Evaluate only the development prefix of real data.",
    )

    args = parser.parse_args()

    if args.max_steps is not None:
        if args.max_steps <= 0:
            parser.error(
                "--max-steps must be positive."
            )

    if args.development_only:

        if args.mode != "real":
            parser.error(
                "--development-only requires --mode real."
            )

        if args.confirm_heldout:
            parser.error(
                "Development and held-out modes are exclusive."
            )

    if args.confirm_heldout and args.mode != "real":
        parser.error(
            "--confirm-heldout requires --mode real."
        )

    if args.mode == "real":

        if not args.confirm_heldout and not args.development_only:
            parser.error(
                "Real evaluation requires either "
                "--development-only or --confirm-heldout."
            )

        if args.max_steps is not None and not args.development_only:
            parser.error(
                "Do not truncate held-out evaluation."
            )

    torch.set_num_threads(1)

    results_dir = Path("results/gates")

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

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

    if args.development_only:
        output_root = Path(
            "outputs/tuned_gates/real_development"
        )

    if args.max_steps is not None:
        output_root = output_root / "smoke_test"

    suffix = ""

    if args.development_only:
        suffix += "_development"

    if args.max_steps is not None:
        suffix += "_smoke_test"

    csv_path = (
        results_dir
        / f"tuned_{args.mode}_results{suffix}.csv"
    )

    summary_path = (
        results_dir
        / f"tuned_{args.mode}_summary{suffix}.csv"
    )

    is_holdout = (
        args.mode == "real"
        and not args.development_only
    )

    # Protect final held-out results from accidental reruns.
    if is_holdout:

        if (
            output_root.exists()
            or csv_path.exists()
            or summary_path.exists()
        ):
            raise RuntimeError(
                "Real held-out evaluation outputs already exist. "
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
        stop_before=None,
    ):

        print(
            f"\n===== {name} | seed={seed} =====",
            flush=True,
        )

        rows, artifacts = evaluate_stream(
            directory=directory,
            values=values,
            selected=selected,
            seed=seed,
            evaluation_start=evaluation_start,
            max_steps=args.max_steps,
            stop_before=stop_before,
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

        # Synthetic dataset names already include the seed.
        # Real datasets require separate seed folders.
        if args.mode == "real":
            destination = destination / f"seed_{seed}"

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        prediction_path = (
            destination / "predictions.npz"
        )

        np.savez_compressed(
            prediction_path,
            **artifacts,
        )

        print(
            f"Saved predictions: {prediction_path}",
            flush=True,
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

        print(
            f"Real-data seeds: {REAL_SEEDS}",
            flush=True,
        )

        print(
            "Using previously selected frozen hyperparameters.",
            flush=True,
        )

        if args.development_only:

            print(
                "DEVELOPMENT ONLY: "
                "The held-out 80% will not be evaluated.",
                flush=True,
            )

        else:

            print(
                "FINAL HOLDOUT: "
                "All three seeds will be evaluated.",
                flush=True,
            )

        # Validate both datasets before evaluation.
        real_jobs = []

        for name in REAL_DATASETS:

            values, _, _, _ = load_real(name)

            directory = (
                Path("outputs/experts_fpe/real")
                / name
            )

            configuration = selections[name]

            split = configuration["split_index"]

            if split != int(0.2 * len(values)):
                raise RuntimeError(
                    f"Unexpected development split: {name}"
                )

            summary = json.loads(
                (directory / "summary.json").read_text()
            )

            # Verify expert configurations remain frozen.
            if (
                summary["configuration"]
                != configuration["expert_configuration"]
            ):
                raise RuntimeError(
                    f"Expert configuration changed: {name}"
                )

            if summary["split_index"] != split:
                raise RuntimeError(
                    f"Expert split changed: {name}"
                )

            if not (directory / "forecasts.npz").exists():
                raise FileNotFoundError(
                    directory / "forecasts.npz"
                )

            real_jobs.append((
                name,
                directory,
                values,
                configuration["selected"],
                split,
            ))

        # Reserve the holdout output directory before evaluation.
        # Prevent accidental reruns after interruption.
        if is_holdout:

            output_root.mkdir(
                parents=True,
                exist_ok=False,
            )

            manifest = {
                "status": "started",
                "datasets": list(REAL_DATASETS),
                "seeds": list(REAL_SEEDS),
                "hyperparameters": selections,
                "protocol": (
                    "Frozen hyperparameters; chronological "
                    "predict-before-update; score heldout only."
                ),
            }

            manifest_path = (
                output_root / "evaluation_manifest.json"
            )

            manifest_path.write_text(
                json.dumps(manifest, indent=2)
            )

        for (
            name,
            directory,
            values,
            selected,
            split,
        ) in real_jobs:

            for seed in REAL_SEEDS:

                run_one(
                    name=name,
                    directory=directory,
                    values=values,
                    selected=selected,
                    seed=seed,
                    evaluation_start=(
                        None
                        if args.development_only
                        else split
                    ),
                    stop_before=(
                        split
                        if args.development_only
                        else None
                    ),
                )

    # Save individual seed results.
    write_csv(csv_path, all_rows)

    # Calculate mean and sample standard deviation
    # across the three real-data seeds.
    if args.mode == "real":

        summary_rows = summarize_real_results(
            all_rows
        )

        write_csv(
            summary_path,
            summary_rows,
        )

        print("\n===== THREE-SEED SUMMARY =====")

        for row in summary_rows:

            print(
                f"{row['dataset']:10s} "
                f"{row['model']:15s} "
                f"MSE="
                f"{row['mse_standardized_mean']:.6f} "
                f"+/- "
                f"{row['mse_standardized_std']:.6f}"
            )

        print("Summary saved:", summary_path)

    if is_holdout:

        manifest["status"] = "completed"

        manifest["total_model_runs"] = len(all_rows)

        manifest_path.write_text(
            json.dumps(manifest, indent=2)
        )

    print("\nTotal model runs:", len(all_rows))
    print("Saved:", csv_path)
    print("Predictions:", output_root)


if __name__ == "__main__":
    main()
