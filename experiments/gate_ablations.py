"""Run gate ablations using shared expert forecasts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from gates.backbone import FixedShareBackbone
from gates.learnable_backbone import LearnableBackbone
from gates.ablation_gate import OnlineAblationGate
from gates.warmup import build_warmup_errors
from experts.online import ExpertConfig


def build_variants(L, K, n, seed):

    common = dict(
        L=L,
        K=K,
        n=n,
        seed=seed,
    )

    variants = {
        "hedge": FixedShareBackbone(
            L=L, eta=0.1, alpha=0
        ),
        "fixed_share": FixedShareBackbone(
            L=L, eta=0.1, alpha=0.01
        ),
        "learnable_backbone": LearnableBackbone(
            L=L
        ),
        "plain_mlp": OnlineAblationGate(
            **common,
            architecture="plain",
        ),
        "sparse_top3": OnlineAblationGate(
            **common,
            architecture="sparse",
            top_k=min(3, L),
        ),
    }

    # Feature ablations
    for mode in (
        "last_error",
        "window",
        "window_ewma",
        "recent_x",
        "logdet_sigma",
    ):

        variants[f"residual_{mode}"] = (
            OnlineAblationGate(
                **common,
                architecture="residual",
                feature_mode=mode,
            )
        )

    # Learning rate sweep
    for lr in (1e-4, 3e-4, 1e-3):

        variants[f"lr_{lr}"] = (
            OnlineAblationGate(
                **common,
                lr=lr,
            )
        )

    # Weight decay sweep
    for wd in (0.0, 0.01, 0.1, 0.3):

        variants[f"wd_{wd}"] = (
            OnlineAblationGate(
                **common,
                weight_decay=wd,
            )
        )

    return variants


def evaluate_ablation(
    forecast_path,
    warmup_values,
    config=None,
    K=5,
    seed=685,
    max_steps=None,
    stop_before=None,
):

    if config is None:
        config = ExpertConfig()

    with np.load(forecast_path) as data:

        forecasts = data[
            "forecasts_standardized"
        ]

        targets = data[
            "targets_standardized"
        ]

        covariances = data[
            "error_covariances_standardized"
        ]

        scoring_mask = data[
            "scoring_mask"
        ].astype(bool)

        observed_mask = data[
            "observed_mask"
        ].astype(bool)

        target_indices = data["target_indices"]

        mean = data["normalization_mean"]
        scale = data["normalization_scale"]

    T, L, n = forecasts.shape

    if L != config.max_order:
        raise ValueError("Expert configuration mismatch.")

    targets = targets.reshape(T, n)

    scoring_mask &= observed_mask.reshape(
        T, n
    ).all(axis=1)

    if not np.all(np.diff(target_indices) == 1):
        raise ValueError("Noncontiguous target indices.")

    if target_indices[0] != 5 * L:
        raise ValueError("Incorrect warm-up boundary.")

    if stop_before is not None:

        T = min(
            T,
            np.searchsorted(
                target_indices,
                stop_before,
            ),
        )

    if max_steps is not None:
        T = min(T, max_steps)

    variants = build_variants(
        L=L, K=K, n=n, seed=seed
    )

    warmup_errors = build_warmup_errors(
        warmup_values,
        config=config,
        K=K,
    )

    for gate in variants.values():

        if hasattr(gate, "initialize_history"):
            gate.initialize_history(warmup_errors)

    # Last observation available before first prediction.
    recent_x = (
        np.asarray(warmup_values[-1])
        - mean
    ) / scale

    recent_x = np.asarray(
        recent_x
    ).reshape(n)

    losses = {
        name: [] for name in variants
    }

    weight_history = {
        name: [] for name in variants
    }

    scored_indices = []

    for t in range(T):

        yhat = forecasts[t]

        predictions = {}

        # Predict before revealing the target.
        for name, gate in variants.items():

            if isinstance(gate, OnlineAblationGate):

                prediction = gate.predict(
                    yhat,
                    recent_x=recent_x,
                    covariances=covariances[t],
                )

            else:
                prediction = gate.predict(yhat)

            predictions[name] = prediction

            weights = gate.get_weights()

            if not np.isfinite(prediction).all():
                raise RuntimeError(
                    f"Nonfinite prediction: {name}"
                )

            np.testing.assert_allclose(
                weights.sum(),
                1.0,
                atol=1e-6,
            )

            weight_history[name].append(
                weights.copy()
            )

        # Reveal the target only after prediction.
        target = targets[t]

        if scoring_mask[t]:

            scored_indices.append(
                target_indices[t]
            )

            for name, prediction in predictions.items():

                error = np.sum(
                    (target - prediction) ** 2
                )

                losses[name].append(float(error))

        # Skip learning on incomplete target rows.
        if observed_mask[t].all():

            for name, gate in variants.items():

                gate.update(
                    target,
                    yhat,
                    mixture=predictions[name],
                )

        else:

            for gate in variants.values():

                if hasattr(gate, "discard_pending"):
                    gate.discard_pending()

        # Available only for the next prediction.
        recent_x = target.copy()

    if not scored_indices:
        raise RuntimeError("No scored observations.")

    mse = {
        name: float(np.mean(errors))
        for name, errors in losses.items()
    }

    baseline = mse["fixed_share"]

    rows = []

    for name, value in mse.items():

        improvement = (
            100 * (baseline - value) / baseline
            if baseline > 0
            else float("nan")
        )

        rows.append({
            "variant": name,
            "seed": seed,
            "mse": value,
            "improvement_pct": improvement,
            "scored_steps": len(scored_indices),
        })

    return {
        "rows": rows,
        "losses": losses,
        "weights": weight_history,
        "target_indices": target_indices[:T],
        "scored_indices": np.asarray(scored_indices),
        "learned_parameters": variants[
            "learnable_backbone"
        ].get_hyperparameters(),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--all",
        action="store_true",
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    root = Path("data/generated")

    if args.all:

        datasets = sorted(
            root.rglob("observations.npz")
        )

    else:

        datasets = [
            root
            / "stationary/n1/seed_685"
            / "observations.npz"
        ]

    all_rows = []

    for dataset in datasets:

        relative = dataset.parent.relative_to(root)

        forecast_path = (
            Path("outputs/experts_fpe/synthetic")
            / relative
            / "forecasts.npz"
        )

        seed = int(
            dataset.parent.name.split("_")[-1]
        )

        with np.load(dataset) as data:

            values = data["observations_raw"]

        config = ExpertConfig(
            max_order=8,
            forgetting_factor=0.99,
        )

        print(f"\nDataset: {relative}", flush=True)

        results = evaluate_ablation(
            forecast_path=forecast_path,
            warmup_values=values[:40],
            config=config,
            seed=seed,
            max_steps=args.max_steps,
        )

        for row in results["rows"]:

            row["dataset"] = str(relative)

            all_rows.append(row)

            print(
                f"{row['variant']:30s}"
                f"MSE={row['mse']:.6f} "
                f"Improvement="
                f"{row['improvement_pct']:.3f}%"
            )

        print(
            "Learned parameters:",
            results["learned_parameters"],
        )

    output_dir = Path("results/gates")
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        "ablation_smoke_test.csv"
        if args.max_steps is not None
        else "ablation_results.csv"
    )

    output_path = output_dir / filename

    with output_path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "variant",
                "seed",
                "mse",
                "improvement_pct",
                "scored_steps",
            ],
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()