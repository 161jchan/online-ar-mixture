"""Paired residual-gate sensitivity on switching n=3, T=500.

Run from the repository root with python -m experiments.evaluation.run_sensitivity.
Only synthetic observations enter this comparison.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.experts_fpe import run_stream
from experts.online import ExpertConfig
from gates.ablation_gate import OnlineAblationGate
from gates.warmup import build_warmup_errors

ROOT = Path("outputs/experts_fpe/synthetic/switching/n3/T500")
SETTINGS = Path("results/gates/selected_synthetic_hyperparameters.json")
SEEDS = (685, 686, 687)
START = 60
# K variants share exactly the same forecast archive.
GROUPS = [(8, .99, (5, 3, 10)), (4, .99, (5,)), (12, .99, (5,)),
          (8, .98, (5,)), (8, .995, (5,))]


def score_gate(arrays, config, values, seed, K, options):
    forecasts = arrays["forecasts_standardized"]
    indices = arrays["target_indices"]
    targets = arrays["targets_standardized"]
    scale = arrays["normalization_scale"]
    assert np.all(arrays["scoring_mask"])
    np.testing.assert_array_equal(indices, np.arange(config.warmup_length, len(values)))
    reference_scale = np.std(values[:40], axis=0)
    residual = OnlineAblationGate(L=config.max_order, n=3, K=K, hidden_dim=64,
                                  seed=seed, architecture="residual",
                                  feature_mode="window_ewma", **options)
    residual.initialize_history(build_warmup_errors(values[:config.warmup_length], config, K))
    errors = np.empty_like(targets)
    for i, (experts, y) in enumerate(zip(forecasts, targets)):
        pred = residual.predict(experts)
        errors[i] = pred - y
        residual.update(y, experts, mixture=pred)
    score = indices >= START
    raw_error = errors[score] * scale
    assert score.sum() == 9940 and np.isfinite(errors).all()
    return {
        "seed": seed, "L": config.max_order, "lambda": config.forgetting_factor, "K": K,
        "scored_targets": int(score.sum()), "raw_vector_mse": np.square(raw_error).sum(axis=1).mean(),
        "common_standardized_mse": np.square(raw_error / reference_scale).sum(axis=1).mean(),
        "own_standardized_mse": np.square(errors[score]).sum(axis=1).mean(),
        "full_own_standardized_mse": np.square(errors).sum(axis=1).mean(),
    }


def run_seed(seed):
    torch.set_num_threads(1)
    selected = json.loads(SETTINGS.read_text())["switching/n3/T500/seed_685"]["residual"]
    options = {key: selected[key] for key in ("eta", "alpha", "lr", "weight_decay")}
    directory = ROOT / f"seed_{seed}"
    with np.load(Path("data/generated/switching/n3/T500") / directory.name / "observations.npz") as data:
        values = data["observations_raw"]
    rows = []
    for order, forgetting, windows in GROUPS:
        config = ExpertConfig(max_order=order, forgetting_factor=forgetting)
        if order == 8 and forgetting == .99:
            with np.load(directory / "forecasts.npz") as data:
                arrays = {key: data[key] for key in ("forecasts_standardized", "target_indices",
                          "targets_standardized", "normalization_scale", "scoring_mask")}
        else:
            arrays, diagnostics = run_stream(values, config, verify=False)
            original = json.loads((directory / f"L{order}_lambda{forgetting:g}" / "summary.json").read_text())
            np.testing.assert_allclose(diagnostics["expert_mse_raw"], original["expert_mse_raw"], rtol=1e-8)
        for window in windows:
            row = score_gate(arrays, config, values, seed, window, options)
            if (order, forgetting, window) == (8, .99, 5):
                with Path("results/gates/tuned_synthetic_results.csv").open(newline="") as f:
                    reference = next(r for r in csv.DictReader(f) if r["dataset"] == f"switching/n3/T500/seed_{seed}" and r["model"] == "residual")
                # PyTorch CPU builds may differ slightly from the original training environment.
                np.testing.assert_allclose(row["full_own_standardized_mse"], float(reference["mse_standardized"]), atol=2e-4, rtol=0)
            rows.append(row)
            print(f"seed={seed} L={order} lambda={forgetting} K={window} raw_MSE={row['raw_vector_mse']:.6f}", flush=True)
    return rows


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation/sensitivity"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = [row for seed_rows in workers.map(run_seed, SEEDS) for row in seed_rows]
    write_rows(args.output / "sensitivity_by_seed.csv", rows)
    means = []
    for order, forgetting, windows in GROUPS:
        for window in windows:
            group = [r for r in rows if (r["L"], r["lambda"], r["K"]) == (order, forgetting, window)]
            assert len(group) == 3
            summary = {"L": order, "lambda": forgetting, "K": window, "seeds": 3, "scored_targets_per_seed": 9940}
            for metric in ("raw_vector_mse", "common_standardized_mse"):
                x = [r[metric] for r in group]
                summary[f"{metric}_mean"] = np.mean(x)
                summary[f"{metric}_sample_sd"] = np.std(x, ddof=1)
            means.append(summary)
    write_rows(args.output / "sensitivity_summary.csv", means)


if __name__ == "__main__":
    main()
