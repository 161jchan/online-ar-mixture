"""Test one causal exponential-smoothing expert alongside the eight AR experts."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import torch

from experiments.evaluate_tuned_gates import build_gates
from experiments.tune_gates import load_stream


def run_seed(seed, repo, gate_root):
    torch.set_num_threads(1)
    setting = Path("switching/n3/T500")
    stream_id = setting / f"seed_{seed}"
    expert_dir = repo / "outputs/experts_fpe/synthetic" / stream_id
    with np.load(repo / "data/generated" / stream_id / "observations.npz") as observations:
        values = observations["observations_raw"]
    stream = load_stream(expert_dir, values)
    with np.load(expert_dir / "forecasts.npz") as experts:
        indices = experts["target_indices"]
        scale = experts["normalization_scale"]
        mean = experts["normalization_mean"]
    with np.load(gate_root / stream_id / "predictions.npz") as gates:
        np.testing.assert_array_equal(indices, gates["target_indices"])
        np.testing.assert_array_equal(stream["scoring"], gates["scoring_mask"])
        base = {k: gates[k + "_losses_standardized"] for k in ("residual", "fixed_share")}
    assert np.all(stream["scoring"]) and np.all(stream["observed"])
    selected = json.loads((repo / "results/gates/selected_synthetic_hyperparameters.json").read_text())
    models = build_gates(dict(L=9, n=3), selected[str(setting / "seed_685")], seed)
    gates = {k: models[k] for k in base}
    # A level forecast at t uses only observations through t-1.
    levels = np.empty_like(values)
    levels[0] = values[0]
    for t in range(1, len(values)):
        levels[t] = 0.2 * values[t - 1] + 0.8 * levels[t - 1]
    start = indices[0]
    np.testing.assert_array_equal(indices, np.arange(40, len(values)))
    prior = slice(start - 5, start)
    smooth_history = np.square((levels[prior] - values[prior]) / scale).sum(axis=1)
    gates["residual"].initialize_history(np.column_stack((stream["history"], smooth_history)))
    predictions = np.concatenate((stream["forecasts"], ((levels[indices] - mean) / scale)[:, None, :]), axis=1)
    losses = {k: [] for k in gates}
    weights = {k: [] for k in gates}
    for forecast, target in zip(predictions, stream["targets"]):
        for name, gate in gates.items():
            prediction = gate.predict(forecast)
            weights[name].append(gate.get_weights()[-1])
            losses[name].append(np.square(prediction - target).sum())
            gate.update(target, forecast, mixture=prediction)
    result = []
    for name in gates:
        original = float(np.mean(base[name]))
        extended = float(np.mean(losses[name]))
        assert np.isfinite(extended)
        result.append(dict(seed=seed, method=name, scored_targets=len(indices), ar_only_mse=original,
                           ar_plus_smoothing_mse=extended, mean_difference=extended-original,
                           improvement_pct=100*(original-extended)/original,
                           mean_smoothing_weight=np.mean(weights[name])))
    return result


def write(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--synthetic-gates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for run in pool.map(run_seed, (685, 686, 687), repeat(args.repo), repeat(args.synthetic_gates)) for r in run]
    write(args.output / "non_ar_by_seed.csv", rows)
    summary = []
    for method in ("fixed_share", "residual"):
        sample = [r for r in rows if r["method"] == method]
        entry = dict(method=method, seeds=len(sample))
        for col in ("ar_only_mse", "ar_plus_smoothing_mse", "mean_difference", "mean_smoothing_weight"):
            data = [r[col] for r in sample]
            entry[col + "_mean"] = np.mean(data)
            entry[col + "_sample_sd"] = np.std(data, ddof=1)
        summary.append(entry)
    write(args.output / "non_ar_summary.csv", summary)
