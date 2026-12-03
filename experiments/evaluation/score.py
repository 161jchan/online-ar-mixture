"""Score the four tuned gates and Kurt's causal baselines and hindsight oracles."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.evaluate import RLSStacker, compare


GATES = ("uniform", "hedge", "fixed_share", "residual")
ORACLES = ("best_fixed", "segment_oracle", "step_oracle")
METHODS = (*GATES, "rls", "fpe", *ORACLES)
METRICS = ("mse_standardized", "mse_raw", *(f"regret_{oracle}" for oracle in ORACLES))
LABELS = ("Uniform", "Hedge", "Fixed Share", "Residual gate", "RLS", "FPE",
          "Best fixed", "Segment oracle", "Step oracle")
COLORS = ("#7f848b", "#6b58b2", "#2477a8", "#d05b18", "#287d58", "#b24368",
          "#685a41", "#296f73", "#292c35")


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def protocol(repo, mode, dataset, indices):
    if mode == "real":
        path = repo / "outputs/experts_fpe/real" / dataset / "frozen_protocol.json"
        start = json.loads(path.read_text())["split_index"]
        return start, (indices - start) // 500
    truth = json.loads((repo / "data/generated" / dataset / "ground_truth.json").read_text())
    switches = [truth["jump_index"]] if truth["kind"] == "drifting" else truth.get("switch_indices", [])
    return 0, np.searchsorted(switches, indices, side="right")


def raw_baselines(experts, score, segments, expected_std):
    """Score the same standardized-selected predictions in original channel units."""
    targets = experts["targets_standardized"]
    scale = experts["normalization_scale"]
    forecasts = experts["forecasts_standardized"]
    rls = np.empty_like(targets)
    stacker = RLSStacker(forecasts.shape[1])
    for t, (x, y, observed) in enumerate(zip(forecasts, targets, experts["observed_mask"])):
        rls[t] = stacker.predict(x)
        stacker.update(x, y, observed)
    scored = forecasts[score]
    truth = targets[score]
    row = np.arange(len(truth))
    errors = np.square(scored - truth[:, None, :]).sum(axis=2)
    segment_choice = np.empty(len(truth), dtype=int)
    for segment in np.unique(segments[score]):
        members = segments[score] == segment
        segment_choice[members] = errors[members].sum(axis=0).argmin()
    predictions = {
        "rls": rls[score], "fpe": experts["fpe_forecasts_standardized"][score],
        "uniform": scored.mean(axis=1), "best_fixed": scored[:, errors.sum(axis=0).argmin()],
        "segment_oracle": scored[row, segment_choice], "step_oracle": scored[row, errors.argmin(axis=1)],
    }
    raw = {}
    for method, predictions_z in predictions.items():
        error = predictions_z - truth
        np.testing.assert_allclose(np.square(error).sum(axis=1), expected_std[method], rtol=1e-11, atol=1e-12)
        raw[method] = np.square(error * scale).sum(axis=1)
    return raw


def save_figure(output, title, indices, losses, decayed):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.35]})
    fig.subplots_adjust(top=0.88, bottom=0.21, right=0.98, left=0.085, hspace=0.27)
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.085, ha="left")
    for method in ("fixed_share", "residual"):
        k = METHODS.index(method)
        axes[0].plot(indices, losses[:, k], color=COLORS[k], linewidth=0.65, alpha=0.68, label=LABELS[k])
    axes[0].set_title("One-step squared error, summed across standardized channels", loc="left", fontsize=10)
    axes[0].set_ylabel("Squared error")
    axes[0].legend(ncol=2, frameon=True, loc="upper right", fontsize=8)
    for k, method in enumerate(METHODS):
        axes[1].plot(indices, decayed[:, k], color=COLORS[k], label=LABELS[k],
                     linewidth=1.4 if method == "residual" else 1, linestyle="--" if method in ORACLES else "-")
    axes[1].set_title("Exponentially weighted loss on scored steps (β = 0.99)", loc="left", fontsize=10)
    axes[1].set_ylabel("Decayed loss")
    axes[1].set_xlabel("Target index")
    for ax in axes:
        ax.margins(x=0.004)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.52, 0.025))
    fig.savefig(output / "losses.png", dpi=132)
    plt.close(fig)


def evaluate(repo, mode, dataset, gate_path, output, committed, reproduced):
    expert_path = repo / "outputs/experts_fpe" / mode / dataset / "forecasts.npz"
    with np.load(expert_path, allow_pickle=False) as experts, np.load(gate_path, allow_pickle=False) as gates:
        indices = experts["target_indices"]
        if len(indices) != len(np.unique(indices)) or not (np.diff(indices) > 0).all():
            raise ValueError(f"Nonmonotone target indices in {dataset}")
        for key in ("target_indices", "observed_mask", "targets_standardized", "normalization_mean", "normalization_scale"):
            np.testing.assert_array_equal(gates[key], experts[key], err_msg=f"{dataset} {key}")
        np.testing.assert_allclose(gates["targets_raw"], experts["targets_raw"], atol=1e-10, rtol=1e-11)
        start, segments = protocol(repo, mode, dataset, indices)
        score = experts["scoring_mask"] & (indices >= start)
        np.testing.assert_array_equal(score, gates["scoring_mask"])
        np.testing.assert_array_equal(score, experts["observed_mask"].all(axis=1) & (indices >= start))
        scored_indices, std, _, baseline_rows = compare(experts, segments, score_start=start)
        np.testing.assert_array_equal(scored_indices, gates["target_indices"][score])
        raw = raw_baselines(experts, score, segments, std)
        verification = []
        metadata = {"mode": mode, "dataset": dataset, "setting": str(Path(dataset).parent) if mode == "synthetic" else dataset,
                    "seed": int(committed[(dataset, "residual")]["seed"])}
        forecasts = experts["forecasts_standardized"]
        for gate in GATES:
            predicted_z = gates[gate + "_predictions_standardized"]
            predicted_raw = gates[gate + "_predictions_raw"]
            weights = gates[gate + "_weights"]
            np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-6)
            if not np.isfinite(weights).all() or np.min(weights) < -1e-7:
                raise ValueError(f"Invalid {dataset} {gate} weights")
            np.testing.assert_allclose(np.einsum("tk,tkn->tn", weights, forecasts), predicted_z, rtol=3e-6, atol=4e-6)
            z_error = predicted_z[score] - gates["targets_standardized"][score]
            vector_loss = np.square(z_error).sum(axis=1)
            raw_loss = np.square(z_error * experts["normalization_scale"]).sum(axis=1)
            np.testing.assert_allclose(vector_loss, gates[gate + "_losses_standardized"][score])
            np.testing.assert_allclose(raw_loss, gates[gate + "_losses_raw"][score])
            np.testing.assert_allclose(raw_loss, np.square(predicted_raw[score] - gates["targets_raw"][score]).sum(axis=1),
                                       atol=1e-10, rtol=1e-10)
            if gate == "uniform":
                np.testing.assert_allclose(vector_loss, std[gate], rtol=1e-10, atol=1e-12)
            std[gate], raw[gate] = vector_loss, raw_loss
            official = committed[(dataset, gate)]
            fresh = reproduced[(dataset, gate)] if reproduced is not None else None
            if int(official["scored_steps"]) != score.sum() or (fresh and int(fresh["scored_steps"]) != score.sum()):
                raise ValueError(f"Scored count does not match reference for {dataset} {gate}")
            if fresh or mode == "real":
                reference = fresh or official
                np.testing.assert_allclose([vector_loss.mean(), raw_loss.mean()],
                                           [float(reference["mse_standardized"]), float(reference["mse_raw"])],
                                           rtol=1e-10, atol=1e-12)
            verification.append({
                **metadata, "method": gate, "scored_targets": len(scored_indices),
                "mse_standardized": vector_loss.mean(), "reference_table_mse_standardized": official["mse_standardized"],
                "delta_standardized_vs_reference_table": vector_loss.mean() - float(official["mse_standardized"]),
                "mse_raw": raw_loss.mean(), "reference_table_mse_raw": official["mse_raw"],
                "delta_raw_vs_reference_table": raw_loss.mean() - float(official["mse_raw"]),
                "export_summary_mse_standardized": fresh["mse_standardized"] if fresh else "",
                "export_summary_mse_raw": fresh["mse_raw"] if fresh else "",
            })
        std_matrix = np.column_stack([std[m] for m in METHODS])
        raw_matrix = np.column_stack([raw[m] for m in METHODS])
        if not np.isfinite(std_matrix).all() or not np.isfinite(raw_matrix).all():
            raise ValueError(f"Nonfinite scored loss in {dataset}")
        decayed = np.empty_like(std_matrix)
        running = np.zeros(len(METHODS))
        for i, losses in enumerate(std_matrix):
            running = 0.99 * running + 0.01 * losses
            decayed[i] = running
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "losses.npz", methods=METHODS, target_indices=scored_indices,
                            segments=segments[score], standardized=std_matrix, raw=raw_matrix, decayed_standardized=decayed)
        save_figure(output, dataset.replace("/", "  /  "), scored_indices, std_matrix, decayed)
        totals = std_matrix.sum(axis=0)
        rows = []
        for k, method in enumerate(METHODS):
            row = {**metadata, "method": method, "scored_targets": len(scored_indices), "channels": forecasts.shape[2],
                   "best_fixed_ar_order": baseline_rows[0]["best_fixed_ar_order"],
                   "mse_standardized": std_matrix[:, k].mean(), "mse_raw": raw_matrix[:, k].mean(),
                   **{f"regret_{o}": totals[k] - totals[METHODS.index(o)] for o in ORACLES}}
            rows.append(row)
        return rows, verification


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["mode"], row["setting"], row["method"])].append(row)
    result = []
    for (mode, setting, method), values in groups.items():
        result_row = {"mode": mode, "setting": setting, "method": method, "seeds": len(values)}
        for key in METRICS:
            sample = [r[key] for r in values]
            result_row[f"{key}_mean"] = np.mean(sample)
            result_row[f"{key}_sample_sd"] = np.std(sample, ddof=1) if len(values) > 1 else ""
        result.append(result_row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Project checkout with expert archives and results")
    parser.add_argument("--synthetic-run", type=Path, help="Runner root containing outputs/tuned_gates and results/gates")
    parser.add_argument("--real-run", type=Path, help="Optional fresh real runner root (defaults to repo archives)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("all", "real", "synthetic"), default="all")
    args = parser.parse_args()
    all_rows, all_checks = [], []
    for mode in ("real", "synthetic") if args.mode == "all" else (args.mode,):
        run_root = args.synthetic_run if mode == "synthetic" else args.real_run
        run_root = run_root or args.repo
        name = Path("results") / "gates" / f"tuned_{mode}_results.csv"
        def reference(path):
            return {(r["dataset"], r["model"]): r for r in read_csv(path)}
        reference_path = args.repo / name
        # The real one-pass summary travels with its saved exports and may be
        # absent from a clean clone. Synthetic runs have a tracked reference.
        if mode == "real" and not reference_path.exists():
            reference_path = run_root / name
        committed = reference(reference_path)
        # The archived CPU replay and the original synthetic table differ
        # slightly across PyTorch builds. Check the archive against its own
        # runner output and report deltas to the original table separately.
        export_summary = run_root / name
        if mode == "synthetic" and args.synthetic_run is None:
            archived_summary = args.repo / "results/evaluation/reproduced_synthetic_gates.csv"
            if archived_summary.is_file():
                export_summary = archived_summary
        reproduced = reference(export_summary)
        for dataset in sorted({dataset for dataset, _ in committed}):
            stream = Path(mode) / dataset
            path = run_root / "outputs/tuned_gates" / stream / "predictions.npz"
            rows, checks = evaluate(args.repo, mode, dataset, path, args.output / "per_run" / stream, committed, reproduced)
            all_rows.extend(rows)
            all_checks.extend(checks)
            print(f"{stream}: {rows[0]['scored_targets']} targets, {len(rows)} methods", flush=True)
    write_csv(args.output / "run_metrics.csv", all_rows)
    write_csv(args.output / "group_metrics.csv", group_rows(all_rows))
    write_csv(args.output / "verification.csv", all_checks)


if __name__ == "__main__":
    main()
