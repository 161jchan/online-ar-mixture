"""Score the four tuned gates and Kurt's causal baselines and hindsight oracles."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.evaluation.figures import LABELS as DATASETS, STYLE, plt

from experiments.evaluate import compare, rls_predictions
from experiments.evaluate_tuned_gates import REAL_DATASETS, REAL_SEEDS


GATES = ("uniform", "hedge", "fixed_share", "residual")
ORACLES = ("best_fixed", "segment_oracle", "step_oracle")
METHODS = (*GATES, "rls", "fpe", *ORACLES)
METRICS = ("mse_standardized", "mse_raw", "final_decayed_loss", *(f"regret_{oracle}" for oracle in ORACLES))
LABELS = ("Uniform", "Hedge", "Fixed-share", "Residual gate", "RLS", "FPE",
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
    if mode == "real_development":
        return 0, (indices - indices[0]) // 500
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
    rls = rls_predictions(experts)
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


@plt.rc_context(STYLE)
def save_figure(output, title, indices, losses, decayed, filename="losses.png"):
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.3]})
    fig.subplots_adjust(top=.9, bottom=.225, left=.10, right=.985, hspace=.19)
    axes[0].set_title(title, pad=7)
    for method in ("fixed_share", "residual"):
        k = METHODS.index(method)
        axes[0].plot(indices, losses[:, k], color=COLORS[k], lw=.4, alpha=.78, label=LABELS[k])
    axes[0].set_ylabel("Squared error")
    axes[0].legend(ncol=2, frameon=True, framealpha=.95, fancybox=False, edgecolor="0.8",
                   loc="upper right", fontsize=8, borderpad=.3, columnspacing=1)
    for k, method in enumerate(METHODS):
        axes[1].plot(indices, decayed[:, k], color=COLORS[k], label=LABELS[k],
                     lw=1 if method == "residual" else .78, ls="--" if method in ORACLES else "-",
                     zorder=4 if method == "residual" else 2)
    axes[1].set_ylabel(r"EWMA loss ($\beta=0.99$)")
    axes[1].set_xlabel("Target index")
    for ax in axes:
        ax.margins(x=.002)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", lw=.35, color="0.88")
        ax.set_axisbelow(True)
        ax.tick_params(top=True, right=True)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, columnspacing=1.2, handletextpad=.45,
               bbox_to_anchor=(.54, .005))
    fig.savefig(output / filename)
    plt.close(fig)


def index_runs(rows):
    """Keep each gate initialization distinct even when the dataset name is shared."""
    runs = defaultdict(dict)
    for row in rows:
        key = (row["dataset"], int(row["seed"]))
        model = row["model"]
        if model in runs[key]:
            raise ValueError(f"Duplicate gate row for {key}, {model}")
        runs[key][model] = row
    for key, models in runs.items():
        if set(models) != set(GATES):
            raise ValueError(f"Incomplete gate results for {key}")
    return dict(runs)


def real_layout(runs, mode):
    expected = {(name, seed) for name in REAL_DATASETS for seed in REAL_SEEDS}
    if set(runs) == expected:
        return "seeded"
    if mode == "real" and set(runs) == {(name, 685) for name in REAL_DATASETS}:
        return "legacy"
    raise ValueError(f"Expected complete real-data runs, missing {sorted(expected - set(runs))}")


def development_prefix(repo, dataset, experts):
    """Use only the frozen development prefix for both RLS and hindsight selections."""
    protocol_path = repo / "outputs/experts_fpe/real" / dataset / "frozen_protocol.json"
    split = json.loads(protocol_path.read_text())["split_index"]
    stop = np.searchsorted(experts["target_indices"], split)
    series = ("target_indices", "observed_mask", "scoring_mask", "forecasts_standardized",
              "fpe_forecasts_standardized", "targets_standardized", "targets_raw")
    prefix = {key: experts[key][:stop] for key in series}
    if "rls_predictions_standardized" in experts:
        prefix["rls_predictions_standardized"] = experts["rls_predictions_standardized"][:stop]
    for key in ("normalization_mean", "normalization_scale"):
        prefix[key] = experts[key]
    return prefix


def evaluate(repo, mode, dataset, seed, gate_path, output, committed, reproduced):
    source = "synthetic" if mode == "synthetic" else "real"
    expert_path = repo / "outputs/experts_fpe" / source / dataset / "forecasts.npz"
    with np.load(expert_path, allow_pickle=False) as experts, np.load(gate_path, allow_pickle=False) as gates:
        if mode == "real_development":
            experts = development_prefix(repo, dataset, experts)
        if "seed" in gates:
            np.testing.assert_array_equal(gates["seed"], seed, err_msg=f"Wrong seed for {gate_path}")
        elif mode != "synthetic" and gate_path.parent.name.startswith("seed_") and seed != 685:
            raise ValueError(f"Missing seed metadata in {gate_path}")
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
                    "seed": seed}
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
            official = committed.get(gate)
            fresh = reproduced[gate]
            if int(fresh["scored_steps"]) != score.sum() or (official and int(official["scored_steps"]) != score.sum()):
                raise ValueError(f"Scored count does not match reference for {dataset} {seed} {gate}")
            np.testing.assert_allclose([vector_loss.mean(), raw_loss.mean()],
                                       [float(fresh["mse_standardized"]), float(fresh["mse_raw"])],
                                       rtol=1e-10, atol=1e-12)
            verification.append({
                **metadata, "method": gate, "scored_targets": len(scored_indices),
                "mse_standardized": vector_loss.mean(),
                "reference_table_mse_standardized": official["mse_standardized"] if official else "",
                "delta_standardized_vs_reference_table": vector_loss.mean() - float(official["mse_standardized"]) if official else "",
                "mse_raw": raw_loss.mean(),
                "reference_table_mse_raw": official["mse_raw"] if official else "",
                "delta_raw_vs_reference_table": raw_loss.mean() - float(official["mse_raw"]) if official else "",
                "export_summary_mse_standardized": fresh["mse_standardized"],
                "export_summary_mse_raw": fresh["mse_raw"],
            })
        rows, std_matrix, raw_matrix, decayed = summarize_losses(
            metadata, std, raw, forecasts.shape[2], baseline_rows[0]["best_fixed_ar_order"]
        )
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "losses.npz", methods=METHODS, target_indices=scored_indices,
                            segments=segments[score], standardized=std_matrix, raw=raw_matrix, decayed_standardized=decayed)
        if mode == "synthetic":
            title = f"{DATASETS[metadata['setting']]}, seed {seed}"
        else:
            split = "development prefix" if mode == "real_development" else "holdout"
            title = f"{DATASETS[dataset]}, {split}, seed {seed}"
        save_figure(output, title, scored_indices, std_matrix, decayed)
        return rows, verification


def summarize_losses(metadata, std, raw, channels, best_order):
    """Use the same loss, decay and cumulative regret definitions in every experiment."""
    std_matrix = np.column_stack([std[m] for m in METHODS])
    raw_matrix = np.column_stack([raw[m] for m in METHODS])
    if not np.isfinite(std_matrix).all() or not np.isfinite(raw_matrix).all():
        raise ValueError(f"Nonfinite scored loss in {metadata['dataset']}")
    decayed = np.empty_like(std_matrix)
    running = np.zeros(len(METHODS))
    for i, losses in enumerate(std_matrix):
        running = 0.99 * running + 0.01 * losses
        decayed[i] = running
    totals = std_matrix.sum(axis=0)
    rows = []
    for k, method in enumerate(METHODS):
        row = {**metadata, "method": method, "scored_targets": len(std_matrix), "channels": channels,
               "best_fixed_ar_order": best_order,
               "mse_standardized": std_matrix[:, k].mean(), "mse_raw": raw_matrix[:, k].mean(),
               "final_decayed_loss": decayed[-1, k],
               **{f"regret_{o}": totals[k] - totals[METHODS.index(o)] for o in ORACLES}}
        rows.append(row)
    return rows, std_matrix, raw_matrix, decayed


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
            sd = ""
            if len(values) > 1:
                sd = 0.0 if min(sample) == max(sample) else np.std(sample, ddof=1)
            result_row[f"{key}_sample_sd"] = sd
        result.append(result_row)
    return result


def plot_real_means(root, dataset, development):
    """Average losses at matched target times across seeds, without averaging predictions."""
    records = []
    for seed in REAL_SEEDS:
        with np.load(root / f"seed_{seed}" / "losses.npz") as archive:
            np.testing.assert_array_equal(archive["methods"], METHODS)
            if records:
                np.testing.assert_array_equal(archive["target_indices"], indices)
            indices = archive["target_indices"]
            records.append((archive["standardized"], archive["decayed_standardized"]))
    losses, decayed = np.mean(records, axis=0)
    split = "development prefix" if development else "holdout"
    title = f"{DATASETS[dataset]}, {split}, mean over {len(records)} initializations"
    save_figure(root, title, indices, losses, decayed, filename="mean-losses.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Project checkout with expert archives and results")
    parser.add_argument("--synthetic-run", type=Path, help="Runner root containing outputs/tuned_gates and results/gates")
    parser.add_argument("--real-run", type=Path, help="Optional fresh real runner root (defaults to repo archives)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("all", "real", "synthetic", "real_development"), default="all")
    args = parser.parse_args()
    all_rows, all_checks = [], []
    for mode in ("real", "synthetic") if args.mode == "all" else (args.mode,):
        run_root = args.synthetic_run if mode == "synthetic" else args.real_run
        joint = args.repo / "results/evaluation/joint-real"
        if mode == "real" and run_root is None and joint.is_dir():
            run_root = joint
        run_root = run_root or args.repo
        development = mode == "real_development"
        filename = "tuned_real_results_development.csv" if development else f"tuned_{mode}_results.csv"
        name = Path("results/gates") / filename
        export_summary = run_root / name
        if mode == "synthetic" and args.synthetic_run is None:
            archived_summary = args.repo / "results/evaluation/reproduced_synthetic_gates.csv"
            if archived_summary.is_file():
                export_summary = archived_summary
        reproduced = index_runs(read_csv(export_summary))
        # A joint run contains the freshly rebuilt expert bank and RLS stream.
        source = args.repo
        if mode != "synthetic" and (run_root / "outputs/experts_fpe/real").is_dir():
            source = run_root
        reference_path = source / name
        committed = index_runs(read_csv(reference_path)) if reference_path.is_file() and not development else {}
        if mode == "synthetic" and set(reproduced) != set(committed):
            raise ValueError("Synthetic run does not match the reference dataset and seed list")
        seeded = mode != "synthetic" and real_layout(reproduced, mode) == "seeded"
        for (dataset, seed), models in sorted(reproduced.items()):
            stream = Path(mode) / dataset
            if seeded:
                stream = stream / f"seed_{seed}"
            path = run_root / "outputs/tuned_gates" / stream / "predictions.npz"
            rows, checks = evaluate(source, mode, dataset, seed, path, args.output / "per_run" / stream,
                                    committed.get((dataset, seed), {}), models)
            all_rows.extend(rows)
            all_checks.extend(checks)
            print(f"{stream}: {rows[0]['scored_targets']} targets, {len(rows)} methods", flush=True)
        if seeded:
            for dataset in REAL_DATASETS:
                plot_real_means(args.output / "per_run" / mode / dataset, dataset, development)
    write_csv(args.output / "run_metrics.csv", all_rows)
    write_csv(args.output / "group_metrics.csv", group_rows(all_rows))
    write_csv(args.output / "verification.csv", all_checks)


if __name__ == "__main__":
    main()
