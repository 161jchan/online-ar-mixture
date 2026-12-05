"""Select a forgetting factor per synthetic setting, then compare it on fresh streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from data import DataConfig, generate_drifting_ar1, generate_stationary_ar4, generate_switching_ar
from experiments.evaluate_tuned_gates import build_gates
from experiments.evaluate import compare
from experiments.evaluation.joint_real import JointForecasts
from experiments.evaluation.score import GATES, group_rows, raw_baselines, summarize_losses, write_csv
from experiments.experts_fpe import LAMBDAS, run_stream, write_json
from experiments.generate_synthetic import cases, check_series
from experiments.tune_gates import score_gate
from experts.online import ExpertConfig
from gates.warmup import build_warmup_errors

DEVELOPMENT = (685, 686, 687)
CONFIRMATION = (688, 689, 690)
DEFAULT = 0.99
GATE_SETTINGS = Path("results/gates/selected_synthetic_hyperparameters.json")


def settings():
    return {
        f"{kind}/n{n}" + (f"/T{period}" if period else ""): (kind, n, period)
        for kind, n, period in cases()
    }


def development_trial(job):
    setting, seed, forgetting, parameters = job
    with np.load(Path("data/generated") / setting / f"seed_{seed}/observations.npz") as data:
        values = data["observations_raw"]
    config = ExpertConfig(forgetting_factor=forgetting)
    arrays, _ = run_stream(values, config, verify=False)
    stream = {
        "L": config.max_order, "n": values.shape[1],
        "forecasts": arrays["forecasts_standardized"],
        "targets": arrays["targets_standardized"],
        "observed": arrays["observed_mask"], "scoring": arrays["scoring_mask"],
        "history": build_warmup_errors(values[:config.warmup_length], config, K=5),
    }
    gate = build_gates(stream, parameters, seed)["residual"]
    mse, count = score_gate(gate, stream)
    if count != 9960:
        raise ValueError(f"Unexpected development target count for {setting}, seed {seed}")
    return dict(setting=setting, seed=seed, forgetting_factor=forgetting, scored_targets=count,
                residual_mse_standardized=mse)


def choose(trials):
    candidates = []
    for factor in LAMBDAS:
        sample = [r for r in trials if r["forgetting_factor"] == factor]
        if sorted(r["seed"] for r in sample) != list(DEVELOPMENT):
            raise ValueError("Each candidate needs exactly one result per development seed")
        losses = [r["residual_mse_standardized"] for r in sample]
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite development loss")
        candidates.append(dict(forgetting_factor=factor, mean=np.mean(losses), sample_sd=np.std(losses, ddof=1)))
    best = min(candidates, key=lambda c: (c["mean"], abs(c["forgetting_factor"] - DEFAULT)))
    return best["forgetting_factor"], candidates


def select(output, pool):
    if set(DEVELOPMENT) & set(CONFIRMATION):
        raise ValueError("Development and confirmation seeds must be disjoint")
    output.mkdir(parents=True, exist_ok=False)
    selected = json.loads(GATE_SETTINGS.read_text())
    gates = {setting: selected[f"{setting}/seed_685"] for setting in settings()}
    jobs = [(setting, seed, factor, gates[setting])
            for setting in settings() for seed in DEVELOPMENT for factor in LAMBDAS]
    trials = []
    for row in pool.map(development_trial, jobs):
        trials.append(row)
        print("Development", len(trials), "/", len(jobs), row["setting"], flush=True)
    choices = {}
    grid = []
    for setting in settings():
        factor, candidates = choose([r for r in trials if r["setting"] == setting])
        choices[setting] = dict(forgetting_factor=factor, gates=gates[setting])
        grid.extend(dict(setting=setting, **c, selected=c["forgetting_factor"] == factor) for c in candidates)
    write_csv(output / "development_by_seed.csv", trials)
    write_csv(output / "development_grid.csv", grid)
    write_json(output / "selection.json", dict(
        development_seeds=DEVELOPMENT, confirmation_seeds=CONFIRMATION,
        candidates=LAMBDAS, reference=DEFAULT, warmup=40, L=8, K=5,
        criterion="Minimum mean standardized residual MSE across development seeds. Ties favor 0.99, then grid order.",
        settings=choices,
    ))


def confirmation_stream(setting, seed):
    kind, channels, period = settings()[setting]
    cfg = DataConfig(seed=seed, channels=channels)
    if kind == "stationary":
        values, truth = generate_stationary_ar4(cfg)
    elif kind == "switching":
        values, truth = generate_switching_ar(cfg, period)
    else:
        values, truth = generate_drifting_ar1(cfg)
    check = check_series(values, truth)
    switches = [truth["jump_index"]] if kind == "drifting" else truth.get("switch_indices", [])
    return values, switches, check["observations_sha256"]


def score_bank(values, switches, setting, seed, factor, parameters):
    config = ExpertConfig(forgetting_factor=factor)
    gates = JointForecasts(values[:config.warmup_length], config, parameters, seeds=(seed,))
    arrays, _ = run_stream(values, config, forecaster=gates, verify=False)
    arrays["rls_predictions_standardized"] = np.asarray(gates.rls_predictions)
    indices = arrays["target_indices"]
    np.testing.assert_array_equal(indices, np.arange(40, 10000))
    np.testing.assert_array_equal(arrays["targets_raw"], values[40:])
    np.testing.assert_allclose(arrays["normalization_scale"], np.std(values[:40], axis=0))
    segments = np.searchsorted(switches, indices, side="right")
    scored, std, _, baselines = compare(arrays, segments)
    np.testing.assert_array_equal(scored, indices)
    raw = raw_baselines(arrays, arrays["scoring_mask"], segments, std)
    _, _, archive = next(gates.export(arrays, 0))
    for method in GATES:
        std[method] = archive[f"{method}_losses_standardized"]
        raw[method] = archive[f"{method}_losses_raw"]
    meta = dict(setting=setting, dataset=f"{setting}/seed_{seed}", seed=seed, forgetting_factor=factor)
    rows, _, _, _ = summarize_losses(meta, std, raw, values.shape[1], baselines[0]["best_fixed_ar_order"])
    return rows


def paired_trial(job):
    setting, seed, choice = job
    values, switches, digest = confirmation_stream(setting, seed)
    values.flags.writeable = False
    banks = {}
    rows = []
    for arm, factor in (("fixed", DEFAULT), ("selected", choice["forgetting_factor"])):
        # Identical settings are one fit, reported on both sides of the comparison.
        if factor not in banks:
            banks[factor] = score_bank(values, switches, setting, seed, factor, choice["gates"])
        rows.extend(dict(mode=arm, **row, observations_sha256=digest) for row in banks[factor])
    return rows


def paired_summary(rows, choices):
    result = []
    for setting, choice in choices.items():
        subset = [r for r in rows if r["setting"] == setting and r["method"] == "residual"]
        errors = {}
        for arm in ("fixed", "selected"):
            sample = sorted((r for r in subset if r["mode"] == arm), key=lambda r: r["seed"])
            if [r["seed"] for r in sample] != list(CONFIRMATION):
                raise ValueError("Incomplete paired experiment")
            errors[arm] = np.array([r["mse_standardized"] for r in sample])
        fixed, selected = errors["fixed"], errors["selected"]
        change = fixed - selected
        result.append(dict(
            setting=setting, selected_lambda=choice["forgetting_factor"], seeds=len(change),
            fixed_mse_mean=fixed.mean(), fixed_mse_sample_sd=fixed.std(ddof=1),
            selected_mse_mean=selected.mean(), selected_mse_sample_sd=selected.std(ddof=1),
            mse_reduction_mean=change.mean(), mse_reduction_sample_sd=change.std(ddof=1),
            reduction_pct=100 * change.mean() / fixed.mean(), wins=int((change > 0).sum()),
            ties=int((change == 0).sum()),
        ))
    return result


def confirm(output, pool):
    # Finish and persist every selection before generating any confirmation sequence.
    protocol = json.loads((output / "selection.json").read_text())
    if (protocol["development_seeds"] != list(DEVELOPMENT)
            or protocol["confirmation_seeds"] != list(CONFIRMATION) or set(DEVELOPMENT) & set(CONFIRMATION)
            or set(protocol["settings"]) != set(settings())):
        raise ValueError("Selection does not match the expected settings and disjoint seeds")
    choices = protocol["settings"]
    jobs = [(setting, seed, choice) for setting, choice in choices.items() for seed in CONFIRMATION]
    rows = []
    for index, pair in enumerate(pool.map(paired_trial, jobs), start=1):
        rows.extend(pair)
        print("Confirmation", index, "/", len(jobs), pair[0]["dataset"], flush=True)
    summary = group_rows(rows)
    for row in summary:
        row["forgetting_factor"] = DEFAULT if row["mode"] == "fixed" else choices[row["setting"]]["forgetting_factor"]
    paired = paired_summary(rows, choices)
    write_csv(output / "confirmation_by_seed.csv", rows)
    write_csv(output / "confirmation_by_method.csv", summary)
    write_csv(output / "paired_comparison.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New experiment directory")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--stage", choices=("select", "confirm", "both"), default="both")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.stage in ("select", "both"):
            select(args.output, pool)
        if args.stage in ("confirm", "both"):
            confirm(args.output, pool)


if __name__ == "__main__":
    main()
