"""Fit fresh AR experts, RLS and all three gate initializations in one chronological loop."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.real import load_real
from experiments.evaluate import RLSStacker
from experiments.evaluate_tuned_gates import (
    REAL_DATASETS, REAL_SEEDS, build_gates, package_predictions, summarize_real_results, write_csv,
)
from experiments.experts_fpe import run_stream, write_json
from experts.online import ExpertConfig
from gates.warmup import build_warmup_errors


class JointForecasts:
    """One shared deterministic bank and independent residual models for each seed."""

    def __init__(self, warmup, config, selected, seeds=REAL_SEEDS):
        self.seeds = tuple(seeds)
        self.rls = RLSStacker(config.max_order)
        self.rls_predictions = []
        history = build_warmup_errors(warmup, config, K=5)
        shape = {"L": config.max_order, "n": warmup.shape[1]}
        self.gates = {}
        for seed in self.seeds:
            models = build_gates(shape, selected, seed)
            residual = models.pop("residual")
            residual.initialize_history(history)
            if seed == self.seeds[0]:
                self.gates.update(models)
            self.gates[seed] = residual
        self.predictions = {key: [] for key in self.gates}
        self.weights = {key: [] for key in self.gates}

    def predict(self, forecasts):
        self.rls_predictions.append(self.rls.predict(forecasts))
        for key, gate in self.gates.items():
            self.predictions[key].append(gate.predict(forecasts).copy())
            self.weights[key].append(gate.get_weights().copy())

    def update(self, forecasts, target, observed):
        self.rls.update(forecasts, target, observed)
        if not observed.all():
            for seed in self.seeds:
                self.gates[seed].discard_pending()
            return
        for key, gate in self.gates.items():
            gate.update(target, forecasts, mixture=self.predictions[key][-1])

    def export(self, arrays, start):
        scoring = arrays["scoring_mask"] & (arrays["target_indices"] >= start)
        for seed in self.seeds:
            keys = {"uniform": "uniform", "hedge": "hedge", "fixed_share": "fixed_share", "residual": seed}
            rows, archive = package_predictions(
                seed, arrays["target_indices"], scoring, arrays["observed_mask"],
                arrays["targets_standardized"], arrays["normalization_mean"], arrays["normalization_scale"],
                {model: self.predictions[key] for model, key in keys.items()},
                {model: self.weights[key] for model, key in keys.items()},
            )
            yield seed, rows, archive


def prepare(dataset, selection, development):
    values, timestamps, observed, metadata = load_real(dataset)
    protocol_path = Path("outputs/experts_fpe/real") / dataset / "frozen_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    config = ExpertConfig(**selection["expert_configuration"])
    split = int(.2 * len(values))
    if split != selection["split_index"] or split != protocol["split_index"]:
        raise ValueError(f"Unexpected split for {dataset}")
    if metadata["sha256"] != protocol["data"]["sha256"]:
        raise ValueError(f"Source data changed for {dataset}")
    if config.max_order != 8 or config.forgetting_factor != protocol["selected_forgetting_factor"]:
        raise ValueError(f"Expert settings disagree with the frozen protocol for {dataset}")
    end = split if development else len(values)
    return values[:end], timestamps[:end], observed[:end], protocol, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New, separate run directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development-only", action="store_true")
    mode.add_argument("--confirm-heldout", action="store_true", help="Run the three seeds together on the fixed real streams")
    args = parser.parse_args()
    torch.set_num_threads(1)
    suffix = "_development" if args.development_only else ""
    selection_path = Path("results/gates/selected_real_hyperparameters.json")
    selections = json.loads(selection_path.read_text())
    jobs = {name: prepare(name, selections[name], args.development_only) for name in REAL_DATASETS}

    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    tables = root / "results/gates"
    write_json(tables / selection_path.name, selections)
    manifest = {
        "status": "started", "development_only": args.development_only, "seeds": list(REAL_SEEDS),
        "previous_holdout_access": "A separate seed-685 evaluation was reviewed before this joint run.",
        "protocol": "Fresh models. All seeds predict before any updates. One chronological loop per dataset.",
        "warmup": 40, "K": 5, "device": "cpu", "datasets": {},
    }
    record = root / "evaluation_manifest.json"
    write_json(record, manifest)
    all_rows = []
    for name, (values, timestamps, observed, protocol, config) in jobs.items():
        start = 0 if args.development_only else protocol["split_index"]
        print(f"{name}: initializing fresh experts, RLS and gates for {REAL_SEEDS}", flush=True)
        gates = JointForecasts(values[:config.warmup_length], config, selections[name]["selected"])
        arrays, summary = run_stream(values, config, observed=observed, forecaster=gates, verify=False)
        arrays["rls_predictions_standardized"] = np.asarray(gates.rls_predictions)
        arrays["timestamps"] = timestamps[arrays["target_indices"]]
        experts = root / "outputs/experts_fpe/real" / name
        write_json(experts / "frozen_protocol.json", protocol)
        summary.update(split_index=protocol["split_index"], source_sha256=protocol["data"]["sha256"])
        write_json(experts / "summary.json", summary)
        np.savez_compressed(experts / "forecasts.npz", **arrays)
        for seed, rows, archive in gates.export(arrays, start):
            directory = root / "outputs/tuned_gates" / f"real{suffix}" / name / f"seed_{seed}"
            directory.mkdir(parents=True)
            np.savez_compressed(directory / "predictions.npz", **archive)
            all_rows.extend(dict(row, dataset=name) for row in rows)
        scored = arrays["scoring_mask"] & (arrays["target_indices"] >= start)
        manifest["datasets"][name] = {
            "rows": len(values), "channels": values.shape[1], "split": protocol["split_index"],
            "scored_targets": int(scored.sum()), "fpe_fallbacks": int(arrays["fpe_fallback"][scored].sum()),
            "source_sha256": protocol["data"]["sha256"],
        }
        write_json(record, manifest)
        print(f"{name}: {scored.sum()} targets scored for each seed", flush=True)
    write_csv(tables / f"tuned_real_results{suffix}.csv", all_rows)
    write_csv(tables / f"tuned_real_summary{suffix}.csv", summarize_real_results(all_rows))
    manifest["status"] = "completed"
    write_json(record, manifest)


if __name__ == "__main__":
    main()
