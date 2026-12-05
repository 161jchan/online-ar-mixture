"""Summarize paired gate performance across settings from score.py's output."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.evaluation.figures import LABELS, paired_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing run_metrics.csv")
    folder = parser.parse_args().folder
    errors = defaultdict(lambda: defaultdict(dict))
    modes = {}
    with (folder / "run_metrics.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            setting, seed, method = row["setting"], int(row["seed"]), row["method"]
            if setting not in LABELS or modes.setdefault(setting, row["mode"]) != row["mode"]:
                raise ValueError(f"Unknown setting or mixed evaluation modes for {setting}")
            if method in errors[setting][seed]:
                raise ValueError(f"Duplicate score for {setting}, seed {seed}, {method}")
            errors[setting][seed][method] = float(row["mse_standardized"])
    if not errors:
        raise ValueError("No scores in run_metrics.csv")
    development = "real_development" in modes.values()
    if development and len(set(modes.values())) != 1:
        raise ValueError("Plot development scores separately from final evaluations")

    settings = [setting for setting in LABELS if setting in errors]
    synthetic, real = [], []
    summary = []
    for setting in settings:
        runs = [errors[setting][seed] for seed in sorted(errors[setting])]
        fixed = np.array([r["fixed_share"] for r in runs])
        residual = np.array([r["residual"] for r in runs])
        gain = 100 * (1 - residual.mean() / fixed.mean())
        paired = 100 * (1 - residual / fixed)
        panel = synthetic if modes[setting] == "synthetic" else real
        panel.append((LABELS[setting], gain, paired))
        online = {m: np.mean([r[m] for r in runs]) for m in ("uniform","hedge","fixed_share","residual","rls","fpe")}
        summary.append(dict(setting=setting, seeds=len(runs), fixed_share_mse=fixed.mean(), residual_mse=residual.mean(),
                            relative_mse_reduction_pct=gain, residual_wins_vs_fixed=int((paired>0).sum()),
                            lowest_mean_mse_online_method=min(online, key=online.get)))
        if development:
            summary[-1]["mode"] = "real_development"
    panels = []
    if synthetic:
        panels.append(("(a) Synthetic development streams" if real else "Synthetic development streams", synthetic))
    if real:
        title = "Real series, development prefix" if development else "Real series, holdout"
        panels.append((("(b) " if synthetic else "") + title, real))
    paired_figure(panels, "Standardized MSE reduction of residual gate vs. fixed-share (%)", folder / "gate-comparison.png")
    with (folder / "gate-comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
