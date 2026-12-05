"""Plot the paired residual MSE comparison from the saved synthetic sweep."""
import argparse
import csv
from pathlib import Path

from experiments.evaluation.figures import LABELS, paired_figure


def plot(folder):
    with (folder / "paired_comparison.csv").open(newline="") as f:
        summary = {row["setting"]: row for row in csv.DictReader(f)}
    with (folder / "confirmation_by_seed.csv").open(newline="") as f:
        errors = {(r["setting"], int(r["seed"]), r["mode"]): float(r["mse_standardized"])
                  for r in csv.DictReader(f) if r["method"] == "residual"}
    rows = []
    for setting, label in LABELS.items():
        if setting not in summary:
            continue
        row = summary[setting]
        points = [100 * (1 - errors[setting, s, "selected"] / errors[setting, s, "fixed"])
                  for s in (688, 689, 690)]
        label += rf', $\lambda={float(row["selected_lambda"]):.3f}$'
        rows.append((label, float(row["reduction_pct"]), points))
    paired_figure([("Residual gate, synthetic seeds 688–690", rows)],
                  r"Reduction in standardized MSE relative to $\lambda=0.99$ (%)",
                  folder / "paired_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed synthetic λ experiment directory")
    plot(parser.parse_args().folder)
