"""Regression checks for the legacy and per-initialization real gate exports."""

import unittest

from experiments.evaluation.score import GATES, group_rows, index_runs, real_layout


def gate_rows(seeds):
    return [
        {"dataset": dataset, "seed": str(seed), "model": gate}
        for dataset in ("etth1", "sunspots")
        for seed in seeds
        for gate in GATES
    ]


class RealSeedTests(unittest.TestCase):
    def test_index_keeps_all_initializations_and_recognizes_legacy_holdout(self):
        legacy = index_runs(gate_rows([685]))
        self.assertEqual(real_layout(legacy, "real"), "legacy")
        runs = index_runs(gate_rows([685, 686, 687]))
        self.assertEqual(len(runs), 6)
        self.assertEqual(real_layout(runs, "real"), "seeded")
        self.assertEqual(runs["etth1", 686]["residual"]["seed"], "686")

    def test_reject_incomplete_and_duplicate_exports(self):
        rows = gate_rows([685, 686, 687])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            index_runs(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            index_runs(rows[:-1])
        with self.assertRaises(ValueError):
            real_layout(index_runs(gate_rows([685, 687])), "real")
        with self.assertRaises(ValueError):
            real_layout(index_runs(gate_rows([685])), "real_development")

    def test_sample_sd_measures_variation_across_seeds(self):
        rows = [
            dict(mode="real", setting="etth1", method="residual", seed=seed,
                 mse_standardized=mse, mse_raw=mse, final_decayed_loss=mse, regret_best_fixed=0,
                 regret_segment_oracle=0, regret_step_oracle=0)
            for seed, mse in [(685, 1), (686, 2), (687, 3)]
        ]
        summary, = group_rows(rows)
        self.assertEqual(summary["seeds"], 3)
        self.assertEqual(summary["mse_standardized_mean"], 2)
        self.assertEqual(summary["mse_standardized_sample_sd"], 1)
        self.assertEqual(group_rows(rows[:1])[0]["mse_standardized_sample_sd"], "")


class JointEvaluationTests(unittest.TestCase):
    def test_all_seeds_predict_before_first_update_and_skip_missing_target(self):
        import json
        from pathlib import Path
        from unittest.mock import patch

        import numpy as np
        from experiments.evaluation.joint_real import JointForecasts
        from experiments.experts_fpe import run_stream
        from experts.online import ExpertConfig

        settings = Path(__file__).resolve().parents[1] / "results/gates/selected_real_hyperparameters.json"
        config = ExpertConfig()
        values = np.random.default_rng(85).normal(size=(44, 1))
        observed = np.ones(values.shape, dtype=bool)
        observed[41] = False
        joint = JointForecasts(values[:40], config, json.loads(settings.read_text())["sunspots"]["selected"])
        calls = []
        original = joint.update

        def checked_update(forecasts, target, mask):
            step = len(calls) + 1
            self.assertEqual(len(joint.rls_predictions), step)
            for key in ("uniform", "hedge", "fixed_share", 685, 686, 687):
                self.assertEqual(len(joint.predictions[key]), step)
            original(forecasts, target, mask)
            calls.append(mask.all())

        with patch.object(joint, "update", side_effect=checked_update):
            arrays, _ = run_stream(values, config, observed=observed, forecaster=joint, verify=False)
        self.assertEqual(calls, [True, False, True, True])
        for seed, rows, archive in joint.export(arrays, start=41):
            np.testing.assert_array_equal(archive["scoring_mask"], [False, False, True, True])
            self.assertTrue(all(row["scored_steps"] == 2 for row in rows))
            self.assertEqual(joint.gates[seed].steps, 3)
            np.testing.assert_allclose(archive["residual_weights"][0], np.full(8, 1 / 8))
