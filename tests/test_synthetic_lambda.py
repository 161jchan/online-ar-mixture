"""Protect selection from seed overlap and verify the paired comparison's sign."""

import unittest

from experiments.evaluation.tune_synthetic_lambda import (
    CONFIRMATION, DEFAULT, DEVELOPMENT, LAMBDAS, choose, paired_summary,
)


class SyntheticLambdaTests(unittest.TestCase):
    def test_selection_uses_mean_loss_and_breaks_ties_at_reference(self):
        self.assertFalse(set(CONFIRMATION) & set(DEVELOPMENT))
        rows = [dict(seed=seed, forgetting_factor=factor, residual_mse_standardized=1.0)
                for factor in LAMBDAS for seed in DEVELOPMENT]
        self.assertEqual(choose(rows)[0], DEFAULT)
        rows[0]["residual_mse_standardized"] = 0.5
        self.assertEqual(choose(rows)[0], rows[0]["forgetting_factor"])
        rows[0]["seed"] = CONFIRMATION[0]
        with self.assertRaises(ValueError):
            choose(rows)

    def test_paired_reduction_uses_the_same_seeds_in_both_arms(self):
        rows = [dict(setting="example", method="residual", seed=seed, mode=arm, mse_standardized=loss)
                for arm, losses in (("fixed", (2., 3., 4.)), ("selected", (1., 3., 5.)))
                for seed, loss in zip(CONFIRMATION, losses)]
        summary, = paired_summary(rows[::-1], {"example": {"forgetting_factor": 0.98}})
        self.assertEqual(summary["reduction_pct"], 0.)
        self.assertEqual(summary["mse_reduction_sample_sd"], 1.)
        self.assertEqual((summary["wins"], summary["ties"]), (1, 1))
        with self.assertRaises(ValueError):
            paired_summary(rows[:-1], {"example": {"forgetting_factor": 0.98}})
