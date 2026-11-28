"""Check shared-channel RLS and hindsight metrics against hand calculations."""

import unittest

import numpy as np

from experiments.evaluate import RLSStacker, compare


class EvaluationTests(unittest.TestCase):
    def test_rls_shares_pre_target_weights_and_skips_missing_channels(self):
        forecasts = np.eye(2)
        stacker = RLSStacker(2)
        np.testing.assert_allclose(stacker.predict(forecasts), [0.5, 0.5])
        stacker.update(forecasts, np.array([2.0, 4.0]), np.array([True, True]))
        np.testing.assert_allclose(stacker.predict(forecasts), [1.25, 2.25])
        stacker.update(forecasts, np.array([2.0, 1000.0]), np.array([True, False]))
        np.testing.assert_allclose(stacker.predict(forecasts), [1.5, 2.25])

    def test_hindsight_metrics_use_the_scored_window_and_true_segments(self):
        forecasts = np.array([[1., 3.], [0., 2.], [0., 2.], [2., 0.], [2., 0.]])
        observed = np.array([True, True, False, True, True])
        archive = {
            "forecasts_standardized": forecasts[:, :, None],
            "fpe_forecasts_standardized": forecasts[:, :1],
            "targets_standardized": np.array([[0.], [0.], [99.], [0.], [0.]]),
            "target_indices": np.arange(40, 45),
            "scoring_mask": observed,
            "observed_mask": observed[:, None],
        }
        indices, losses, decayed, summary = compare(
            archive, np.array([0, 0, 0, 1, 1]), score_start=41,
        )
        np.testing.assert_array_equal(indices, [41, 43, 44])
        np.testing.assert_array_equal(losses["best_fixed"], [4., 0., 0.])
        np.testing.assert_array_equal(losses["segment_oracle"], [0., 0., 0.])
        np.testing.assert_allclose(decayed[:, list(losses).index("uniform")],
                                   [0.01, 0.0199, 0.029701])
        uniform = next(row for row in summary if row["method"] == "uniform")
        self.assertEqual(uniform["best_fixed_ar_order"], 2)
        self.assertEqual(uniform["cumulative_mse"], 1.0)
        self.assertEqual(uniform["regret_best_fixed"], -1.0)
        self.assertEqual(uniform["regret_segment_oracle"], 3.0)
        self.assertEqual(uniform["regret_step_oracle"], 3.0)
