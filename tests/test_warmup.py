
"""Unit tests for causal warm-up initialization."""

import unittest
import numpy as np

from experts.online import ExpertConfig, OnlineARExperts
from gates.warmup import prefix_forecast, build_warmup_errors
from gates.online_gate import OnlineResidualGate


class TestWarmup(unittest.TestCase):

    def setUp(self):

        self.config = ExpertConfig(max_order=8)
        self.rng = np.random.default_rng(685)

        self.scalar = self.rng.normal(size=40)
        self.vector = self.rng.normal(size=(40, 3))

    def test_scalar_error_shape(self):

        errors = build_warmup_errors(
            self.scalar, self.config, K=5
        )

        self.assertEqual(errors.shape, (5, 8))

    def test_multichannel_error_shape(self):

        errors = build_warmup_errors(
            self.vector, self.config, K=5
        )

        self.assertEqual(errors.shape, (5, 8))

    def test_finite_nonnegative_errors(self):

        for values in (self.scalar, self.vector):

            errors = build_warmup_errors(
                values, self.config, K=5
            )

            self.assertTrue(np.isfinite(errors).all())
            self.assertTrue(np.all(errors >= 0))

    def test_scalar_expert_consistency(self):

        bank = OnlineARExperts(
            self.config
        ).initialize(self.scalar)

        expected = bank.inverse_transform(
            bank.predict()
        )

        actual = prefix_forecast(
            self.scalar, self.config
        )

        np.testing.assert_allclose(
            actual, expected,
            atol=1e-8, rtol=1e-8
        )

    def test_multichannel_expert_consistency(self):

        bank = OnlineARExperts(
            self.config
        ).initialize(self.vector)

        expected = bank.inverse_transform(
            bank.predict()
        )

        actual = prefix_forecast(
            self.vector, self.config
        )

        np.testing.assert_allclose(
            actual, expected,
            atol=1e-8, rtol=1e-8
        )

    def test_configurable_orders(self):

        for L in (4, 8, 12):

            config = ExpertConfig(max_order=L)

            values = self.rng.normal(
                size=(5 * L, 3)
            )

            for K in (1, 5, 10):

                errors = build_warmup_errors(
                    values, config, K=K
                )

                self.assertEqual(
                    errors.shape, (K, L)
                )

    def test_constant_series(self):

        values = np.ones(40)

        errors = build_warmup_errors(
            values, self.config, K=5
        )

        self.assertTrue(np.isfinite(errors).all())

        np.testing.assert_allclose(
            errors, 0.0, atol=1e-10
        )

    def test_invalid_warmup_length(self):

        with self.assertRaises(ValueError):

            build_warmup_errors(
                self.scalar[:39],
                self.config,
                K=5
            )

    def test_invalid_history_length(self):

        for K in (0, 33):

            with self.assertRaises(ValueError):

                build_warmup_errors(
                    self.scalar,
                    self.config,
                    K=K
                )

    def test_nonfinite_input(self):

        values = self.scalar.copy()
        values[10] = np.nan

        with self.assertRaises(ValueError):

            build_warmup_errors(
                values, self.config, K=5
            )

    def test_causal_error_calculation(self):

        errors = build_warmup_errors(
            self.vector, self.config, K=5
        )

        scale = self.vector.std(axis=0)
        scale = np.where(
            scale <= self.config.normalization_floor,
            1.0, scale
        )

        for i, t in enumerate(range(35, 40)):

            prediction = prefix_forecast(
                self.vector[:t], self.config
            )

            expected = np.sum(
                ((prediction - self.vector[t])
                 / scale) ** 2,
                axis=1
            )

            np.testing.assert_allclose(
                errors[i], expected
            )

    def test_gate_initialization(self):

        gate = OnlineResidualGate(L=8, K=5)

        before = [
            p.detach().clone()
            for p in gate.model.parameters()
        ]

        errors = build_warmup_errors(
            self.scalar, self.config, K=5
        )

        gate.initialize_history(errors)

        features = gate.features.build(
            gate.backbone.get_log_weights()
        )

        self.assertEqual(features.shape, (64,))
        self.assertTrue(np.any(features != 0))
        self.assertEqual(gate.steps, 0)

        np.testing.assert_allclose(
            gate.backbone.get_weights(),
            np.ones(8) / 8
        )

        for old, new in zip(
            before, gate.model.parameters()
        ):

            np.testing.assert_array_equal(
                old.numpy(),
                new.detach().numpy()
            )


if __name__ == "__main__":
    unittest.main()
