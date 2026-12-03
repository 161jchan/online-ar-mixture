
"""Unit tests for the residual MLP and online gate."""

import unittest
import numpy as np
import torch

from gates.backbone import FixedShareBackbone
from gates.features import GateFeatures
from gates.residual_mlp import ResidualMLP
from gates.online_gate import OnlineResidualGate


class TestGate(unittest.TestCase):

    def setUp(self):

        self.forecasts = np.array([
            [7.0], [8.0], [9.0], [10.0],
            [11.0], [12.0], [13.0], [14.0]
        ])

        self.target = np.array([10.0])

    def test_feature_dimension(self):

        features = GateFeatures(L=8, K=5)

        u = features.build(np.zeros(8))

        self.assertEqual(u.shape, (64,))

    def test_initial_features(self):

        features = GateFeatures(L=8, K=5)

        u = features.build(np.zeros(8))

        np.testing.assert_allclose(u, 0.0)

    def test_feature_update(self):

        features = GateFeatures(L=8, K=5)

        before = features.build(np.zeros(8))

        features.update(np.arange(1, 9))

        after = features.build(np.zeros(8))

        self.assertFalse(
            np.array_equal(before, after)
        )

        self.assertTrue(np.isfinite(after).all())

    def test_configurable_dimensions(self):

        for L in [4, 8, 12]:

            for K in [1, 5, 10]:

                features = GateFeatures(L=L, K=K)

                u = features.build(np.zeros(L))

                self.assertEqual(
                    u.shape, ((K + 3) * L,)
                )

    def test_zero_initialization(self):

        model = ResidualMLP()

        self.assertEqual(
            torch.count_nonzero(
                model.network[-1].weight
            ).item(),
            0
        )

        self.assertEqual(
            torch.count_nonzero(
                model.network[-1].bias
            ).item(),
            0
        )

    def test_initial_backbone_equivalence(self):

        gate = OnlineResidualGate()

        prediction = gate.predict(self.forecasts)

        expected = gate.backbone.predict(
            self.forecasts
        )

        np.testing.assert_allclose(
            prediction, expected, atol=1e-6
        )

    def test_frozen_residual_equivalence(self):

        gate = OnlineResidualGate(
            train_residual=False
        )

        backbone = FixedShareBackbone()

        rng = np.random.default_rng(685)

        for _ in range(100):

            forecasts = rng.normal(size=(8, 3))
            target = rng.normal(size=3)

            prediction = gate.predict(forecasts)

            expected = backbone.predict(forecasts)

            np.testing.assert_allclose(
                prediction,
                expected,
                atol=1e-6
            )

            np.testing.assert_allclose(
                gate.get_weights(),
                backbone.get_weights(),
                atol=1e-7
            )

            gate.update(target, forecasts)

            backbone.update(target, forecasts)

            np.testing.assert_allclose(
                gate.backbone.get_weights(),
                backbone.get_weights()
            )

    def test_weights_valid(self):

        gate = OnlineResidualGate()

        gate.predict(self.forecasts)

        weights = gate.get_weights()

        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights >= 0))

        np.testing.assert_allclose(
            weights.sum(), 1.0, atol=1e-6
        )

    def test_predict_does_not_train(self):

        gate = OnlineResidualGate()

        before = [
            p.detach().clone()
            for p in gate.model.parameters()
        ]

        backbone_before = (
            gate.backbone.get_weights()
        )

        features_before = gate.features.build(
            gate.backbone.get_log_weights()
        )

        gate.predict(self.forecasts)

        for old, new in zip(
            before, gate.model.parameters()
        ):
            self.assertTrue(
                torch.equal(old, new.detach())
            )

        np.testing.assert_array_equal(
            backbone_before,
            gate.backbone.get_weights()
        )

        np.testing.assert_array_equal(
            features_before,
            gate.features.build(
                gate.backbone.get_log_weights()
            )
        )

        self.assertEqual(gate.steps, 0)

    def test_online_training(self):

        gate = OnlineResidualGate()

        before = (
            gate.model.network[-1]
            .weight.detach().clone()
        )

        gate.predict(self.forecasts)

        gate.update(
            self.target, self.forecasts
        )

        after = (
            gate.model.network[-1]
            .weight.detach()
        )

        self.assertFalse(
            torch.equal(before, after)
        )

        self.assertEqual(gate.steps, 1)

    def test_gradient_detachment(self):

        model = ResidualMLP()

        u = torch.randn(64)

        logits = torch.randn(
            8, requires_grad=True
        )

        forecasts = torch.randn(
            8, 3, requires_grad=True
        )

        target = torch.randn(3)

        prediction, weights = model.predict(
            u, logits, forecasts
        )

        loss = torch.sum(
            (prediction - target) ** 2
        )

        loss.backward()

        self.assertIsNone(logits.grad)
        self.assertIsNone(forecasts.grad)

        self.assertIsNotNone(
            model.network[-1].weight.grad
        )

        self.assertTrue(
            torch.isfinite(
                model.network[-1].weight.grad
            ).all()
        )

    def test_multichannel_prediction(self):

        gate = OnlineResidualGate()

        rng = np.random.default_rng(685)

        forecasts = rng.normal(size=(8, 3))
        target = rng.normal(size=3)

        prediction = gate.predict(forecasts)

        self.assertEqual(
            prediction.shape, (3,)
        )

        errors = gate.update(target, forecasts)

        self.assertEqual(errors.shape, (8,))

        np.testing.assert_allclose(
            errors,
            np.sum(
                (forecasts - target) ** 2,
                axis=1
            )
        )

    def test_update_before_predict(self):

        gate = OnlineResidualGate()

        with self.assertRaises(RuntimeError):

            gate.update(
                self.target, self.forecasts
            )

    def test_duplicate_prediction(self):

        gate = OnlineResidualGate()

        gate.predict(self.forecasts)

        with self.assertRaises(RuntimeError):

            gate.predict(self.forecasts)

    def test_mismatched_forecasts(self):

        gate = OnlineResidualGate()

        gate.predict(self.forecasts)

        with self.assertRaises(ValueError):

            gate.update(
                self.target,
                self.forecasts + 1
            )

    def test_warmup_history(self):

        gate = OnlineResidualGate()

        history = [
            np.arange(1, 9, dtype=float) + i
            for i in range(5)
        ]

        gate.initialize_history(history)

        u = gate.features.build(
            gate.backbone.get_log_weights()
        )

        self.assertTrue(np.any(u != 0))

        np.testing.assert_allclose(
            gate.backbone.get_weights(),
            np.ones(8) / 8
        )

        self.assertEqual(gate.steps, 0)

        self.assertEqual(
            torch.count_nonzero(
                gate.model.network[-1].weight
            ).item(),
            0
        )

    def test_cached_prediction_time_logits(self):

        gate = OnlineResidualGate()

        gate.predict(self.forecasts)

        cached_logits = (
            gate._pending["logits"].clone()
        )

        expected = torch.tensor(
            gate.backbone.get_log_weights(),
            dtype=torch.float32
        )

        torch.testing.assert_close(
            cached_logits, expected
        )

        gate.update(
            self.target, self.forecasts
        )

        updated_logits = torch.tensor(
            gate.backbone.get_log_weights(),
            dtype=torch.float32
        )

        self.assertFalse(
            torch.equal(
                cached_logits, updated_logits
            )
        )


if __name__ == "__main__":
    unittest.main()
