"""Unit tests for gate ablations."""

import unittest

import numpy as np
import torch

from gates.ablation_features import AblationFeatures
from gates.ablation_gate import OnlineAblationGate
from gates.backbone import FixedShareBackbone
from gates.learnable_backbone import LearnableBackbone
from gates.online_gate import OnlineResidualGate
from gates.plain_mlp import PlainMLP
from gates.residual_mlp import ResidualMLP
from gates.sparse_gate import SparseResidualMLP


class TestAblationFeatures(unittest.TestCase):

    def test_feature_dimensions(self):

        expected = {
            "last_error": 16,
            "window": 48,
            "window_ewma": 64,
            "recent_x": 67,
            "logdet_sigma": 72,
        }

        for mode, dimension in expected.items():

            with self.subTest(mode=mode):

                features = AblationFeatures(
                    L=8, K=5, n=3, mode=mode
                )

                features.update(
                    np.arange(1, 9, dtype=float)
                )

                u = features.build(
                    backbone_logits=np.zeros(8),
                    recent_x=np.ones(3),
                    covariances=np.repeat(
                        np.eye(3)[None], 8, axis=0
                    ),
                )

                self.assertEqual(
                    u.shape, (dimension,)
                )

                self.assertTrue(
                    np.isfinite(u).all()
                )

    def test_plain_features_exclude_backbone(self):

        features = AblationFeatures(
            L=8,
            K=5,
            mode="window_ewma",
            include_backbone=False,
        )

        u1 = features.build(np.zeros(8))
        u2 = features.build(np.arange(8))

        np.testing.assert_array_equal(u1, u2)

        self.assertEqual(features.input_dim, 56)


class TestGateArchitectures(unittest.TestCase):

    def test_plain_uniform_initialization(self):

        model = PlainMLP(
            L=8, input_dim=56
        )

        weights = model(
            torch.zeros(56)
        )

        torch.testing.assert_close(
            weights,
            torch.ones(8) / 8,
        )

    def test_sparse_top_k(self):

        model = SparseResidualMLP(
            L=8,
            input_dim=64,
            top_k=3,
        )

        weights = model(
            torch.zeros(64),
            torch.zeros(8),
        )

        self.assertEqual(
            torch.count_nonzero(weights).item(),
            3,
        )

        self.assertAlmostEqual(
            weights.sum().item(), 1.0, places=6
        )

    def test_sparse_full_equivalence(self):

        dense = ResidualMLP(
            L=8, input_dim=64
        )

        sparse = SparseResidualMLP(
            L=8,
            input_dim=64,
            top_k=8,
        )

        sparse.load_state_dict(
            dense.state_dict()
        )

        u = torch.randn(64)
        logits = torch.randn(8)

        torch.testing.assert_close(
            dense(u, logits),
            sparse(u, logits),
        )


class TestLearnableBackbone(unittest.TestCase):

    def test_uniform_initialization(self):

        gate = LearnableBackbone(L=8)

        np.testing.assert_allclose(
            gate.get_weights(),
            np.ones(8) / 8,
        )

    def test_fixed_parameter_equivalence(self):

        learned = LearnableBackbone(
            L=8, lr=0.0
        )

        fixed = FixedShareBackbone(
            L=8, eta=0.1, alpha=0.01
        )

        rng = np.random.default_rng(685)

        for _ in range(100):

            forecasts = rng.normal(size=(8, 3))
            target = rng.normal(size=3)

            np.testing.assert_allclose(
                learned.predict(forecasts),
                fixed.predict(forecasts),
                atol=1e-8,
            )

            learned.update(target, forecasts)
            fixed.update(target, forecasts)

            np.testing.assert_allclose(
                learned.get_weights(),
                fixed.get_weights(),
                atol=1e-8,
            )

    def test_parameters_learn(self):

        gate = LearnableBackbone(L=8)

        initial = gate.get_hyperparameters()

        rng = np.random.default_rng(685)

        for _ in range(200):

            forecasts = rng.normal(size=(8, 3))

            target = forecasts[2] + rng.normal(
                scale=0.1, size=3
            )

            gate.predict(forecasts)
            gate.update(target, forecasts)

        final = gate.get_hyperparameters()

        self.assertGreater(final["eta"], 0)
        self.assertGreater(final["alpha"], 0)
        self.assertLess(final["alpha"], 1)

        self.assertNotAlmostEqual(
            initial["eta"], final["eta"]
        )

        self.assertNotAlmostEqual(
            initial["alpha"], final["alpha"]
        )

    def test_missing_target_does_not_learn(self):

        gate = LearnableBackbone(L=8)

        forecasts = np.arange(
            8, dtype=float
        ).reshape(8, 1)

        gate.predict(forecasts)
        gate.update(np.array([2.0]), forecasts)

        initial = gate.get_hyperparameters()
        steps = gate.steps

        p1 = gate.predict(forecasts)
        gate.discard_pending()

        p2 = gate.predict(forecasts)

        np.testing.assert_allclose(p1, p2)

        self.assertEqual(
            initial,
            gate.get_hyperparameters(),
        )

        self.assertEqual(steps, gate.steps)

        gate.discard_pending()


class TestOnlineAblationGate(unittest.TestCase):

    def test_all_variants(self):

        rng = np.random.default_rng(685)

        covariances = np.repeat(
            np.eye(3)[None], 8, axis=0
        )

        for architecture in (
            "residual", "plain", "sparse"
        ):

            for mode in AblationFeatures.MODES:

                with self.subTest(
                    architecture=architecture,
                    mode=mode,
                ):

                    gate = OnlineAblationGate(
                        n=3,
                        architecture=architecture,
                        feature_mode=mode,
                        top_k=3,
                    )

                    for _ in range(20):

                        forecasts = rng.normal(
                            size=(8, 3)
                        )

                        target = rng.normal(size=3)

                        prediction = gate.predict(
                            forecasts,
                            recent_x=rng.normal(size=3),
                            covariances=covariances,
                        )

                        weights = gate.get_weights()

                        self.assertEqual(
                            prediction.shape, (3,)
                        )

                        self.assertTrue(
                            np.isfinite(prediction).all()
                        )

                        self.assertTrue(
                            np.all(weights >= 0)
                        )

                        self.assertAlmostEqual(
                            weights.sum(),
                            1.0,
                            places=6,
                        )

                        if architecture == "sparse":

                            self.assertEqual(
                                np.count_nonzero(weights),
                                3,
                            )

                        gate.update(
                            target,
                            forecasts,
                            mixture=prediction,
                        )

                    self.assertEqual(gate.steps, 20)

    def test_original_residual_equivalence(self):

        original = OnlineResidualGate(seed=685)

        ablation = OnlineAblationGate(
            n=3,
            seed=685,
            architecture="residual",
            feature_mode="window_ewma",
        )

        rng = np.random.default_rng(685)

        for _ in range(100):

            forecasts = rng.normal(size=(8, 3))
            target = rng.normal(size=3)

            p1 = original.predict(forecasts)
            p2 = ablation.predict(forecasts)

            np.testing.assert_allclose(
                p1, p2,
                atol=1e-6,
                rtol=1e-6,
            )

            original.update(target, forecasts)
            ablation.update(target, forecasts)


if __name__ == "__main__":

    unittest.main()