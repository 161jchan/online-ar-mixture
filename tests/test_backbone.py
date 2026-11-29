
import unittest
import numpy as np

from gates.backbone import FixedShareBackbone


class TestBackbone(unittest.TestCase):

    def test_initial_weights(self):
        model = FixedShareBackbone(L=8)
        np.testing.assert_allclose(
            model.get_weights(), np.ones(8) / 8
        )

    def test_weighted_prediction(self):
        model = FixedShareBackbone(L=3)
        prediction = model.predict([[7.0], [10.0], [15.0]])
        np.testing.assert_allclose(prediction, [32.0 / 3])

    def test_fixed_share_formula(self):
        model = FixedShareBackbone(L=3, eta=0.5, alpha=0.1)

        errors = np.array([1.0, 0.0, 4.0])
        v = np.exp(-0.5 * errors) / 3
        expected = 0.9 * v / v.sum() + 0.1 / 3

        model.update([2.0], [[1.0], [2.0], [4.0]])

        np.testing.assert_allclose(
            model.get_weights(), expected
        )

    def test_weights_sum_to_one(self):
        model = FixedShareBackbone(L=3)
        model.update([10.0], [[7.0], [10.0], [15.0]])
        self.assertAlmostEqual(model.get_weights().sum(), 1.0)

    def test_best_expert(self):
        model = FixedShareBackbone(L=3, eta=0.5)
        model.update([10.0], [[7.0], [10.0], [15.0]])
        self.assertEqual(np.argmax(model.get_weights()), 1)

    def test_minimum_weight(self):
        model = FixedShareBackbone(L=3, eta=1.0, alpha=0.1)
        model.update([0.0], [[0.0], [100.0], [200.0]])

        self.assertTrue(
            np.all(model.get_weights() >= 0.1 / 3 - 1e-12)
        )

    def test_multichannel(self):
        model = FixedShareBackbone(L=3)

        forecasts = np.array([
            [1.0, 2.0, 3.0],
            [2.0, 3.0, 4.0],
            [3.0, 4.0, 5.0]
        ])

        self.assertEqual(model.predict(forecasts).shape, (3,))

        errors = model.update([2.0, 3.0, 4.0], forecasts)
        np.testing.assert_allclose(errors, [3.0, 0.0, 3.0])

    def test_large_errors(self):
        model = FixedShareBackbone(L=3)
        model.update([0.0], [[1000.0], [2000.0], [3000.0]])

        self.assertTrue(np.isfinite(model.get_weights()).all())
        self.assertAlmostEqual(model.get_weights().sum(), 1.0)

    def test_hedge(self):
        model = FixedShareBackbone(L=3, eta=0.5, alpha=0.0)

        expected = np.exp(-0.5 * np.array([1.0, 0.0, 4.0]))
        expected /= expected.sum()

        model.update([2.0], [[1.0], [2.0], [4.0]])
        np.testing.assert_allclose(model.get_weights(), expected)

    def test_predict_does_not_update(self):
        model = FixedShareBackbone(L=3)
        before = model.get_weights()

        model.predict([[1.0], [2.0], [3.0]])

        np.testing.assert_array_equal(before, model.get_weights())

    def test_centered_log_weights(self):
        model = FixedShareBackbone(L=3)
        model.update([2.0], [[1.0], [2.0], [4.0]])

        self.assertAlmostEqual(model.get_log_weights().mean(), 0.0)

    def test_reset(self):
        model = FixedShareBackbone(L=3)
        model.update([2.0], [[1.0], [2.0], [4.0]])
        model.reset()

        np.testing.assert_allclose(
            model.get_weights(), np.ones(3) / 3
        )


if __name__ == "__main__":
    unittest.main()
