
"""Fixed-share backbone for online mixture of AR experts.

Based on Algorithm 1 of Ding, Zhou and Tarokh (2019),
Asymptotically Optimal Prediction for Time-Varying
Data Generating Processes.
"""

import numpy as np


class FixedShareBackbone:

    def __init__(self, L=8, eta=0.1, alpha=0.01):

        if L < 1:
            raise ValueError("L must be positive.")

        if not np.isfinite(eta) or eta <= 0:
            raise ValueError("eta must be finite and positive.")

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1].")

        self.L = L
        self.eta = eta
        self.alpha = alpha

        self.reset()

    def reset(self):
        """Initialize all experts with equal weights."""

        self.log_w = np.full(self.L, -np.log(self.L))

    def get_weights(self):
        """Return current expert weights."""

        return np.exp(self.log_w)

    def get_log_weights(self):
        """Return centered log-weights for the MLP."""

        return self.log_w - self.log_w.mean()

    def predict(self, forecasts, snapshot=None):
        """Combine expert forecasts using current weights.

        forecasts: (L, n)
        output: (n,)
        """

        forecasts = np.asarray(forecasts, dtype=float)

        if forecasts.ndim != 2 or forecasts.shape[0] != self.L:
            raise ValueError("Expected forecasts of shape (L, n).")

        if not np.isfinite(forecasts).all():
            raise ValueError("Nonfinite expert forecasts.")

        return self.get_weights() @ forecasts

    def update(self, target, forecasts, snapshot=None,
               mixture=None):
        """Update weights after observing the actual target.

        Compatible with Jenny's gate_update callback.
        """

        target = np.asarray(target, dtype=float).reshape(-1)
        forecasts = np.asarray(forecasts, dtype=float)

        if forecasts.shape != (self.L, target.size):
            raise ValueError("Forecast and target shapes mismatch.")

        # Step 1: Calculate squared expert errors
        errors = np.sum(
            (forecasts - target[None, :]) ** 2,
            axis=1
        )

        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite expert errors.")

        # Step 2: Exponential weighting in log space
        # Subtracting the minimum error improves stability.
        log_v = self.log_w - self.eta * (
            errors - errors.min()
        )

        # Step 3: Normalize in log space
        log_v -= np.logaddexp.reduce(log_v)

        # Step 4: Fixed-share mixing
        if self.alpha == 0:
            self.log_w = log_v

        elif self.alpha == 1:
            self.reset()

        else:
            self.log_w = np.logaddexp(
                np.log1p(-self.alpha) + log_v,
                np.log(self.alpha / self.L)
            )

        return errors
