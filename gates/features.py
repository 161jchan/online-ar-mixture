
"""Causal feature preparation for the residual MLP gate."""

from collections import deque
import numpy as np


class GateFeatures:

    def __init__(self, L=8, K=5,
                 betas=(0.90, 0.99), eps=1e-8):

        self.L = L
        self.K = K
        self.betas = betas
        self.eps = eps

        self.input_dim = (K + len(betas) + 1) * L

        self.reset()

    def reset(self):
        """Reset all historical information."""

        self.history = deque(
            [np.zeros(self.L) for _ in range(self.K)],
            maxlen=self.K
        )

        self.ewma = np.zeros(
            (len(self.betas), self.L)
        )

    def _transform_errors(self, errors):
        """Log-transform and center expert errors."""

        log_errors = np.log(errors + self.eps)

        return log_errors - log_errors.mean()

    def update(self, errors):
        """Store errors only after observing the target."""

        errors = np.asarray(
            errors, dtype=np.float64
        )

        if errors.shape != (self.L,):
            raise ValueError(
                "Expected one error per expert."
            )

        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite errors.")

        if np.any(errors < 0):
            raise ValueError("Negative squared errors.")

        # Save historical errors
        transformed = self._transform_errors(errors)

        self.history.append(transformed)

        # Update short-term and long-term EWMA
        for i, beta in enumerate(self.betas):

            self.ewma[i] = (
                beta * self.ewma[i]
                + (1.0 - beta) * errors
            )

    def build(self, backbone_logits):
        """Construct features using only past information."""

        backbone_logits = np.asarray(
            backbone_logits, dtype=np.float64
        )

        if backbone_logits.shape != (self.L,):
            raise ValueError(
                "Incorrect backbone log-weight shape."
            )

        # 1. Historical errors
        history_features = np.concatenate(
            list(self.history)
        )

        # 2. EWMA features
        ewma_features = np.concatenate([
            self._transform_errors(row)
            for row in self.ewma
        ])

        # 3. Centered backbone log-weights
        weight_features = (
            backbone_logits - backbone_logits.mean()
        )

        # Combine all features
        features = np.concatenate([
            history_features,
            ewma_features,
            weight_features
        ])

        if not np.isfinite(features).all():
            raise ValueError("Nonfinite gate features.")

        return features.astype(np.float32)
