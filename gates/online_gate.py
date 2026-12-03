
"""Online residual gate with fixed-share backbone."""

import numpy as np
import torch

from gates.backbone import FixedShareBackbone
from gates.features import GateFeatures
from gates.residual_mlp import ResidualMLP


class OnlineResidualGate:

    def __init__(
        self,
        L=8,
        K=5,
        eta=0.1,
        alpha=0.01,
        hidden_dim=64,
        lr=1e-3,
        weight_decay=0.1,
        seed=685,
        train_residual=True
    ):

        self.L = L
        self.K = K
        self.train_residual = train_residual

        torch.manual_seed(seed)

        # Algorithm 1 backbone
        self.backbone = FixedShareBackbone(
            L=L,
            eta=eta,
            alpha=alpha
        )

        # Historical feature preparation
        self.features = GateFeatures(
            L=L,
            K=K
        )

        # Residual MLP
        self.model = ResidualMLP(
            L=L,
            input_dim=self.features.input_dim,
            hidden_dim=hidden_dim
        )

        # Online optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # Store prediction-time information
        self._pending = None
        self.last_weights = np.ones(L) / L

        self.steps = 0
        self.last_loss = None

    def get_weights(self):
        """Return weights used for the latest prediction."""

        return self.last_weights.copy()

    def predict(self, forecasts, snapshot=None):
        """Predict before observing the current target."""

        if self._pending is not None:
            raise RuntimeError(
                "Previous prediction has not been updated."
            )

        forecasts = np.asarray(
            forecasts, dtype=np.float64
        )

        if forecasts.ndim != 2:
            raise ValueError("Expected forecasts of shape (L, n).")

        if forecasts.shape[0] != self.L:
            raise ValueError("Incorrect number of experts.")

        if not np.isfinite(forecasts).all():
            raise ValueError("Nonfinite forecasts.")

        # Get PRE-OBSERVATION backbone log-weights
        backbone_logits = self.backbone.get_log_weights()

        # Build features using only historical information
        u = self.features.build(backbone_logits)

        # Convert to detached tensors
        u_tensor = torch.tensor(
            u, dtype=torch.float32
        )

        logits_tensor = torch.tensor(
            backbone_logits, dtype=torch.float32
        ).detach()

        forecast_tensor = torch.tensor(
            forecasts, dtype=torch.float32
        ).detach()

        # Predict without updating any parameters
        with torch.no_grad():

            prediction, weights = self.model.predict(
                u_tensor,
                logits_tensor,
                forecast_tensor
            )

        self.last_weights = weights.numpy().copy()

        # Cache information available at prediction time
        self._pending = {
            "features": u_tensor,
            "logits": logits_tensor,
            "forecasts": forecast_tensor,
            "forecasts_np": forecasts.copy(),
            "prediction": prediction.numpy().copy()
        }

        return prediction.numpy().copy()

    def update(
        self,
        target,
        forecasts,
        snapshot=None,
        mixture=None
    ):
        """Update only after observing the target."""

        if self._pending is None:
            raise RuntimeError(
                "Call predict before update."
            )

        target = np.asarray(
            target, dtype=np.float64
        ).reshape(-1)

        forecasts = np.asarray(
            forecasts, dtype=np.float64
        )

        cached = self._pending

        if forecasts.shape != (self.L, target.size):
            raise ValueError("Target and forecast shapes mismatch.")

        if not np.isfinite(target).all():
            raise ValueError("Nonfinite target.")

        if not np.array_equal(
            forecasts, cached["forecasts_np"]
        ):
            raise ValueError(
                "Update forecasts differ from prediction forecasts."
            )

        if mixture is not None:
            np.testing.assert_allclose(
                mixture,
                cached["prediction"],
                atol=1e-6
            )

        # Update Algorithm 1 using observed expert errors
        errors = self.backbone.update(
            target,
            forecasts,
            snapshot,
            mixture
        )

        # Actual prediction error
        self.last_loss = float(
            np.sum(
                (target - cached["prediction"]) ** 2
            )
        )

        # Train residual MLP
        if self.train_residual:

            target_tensor = torch.tensor(
                target, dtype=torch.float32
            )

            self.optimizer.zero_grad(set_to_none=True)

            # Reconstruct the PRE-OBSERVATION prediction
            prediction, weights = self.model.predict(
                cached["features"],
                cached["logits"],
                cached["forecasts"]
            )

            # Squared error summed across channels
            loss = torch.sum(
                (prediction - target_tensor) ** 2
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss.")

            loss.backward()

            self.optimizer.step()

        # Store current errors for FUTURE predictions
        self.features.update(errors)

        self.steps += 1

        # Clear cached prediction
        self._pending = None

        return errors

    def initialize_history(self, error_history):
        """Populate features using causal warm-up errors.

        Does not train the MLP or update backbone weights.
        """

        if self.steps != 0 or self._pending is not None:
            raise RuntimeError(
                "Initialize history before online prediction."
            )

        self.features.reset()

        for errors in error_history:
            self.features.update(errors)

    def discard_pending(self):
        """Discard a pending prediction without training.

        Used when the actual target is missing or imputed
        and should not be used for online learning.

        Does not update backbone weights, MLP parameters,
        historical features, or training step count.
        """

        if self._pending is None:
            raise RuntimeError("No pending prediction.")

        self._pending = None
