"""Fixed-share backbone with online learnable eta and alpha."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableBackbone(nn.Module):

    def __init__(
        self,
        L=8,
        eta=0.1,
        alpha=0.01,
        lr=1e-3,
    ):
        super().__init__()

        if L < 1:
            raise ValueError("L must be positive.")

        if eta <= 0 or not 0 < alpha < 1:
            raise ValueError("Invalid initial eta or alpha.")

        self.L = L

        # Unconstrained trainable parameters
        self.raw_eta = nn.Parameter(
            torch.tensor(
                math.log(math.expm1(eta)),
                dtype=torch.float64,
            )
        )

        self.raw_alpha = nn.Parameter(
            torch.tensor(
                math.log(alpha / (1 - alpha)),
                dtype=torch.float64,
            )
        )

        self.optimizer = torch.optim.Adam(
            self.parameters(),
            lr=lr,
        )

        self.register_buffer(
            "log_w",
            torch.full(
                (L,),
                -math.log(L),
                dtype=torch.float64,
            ),
        )

        self.previous_log_w = None
        self.previous_errors = None
        self._pending = None
        self.steps = 0

    @property
    def eta(self):
        return F.softplus(self.raw_eta)

    @property
    def alpha(self):
        return torch.sigmoid(self.raw_alpha)

    def transition(self, log_w, errors):

        log_v = log_w - self.eta * (
            errors - errors.min()
        )

        v = torch.softmax(log_v, dim=0)

        weights = (
            (1 - self.alpha) * v
            + self.alpha / self.L
        )

        return torch.log(weights)

    def get_weights(self):

        return self.log_w.exp().detach().numpy().copy()

    def get_log_weights(self):

        logits = self.log_w.detach()

        return (logits - logits.mean()).numpy().copy()

    def get_hyperparameters(self):

        return {
            "eta": self.eta.detach().item(),
            "alpha": self.alpha.detach().item(),
        }

    def predict(self, forecasts, snapshot=None):

        if self._pending is not None:
            raise RuntimeError("Previous prediction pending.")

        forecasts = torch.as_tensor(
            forecasts,
            dtype=torch.float64,
        ).detach()

        if forecasts.ndim != 2 or forecasts.shape[0] != self.L:
            raise ValueError("Incorrect forecast shape.")

        if not torch.isfinite(forecasts).all():
            raise ValueError("Nonfinite forecasts.")

        # Reconstruct the current weights using
        # the previous observed expert errors.
        if self.previous_errors is not None:

            current_log_w = self.transition(
                self.previous_log_w,
                self.previous_errors,
            )

        else:
            current_log_w = self.log_w.detach().clone()

        weights = current_log_w.exp()

        prediction = weights @ forecasts

        self.log_w = current_log_w.detach().clone()

        self._pending = {
            "prediction": prediction,
            "forecasts": forecasts,
            "log_w": current_log_w.detach().clone(),
        }

        return prediction.detach().numpy().copy()

    def update(
        self,
        target,
        forecasts,
        snapshot=None,
        mixture=None,
    ):

        if self._pending is None:
            raise RuntimeError("Call predict before update.")

        target = torch.as_tensor(
            target,
            dtype=torch.float64,
        ).reshape(-1).detach()

        forecasts = torch.as_tensor(
            forecasts,
            dtype=torch.float64,
        ).detach()

        cached = self._pending

        if not torch.equal(
            forecasts,
            cached["forecasts"],
        ):
            raise ValueError("Forecast mismatch.")

        if target.numel() != forecasts.shape[1]:
            raise ValueError("Target shape mismatch.")

        if not torch.isfinite(target).all():
            raise ValueError("Nonfinite target.")

        prediction = cached["prediction"]

        loss = torch.sum(
            (prediction - target) ** 2
        )

        # Learn eta and alpha from the actual
        # mixture prediction error.
        if prediction.requires_grad:

            self.optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.parameters(),
                max_norm=1.0,
            )

            self.optimizer.step()

        errors = torch.sum(
            (forecasts - target) ** 2,
            dim=1,
        )

        self.previous_log_w = cached["log_w"]
        self.previous_errors = errors.detach().clone()

        with torch.no_grad():

            self.log_w = self.transition(
                self.previous_log_w,
                self.previous_errors,
            ).detach()

        self.steps += 1
        self._pending = None

        return errors.detach().numpy().copy()

    def discard_pending(self):

        if self._pending is None:
            raise RuntimeError("No pending prediction.")

        self._pending = None