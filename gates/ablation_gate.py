"""Unified online gate for architecture and feature ablations."""

import numpy as np
import torch

from gates.online_gate import OnlineResidualGate
from gates.ablation_features import AblationFeatures
from gates.residual_mlp import ResidualMLP
from gates.plain_mlp import PlainMLP
from gates.sparse_gate import SparseResidualMLP


class OnlineAblationGate(OnlineResidualGate):

    def __init__(
        self,
        L=8,
        K=5,
        n=1,
        eta=0.1,
        alpha=0.01,
        hidden_dim=64,
        lr=1e-3,
        weight_decay=0.1,
        seed=685,
        architecture="residual",
        feature_mode="window_ewma",
        top_k=3,
    ):

        if architecture not in (
            "residual", "plain", "sparse"
        ):
            raise ValueError("Unknown architecture.")

        super().__init__(
            L=L,
            K=K,
            eta=eta,
            alpha=alpha,
            hidden_dim=hidden_dim,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )

        self.architecture = architecture
        self.feature_mode = feature_mode
        self.n = n

        self.features = AblationFeatures(
            L=L,
            K=K,
            n=n,
            mode=feature_mode,
            include_backbone=(
                architecture != "plain"
            ),
        )

        torch.manual_seed(seed)

        model_kwargs = {
            "L": L,
            "input_dim": self.features.input_dim,
            "hidden_dim": hidden_dim,
        }

        if architecture == "residual":

            self.model = ResidualMLP(
                **model_kwargs
            )

        elif architecture == "plain":

            self.model = PlainMLP(
                **model_kwargs
            )

        else:

            self.model = SparseResidualMLP(
                **model_kwargs,
                top_k=top_k,
            )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    def predict(
        self,
        forecasts,
        snapshot=None,
        recent_x=None,
        covariances=None,
    ):

        if self._pending is not None:
            raise RuntimeError(
                "Previous prediction has not been updated."
            )

        forecasts = np.asarray(
            forecasts,
            dtype=np.float64,
        )

        if forecasts.shape != (self.L, self.n):
            raise ValueError("Incorrect forecast shape.")

        if not np.isfinite(forecasts).all():
            raise ValueError("Nonfinite forecasts.")

        if snapshot is not None:

            if recent_x is None:

                history = snapshot.get(
                    "history_standardized_newest_first"
                )

                if history is not None:
                    recent_x = np.asarray(
                        history[0]
                    ).reshape(-1)

            if covariances is None:

                covariances = snapshot.get(
                    "error_covariances_standardized"
                )

        backbone_logits = (
            self.backbone.get_log_weights()
        )

        u = self.features.build(
            backbone_logits=backbone_logits,
            recent_x=recent_x,
            covariances=covariances,
        )

        u_tensor = torch.tensor(
            u,
            dtype=torch.float32,
        )

        logits_tensor = torch.tensor(
            backbone_logits,
            dtype=torch.float32,
        ).detach()

        forecast_tensor = torch.tensor(
            forecasts,
            dtype=torch.float32,
        ).detach()

        with torch.no_grad():

            prediction, weights = self.model.predict(
                u_tensor,
                logits_tensor,
                forecast_tensor,
            )

        self.last_weights = (
            weights.numpy().copy()
        )

        self._pending = {
            "features": u_tensor,
            "logits": logits_tensor,
            "forecasts": forecast_tensor,
            "forecasts_np": forecasts.copy(),
            "prediction": prediction.numpy().copy(),
        }

        return prediction.numpy().copy()