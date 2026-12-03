
"""Residual MLP gate for online mixture of AR experts."""

import torch
import torch.nn as nn


class ResidualMLP(nn.Module):

    def __init__(self, L=8, input_dim=64, hidden_dim=64):
        super().__init__()

        self.L = L
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Residual neural network
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, L)
        )

        # Zero-initialize the final layer
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features, backbone_logits):
        """Return learned mixture weights.

        features: (..., input_dim)
        backbone_logits: (..., L)
        output: (..., L)
        """

        if features.shape[-1] != self.input_dim:
            raise ValueError("Incorrect feature dimension.")

        if backbone_logits.shape[-1] != self.L:
            raise ValueError("Incorrect backbone dimension.")

        # Prevent gradients through the backbone
        backbone_logits = backbone_logits.detach()

        # Center backbone log-weights
        backbone_logits = (
            backbone_logits
            - backbone_logits.mean(dim=-1, keepdim=True)
        )

        # Learn a correction to Algorithm 1
        residual = self.network(features)

        # Combine backbone and learned correction
        logits = backbone_logits + residual

        # Convert logits into mixture weights
        weights = torch.softmax(logits, dim=-1)

        return weights

    def predict(self, features, backbone_logits, forecasts):
        """Return mixture prediction and expert weights.

        forecasts: (L, n)
        prediction: (n,)
        weights: (L,)
        """

        # Expert forecasts are not trainable
        forecasts = forecasts.detach()

        weights = self.forward(
            features, backbone_logits
        )

        prediction = weights @ forecasts

        return prediction, weights
