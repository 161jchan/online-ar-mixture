"""Plain MLP gate without the fixed-share backbone."""

import torch
import torch.nn as nn


class PlainMLP(nn.Module):

    def __init__(self, L=8, input_dim=56, hidden_dim=64):
        super().__init__()

        self.L = L
        self.input_dim = input_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, L),
        )

        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features, backbone_logits=None):

        if features.shape[-1] != self.input_dim:
            raise ValueError("Incorrect feature dimension.")

        logits = self.network(features)

        return torch.softmax(logits, dim=-1)

    def predict(self, features, backbone_logits, forecasts):

        forecasts = forecasts.detach()

        weights = self.forward(features)

        prediction = weights @ forecasts

        return prediction, weights