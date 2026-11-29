"""Residual MLP with top-k sparse expert selection."""

import torch

from gates.residual_mlp import ResidualMLP


class SparseResidualMLP(ResidualMLP):

    def __init__(
        self,
        L=8,
        input_dim=64,
        hidden_dim=64,
        top_k=3,
    ):

        super().__init__(
            L=L,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
        )

        if not 1 <= top_k <= L:
            raise ValueError("top_k must be between 1 and L.")

        self.top_k = top_k

    def forward(self, features, backbone_logits):

        if features.shape[-1] != self.input_dim:
            raise ValueError("Incorrect feature dimension.")

        backbone_logits = backbone_logits.detach()

        backbone_logits = (
            backbone_logits
            - backbone_logits.mean(dim=-1, keepdim=True)
        )

        residual = self.network(features)

        logits = backbone_logits + residual

        top_values, top_indices = torch.topk(
            logits,
            k=self.top_k,
            dim=-1,
        )

        masked_logits = torch.full_like(
            logits,
            float("-inf"),
        )

        masked_logits = masked_logits.scatter(
            -1,
            top_indices,
            top_values,
        )

        return torch.softmax(masked_logits, dim=-1)
