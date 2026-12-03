"""Configurable feature sets for gate ablation experiments."""

import numpy as np

from gates.features import GateFeatures


class AblationFeatures(GateFeatures):

    MODES = (
        "last_error",
        "window",
        "window_ewma",
        "recent_x",
        "logdet_sigma",
    )

    def __init__(
        self,
        L=8,
        K=5,
        n=1,
        mode="window_ewma",
        eps=1e-8,
        include_backbone=True,
    ):
        if mode not in self.MODES:
            raise ValueError(f"Unknown feature mode: {mode}")

        super().__init__(L=L, K=K, eps=eps)

        self.mode = mode
        self.n = n
        self.include_backbone = include_backbone

        dimensions = {
            "last_error": L,
            "window": K * L,
            "window_ewma": (K + 2) * L,
            "recent_x": (K + 2) * L + n,
            "logdet_sigma": (K + 3) * L,
        }

        self.input_dim = dimensions[mode]

        if include_backbone:
            self.input_dim += L

    def build(
        self,
        backbone_logits,
        recent_x=None,
        covariances=None,
    ):
        parts = []

        if self.mode == "last_error":
            parts.append(self.history[-1])
        else:
            parts.append(
                np.concatenate(list(self.history))
            )

        if self.mode in (
            "window_ewma",
            "recent_x",
            "logdet_sigma",
        ):
            parts.extend(
                self._transform_errors(row)
                for row in self.ewma
            )

        if self.include_backbone:
            logits = np.asarray(
                backbone_logits, dtype=np.float64
            ).reshape(self.L)

            parts.append(logits - logits.mean())

        if self.mode == "recent_x":
            if recent_x is None:
                raise ValueError("Recent observation required.")

            x = np.asarray(
                recent_x, dtype=np.float64
            ).reshape(self.n)

            parts.append(x)

        if self.mode == "logdet_sigma":
            if covariances is None:
                raise ValueError("Covariances required.")

            covariances = np.asarray(
                covariances, dtype=np.float64
            )

            if covariances.shape != (
                self.L, self.n, self.n
            ):
                raise ValueError("Incorrect covariance shape.")

            logdets = []

            for covariance in covariances:
                covariance = (
                    covariance + covariance.T
                ) / 2

                eigenvalues = np.linalg.eigvalsh(
                    covariance
                )

                eigenvalues = np.maximum(
                    eigenvalues, self.eps
                )

                logdets.append(
                    np.log(eigenvalues).sum()
                )

            logdets = np.asarray(logdets)
            parts.append(logdets - logdets.mean())

        features = np.concatenate(parts).astype(
            np.float32
        )

        if features.shape != (self.input_dim,):
            raise ValueError("Incorrect feature dimension.")

        if not np.isfinite(features).all():
            raise ValueError("Nonfinite features.")

        return features