
"""Integration experiment for online residual gating."""

import time
from pathlib import Path

import numpy as np
import torch

from experts.online import ExpertConfig, OnlineARExperts
from experts.fpe import select_fpe

from gates.backbone import FixedShareBackbone
from gates.online_gate import OnlineResidualGate
from gates.warmup import build_warmup_errors


def run_experiment(
    values,
    L=8,
    K=5,
    lam=0.99,
    eta=0.1,
    alpha=0.01,
    lr=0.001,
    weight_decay=0.1,
    hidden_dim=64,
    seed=685
):

    x = np.asarray(values, dtype=np.float64)

    if x.ndim == 1:
        x = x[:, None]

    config = ExpertConfig(
        max_order=L,
        forgetting_factor=lam
    )

    T0 = config.warmup_length
    n = x.shape[1]

    if len(x) <= T0:
        raise ValueError("Insufficient observations.")

    # Initialize Jenny's AR experts
    bank = OnlineARExperts(config).initialize(x[:T0])

    # Algorithm 1
    backbone = FixedShareBackbone(
        L=L,
        eta=eta,
        alpha=alpha
    )

    # Hedge baseline
    hedge = FixedShareBackbone(
        L=L,
        eta=eta,
        alpha=0.0
    )

    # Trainable residual MLP
    gate = OnlineResidualGate(
        L=L,
        K=K,
        eta=eta,
        alpha=alpha,
        hidden_dim=hidden_dim,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed
    )

    # Frozen residual for equivalence checking
    frozen_gate = OnlineResidualGate(
        L=L,
        K=K,
        eta=eta,
        alpha=alpha,
        hidden_dim=hidden_dim,
        seed=seed,
        train_residual=False
    )

    # Initialize causal warm-up history
    warmup_errors = build_warmup_errors(
        x[:T0],
        config=config,
        K=K
    )

    gate.initialize_history(warmup_errors)
    frozen_gate.initialize_history(warmup_errors)

    # Storage
    losses = {
        "expert": [],
        "fpe": [],
        "hedge": [],
        "backbone": [],
        "residual": [],
        "frozen": []
    }

    weights = {
        "hedge": [],
        "backbone": [],
        "residual": []
    }

    fpe_orders = []
    previous_order = 1

    start_time = time.perf_counter()

    print("\n===== RESIDUAL GATE EXPERIMENT =====")
    print("Observations:", len(x))
    print("Channels:", n)
    print("Experts:", L)
    print("Warm-up:", T0)
    print("Feature dimension:", gate.features.input_dim)
    print("Seed:", seed)

    for t in range(T0, len(x)):

        # =====================================
        # BEFORE OBSERVING THE TARGET
        # =====================================

        forecasts = bank.predict()
        snapshot = bank.snapshot()

        assert snapshot["next_target_index"] == t

        # FPE selection
        choice = select_fpe(
            snapshot["error_covariances_standardized"],
            config.forgetting_factor,
            fresh=snapshot["diagnostics"]["fresh"],
            previous_order=previous_order
        )

        previous_order = choice.order
        fpe_orders.append(choice.order)

        pred_fpe = forecasts[choice.order - 1]

        # Baseline predictions
        pred_backbone = backbone.predict(forecasts)
        pred_hedge = hedge.predict(forecasts)

        # MLP predictions
        pred_residual = gate.predict(
            forecasts, snapshot
        )

        pred_frozen = frozen_gate.predict(
            forecasts, snapshot
        )

        # Record prediction-time weights
        weights["backbone"].append(
            backbone.get_weights().copy()
        )

        weights["hedge"].append(
            hedge.get_weights().copy()
        )

        weights["residual"].append(
            gate.get_weights()
        )

        # Frozen residual must match Algorithm 1
        np.testing.assert_allclose(
            pred_frozen,
            pred_backbone,
            atol=1e-6,
            rtol=1e-6
        )

        # =====================================
        # OBSERVE THE TARGET
        # =====================================

        target_raw = x[t]

        target = np.asarray(
            bank.standardize(target_raw)
        ).reshape(-1)

        # Record losses before updating
        losses["expert"].append(
            np.sum(
                (forecasts - target) ** 2,
                axis=1
            )
        )

        losses["fpe"].append(
            np.sum((pred_fpe - target) ** 2)
        )

        losses["backbone"].append(
            np.sum((pred_backbone - target) ** 2)
        )

        losses["hedge"].append(
            np.sum((pred_hedge - target) ** 2)
        )

        losses["residual"].append(
            np.sum((pred_residual - target) ** 2)
        )

        losses["frozen"].append(
            np.sum((pred_frozen - target) ** 2)
        )

        # =====================================
        # UPDATE ALL MODELS
        # =====================================

        bank.update(target_raw)

        backbone.update(target, forecasts)

        hedge.update(target, forecasts)

        gate.update(
            target,
            forecasts,
            snapshot,
            pred_residual
        )

        frozen_gate.update(
            target,
            forecasts,
            snapshot,
            pred_frozen
        )

        if (t - T0 + 1) % 1000 == 0:

            print(
                f"Processed {t - T0 + 1}"
                f"/{len(x) - T0} observations",
                flush=True
            )

    # Convert histories to arrays
    losses = {
        key: np.asarray(value)
        for key, value in losses.items()
    }

    weights = {
        key: np.asarray(value)
        for key, value in weights.items()
    }

    # Numerical checks
    for key, value in losses.items():

        assert len(value) == len(x) - T0
        assert np.isfinite(value).all(), key

    for key, value in weights.items():

        assert np.isfinite(value).all(), key
        assert np.all(value >= 0), key

        np.testing.assert_allclose(
            value.sum(axis=1),
            1.0,
            atol=1e-6
        )

    expert_mse = losses["expert"].mean(axis=0)

    best_order = int(np.argmin(expert_mse)) + 1

    best_mse = float(expert_mse.min())

    print("\n===== FINAL RESULTS =====")
    print("Scored observations:", len(x) - T0)

    print("\nIndividual AR experts:")

    for i, mse in enumerate(expert_mse):

        print(f"AR({i + 1}): {mse:.6f}")

    print(
        f"\nBest expert AR({best_order}): "
        f"{best_mse:.6f}"
    )

    print(f"FPE:          {losses['fpe'].mean():.6f}")
    print(f"Hedge:        {losses['hedge'].mean():.6f}")
    print(f"Algorithm 1:  {losses['backbone'].mean():.6f}")
    print(f"Residual MLP: {losses['residual'].mean():.6f}")
    print(f"Frozen MLP:   {losses['frozen'].mean():.6f}")

    baseline_mse = losses["backbone"].mean()
    residual_mse = losses["residual"].mean()

    if baseline_mse > 0:

        improvement = (
            (baseline_mse - residual_mse)
            / baseline_mse
        ) * 100

        print(
            f"\nResidual improvement over Algorithm 1: "
            f"{improvement:.4f}%"
        )

    print("\nFinal residual gate weights:")
    print(gate.get_weights())

    print("Training steps:", gate.steps)

    assert gate.steps == len(x) - T0

    print(
        "Runtime:",
        round(time.perf_counter() - start_time, 2),
        "seconds"
    )

    print("\nAll integration checks passed!")

    return {
        "losses": losses,
        "weights": weights,
        "fpe_orders": np.asarray(fpe_orders),
        "target_indices": np.arange(T0, len(x))
    }


def main():

    torch.set_num_threads(1)

    path = Path(
        "data/generated/stationary/n1/"
        "seed_685/observations.npz"
    )

    values = np.load(path)["observations_raw"]

    run_experiment(values)


if __name__ == "__main__":
    main()
