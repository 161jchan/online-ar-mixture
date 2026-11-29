
"""Evaluate online gates using shared precomputed AR forecasts."""

import numpy as np

from experts.online import ExpertConfig
from gates.backbone import FixedShareBackbone
from gates.online_gate import OnlineResidualGate
from gates.warmup import build_warmup_errors


def evaluate_saved_forecasts(
    forecast_path,
    warmup_values,
    config=ExpertConfig(),
    K=5,
    eta=0.1,
    alpha=0.01,
    hidden_dim=64,
    lr=1e-3,
    weight_decay=0.1,
    seed=685,
    evaluation_start=None,
    update_on_imputed=False
):
    """Evaluate gates on identical precomputed expert forecasts.

    Training uses standardized observations.
    Evaluation returns both standardized and raw losses.
    """

    # =========================================
    # 1. Load shared forecasts
    # =========================================

    with np.load(forecast_path, allow_pickle=False) as data:

        forecasts = data["forecasts_standardized"]
        targets = data["targets_standardized"]

        forecasts_raw = data["forecasts_raw"]
        targets_raw = data["targets_raw"]

        fpe = data["fpe_forecasts_standardized"]
        fpe_raw = data["fpe_forecasts_raw"]

        target_indices = data["target_indices"]
        scoring_mask = data["scoring_mask"].copy()
        observed_mask = data["observed_mask"]

        mean = data["normalization_mean"]
        scale = data["normalization_scale"]

    T, L, n = forecasts.shape

    if L != config.max_order:
        raise ValueError("Expert order mismatch.")

    if targets.shape != (T, n):
        raise ValueError("Target shape mismatch.")

    if observed_mask.shape != (T, n):
        raise ValueError("Observed mask shape mismatch.")

    if scoring_mask.shape != (T,):
        raise ValueError("Scoring mask shape mismatch.")

    if not np.isfinite(forecasts).all():
        raise ValueError("Nonfinite forecasts.")

    if not np.isfinite(targets).all():
        raise ValueError("Nonfinite targets.")

    np.testing.assert_array_equal(
        target_indices,
        np.arange(
            config.warmup_length,
            config.warmup_length + T
        )
    )

    # =========================================
    # 2. Verify normalization
    # =========================================

    warmup = np.asarray(
        warmup_values, dtype=np.float64
    )

    if warmup.ndim == 1:
        warmup = warmup[:, None]

    if warmup.shape != (config.warmup_length, n):
        raise ValueError("Incorrect warm-up shape.")

    expected_mean = warmup.mean(axis=0)
    expected_scale = warmup.std(axis=0)

    expected_scale = np.where(
        expected_scale <= config.normalization_floor,
        1.0,
        expected_scale
    )

    np.testing.assert_allclose(
        expected_mean,
        np.asarray(mean).reshape(-1)
    )

    np.testing.assert_allclose(
        expected_scale,
        np.asarray(scale).reshape(-1)
    )

    np.testing.assert_allclose(
        forecasts * scale + mean,
        forecasts_raw,
        atol=1e-8,
        rtol=1e-8
    )

    np.testing.assert_allclose(
        targets * scale + mean,
        targets_raw,
        atol=1e-8,
        rtol=1e-8
    )

    # =========================================
    # 3. Define evaluation mask
    # =========================================

    fully_observed = observed_mask.all(axis=1)

    scoring_mask &= fully_observed

    if evaluation_start is not None:

        scoring_mask &= (
            target_indices >= evaluation_start
        )

    if not scoring_mask.any():
        raise ValueError("No valid evaluation targets.")

    # =========================================
    # 4. Initialize all gates
    # =========================================

    backbone = FixedShareBackbone(
        L=L, eta=eta, alpha=alpha
    )

    hedge = FixedShareBackbone(
        L=L, eta=eta, alpha=0.0
    )

    gate_kwargs = dict(
        L=L,
        K=K,
        eta=eta,
        alpha=alpha,
        hidden_dim=hidden_dim,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed
    )

    residual = OnlineResidualGate(
        **gate_kwargs
    )

    frozen = OnlineResidualGate(
        **gate_kwargs,
        train_residual=False
    )

    warmup_errors = build_warmup_errors(
        warmup,
        config=config,
        K=K
    )

    residual.initialize_history(warmup_errors)
    frozen.initialize_history(warmup_errors)

    # =========================================
    # 5. Allocate output arrays
    # =========================================

    predictions = {
        name: np.empty((T, n))
        for name in (
            "hedge",
            "backbone",
            "residual",
            "frozen"
        )
    }

    weights = {
        name: np.empty((T, L))
        for name in predictions
    }

    # =========================================
    # 6. Sequential online evaluation
    # =========================================

    for t in range(T):

        expert_predictions = forecasts[t]

        # Predict before observing target
        predictions["hedge"][t] = hedge.predict(
            expert_predictions
        )

        predictions["backbone"][t] = backbone.predict(
            expert_predictions
        )

        predictions["residual"][t] = residual.predict(
            expert_predictions
        )

        predictions["frozen"][t] = frozen.predict(
            expert_predictions
        )

        weights["hedge"][t] = hedge.get_weights()
        weights["backbone"][t] = backbone.get_weights()
        weights["residual"][t] = residual.get_weights()
        weights["frozen"][t] = frozen.get_weights()

        # Frozen residual must reproduce Algorithm 1
        np.testing.assert_allclose(
            predictions["frozen"][t],
            predictions["backbone"][t],
            atol=1e-6,
            rtol=1e-6
        )

        # Observe target after prediction
        target = targets[t]

        # Missing targets are not genuine observations
        if not fully_observed[t] and not update_on_imputed:

            residual.discard_pending()
            frozen.discard_pending()

            continue

        # Update only after target is available
        backbone.update(
            target, expert_predictions
        )

        hedge.update(
            target, expert_predictions
        )

        residual.update(
            target, expert_predictions
        )

        frozen.update(
            target, expert_predictions
        )

    # =========================================
    # 7. Calculate standardized and raw losses
    # =========================================

    predictions["fpe"] = fpe

    predictions_raw = {
        name: pred * scale + mean
        for name, pred in predictions.items()
    }

    predictions_raw["fpe"] = fpe_raw

    losses_standardized = {
        name: np.sum(
            (pred - targets) ** 2,
            axis=1
        )
        for name, pred in predictions.items()
    }

    losses_raw = {
        name: np.sum(
            (pred - targets_raw) ** 2,
            axis=1
        )
        for name, pred in predictions_raw.items()
    }

    losses_standardized["expert"] = np.sum(
        (forecasts - targets[:, None, :]) ** 2,
        axis=2
    )

    losses_raw["expert"] = np.sum(
        (forecasts_raw - targets_raw[:, None, :]) ** 2,
        axis=2
    )

    # =========================================
    # 8. Aggregate only valid evaluation targets
    # =========================================

    mse_standardized = {
        name: loss[scoring_mask].mean(axis=0)
        for name, loss in losses_standardized.items()
    }

    mse_raw = {
        name: loss[scoring_mask].mean(axis=0)
        for name, loss in losses_raw.items()
    }

    # =========================================
    # 9. Numerical checks
    # =========================================

    for name, value in weights.items():

        assert np.isfinite(value).all(), name
        assert np.all(value >= 0), name

        np.testing.assert_allclose(
            value.sum(axis=1),
            1.0,
            atol=1e-6
        )

    for loss_dict in (
        losses_standardized,
        losses_raw
    ):

        for name, value in loss_dict.items():

            assert np.isfinite(value).all(), name

    return {
        "target_indices": target_indices,
        "scoring_mask": scoring_mask,
        "observed_mask": observed_mask,
        "predictions_standardized": predictions,
        "predictions_raw": predictions_raw,
        "weights": weights,
        "losses_standardized": losses_standardized,
        "losses_raw": losses_raw,
        "mse_standardized": mse_standardized,
        "mse_raw": mse_raw,
        "scored_observations": int(scoring_mask.sum()),
        "training_steps": residual.steps
    }
