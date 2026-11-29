
"""Causal warm-up error history for the residual gate."""

import numpy as np

from experts.online import ExpertConfig
from experts.scalar import levinson_durbin
from experts.multichannel import whittle


def prefix_forecast(values, config):
    """Fit AR experts using only an available prefix.

    Returns forecasts in raw observation units.
    """

    x = np.asarray(values, dtype=np.float64)

    if x.ndim == 1:
        x = x[:, None]

    L = config.max_order
    n = x.shape[1]

    if len(x) < L:
        raise ValueError("Insufficient prefix observations.")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite prefix observations.")

    # Normalize using only the available prefix
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)

    scale = np.where(
        scale <= config.normalization_floor,
        1.0,
        scale
    )

    z = (x - mean) / scale

    lam = config.forgetting_factor

    # Initialize exponentially weighted autocovariances
    r = np.zeros((L + 1, n, n))

    history = np.zeros((L, n))

    for row in z:

        lagged = np.vstack((row, history))

        products = (
            row[None, :, None]
            * lagged[:, None, :]
        )

        r = lam * r + (1.0 - lam) * products

        history[1:] = history[:-1].copy()
        history[0] = row

    kwargs = {
        "epsilon": config.epsilon,
        "variance_floor": config.variance_floor,
        "reflection_margin": config.reflection_margin
    }

    # Scalar Levinson-Durbin
    if n == 1:

        fit = levinson_durbin(
            r[:, 0, 0],
            **kwargs
        )

        forecasts_z = (
            fit.coefficients @ history[:, 0]
        )[:, None]

    # Multichannel Whittle recursion
    else:

        fit = whittle(r, **kwargs)

        forecasts_z = np.einsum(
            "pkij,kj->pi",
            fit.coefficients,
            history
        )

    # Return forecasts in raw units
    forecasts_raw = mean + scale * forecasts_z

    if not np.isfinite(forecasts_raw).all():
        raise RuntimeError("Nonfinite warm-up forecasts.")

    return forecasts_raw


def build_warmup_errors(
    warmup_values,
    config=ExpertConfig(),
    K=5
):
    """Generate causal historical errors during warm-up.

    Returns an array of shape (K, L), ordered from
    oldest to newest.

    Errors use the final warm-up normalization scale.
    """

    x = np.asarray(
        warmup_values,
        dtype=np.float64
    )

    if x.ndim == 1:
        x = x[:, None]

    L = config.max_order
    T0 = config.warmup_length

    if x.ndim != 2 or len(x) != T0:
        raise ValueError("Expected exactly 5L warm-up rows.")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite warm-up observations.")

    if not 1 <= K <= T0 - L:
        raise ValueError("Invalid warm-up history length.")

    # Final normalization scale used by Jenny's experts
    final_scale = x.std(axis=0, ddof=0)

    final_scale = np.where(
        final_scale <= config.normalization_floor,
        1.0,
        final_scale
    )

    error_history = []

    for t in range(T0 - K, T0):

        # Forecast using observations strictly before t
        forecasts_raw = prefix_forecast(
            x[:t],
            config
        )

        # Observe target only after prediction
        target_raw = x[t]

        # Express errors in final standardized units
        residuals = (
            forecasts_raw - target_raw
        ) / final_scale

        errors = np.sum(
            residuals ** 2,
            axis=1
        )

        error_history.append(errors)

    error_history = np.asarray(error_history)

    if not np.isfinite(error_history).all():
        raise RuntimeError("Nonfinite warm-up errors.")

    return error_history
