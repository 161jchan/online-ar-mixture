
"""Integration test for the fixed-share backbone."""

from pathlib import Path
import numpy as np

from gates.backbone import FixedShareBackbone
from experiments.gate_example import stream_with_gate


def main():

    # Load Jenny's stationary AR(4) dataset
    path = Path(
        "data/generated/stationary/n1/"
        "seed_685/observations.npz"
    )

    values = np.load(path)["observations_raw"]

    # Initialize Algorithm 1
    backbone = FixedShareBackbone(
        L=8,
        eta=0.1,
        alpha=0.01
    )

    mixture_errors = []
    weight_history = []

    def gate_predict(forecasts, snapshot):

        # Save weights before observing the target
        weight_history.append(
            backbone.get_weights().copy()
        )

        return backbone.predict(forecasts, snapshot)

    def gate_update(target, forecasts, snapshot, mixture):

        # Calculate mixture prediction error
        target = np.asarray(target).reshape(-1)

        error = np.sum((target - mixture) ** 2)
        mixture_errors.append(error)

        # Update backbone after observing the target
        backbone.update(
            target, forecasts, snapshot, mixture
        )

    # Connect our backbone to Jenny's experts
    expert_errors, final = stream_with_gate(
        values,
        gate_predict=gate_predict,
        gate_update=gate_update
    )

    mixture_errors = np.asarray(mixture_errors)
    weight_history = np.asarray(weight_history)

    expert_mse = expert_errors.mean(axis=0)
    mixture_mse = mixture_errors.mean()

    print("\n===== BACKBONE INTEGRATION TEST =====")

    print("Total observations:", len(values))
    print("Scored observations:", len(mixture_errors))

    print("\nPer-expert MSE:")

    for i, mse in enumerate(expert_mse):
        print(f"AR({i+1}): {mse:.6f}")

    print("\nAlgorithm 1 MSE:", mixture_mse)

    print("Best single expert:",
          np.argmin(expert_mse) + 1)

    print("Best single expert MSE:",
          expert_mse.min())

    print("\nFinal backbone weights:")
    print(backbone.get_weights())

    # Integration sanity checks
    assert len(mixture_errors) == len(expert_errors)

    assert np.isfinite(mixture_errors).all()

    assert np.isfinite(weight_history).all()

    assert np.all(weight_history >= 0)

    np.testing.assert_allclose(
        weight_history.sum(axis=1),
        1.0
    )

    print("\nAll integration checks passed!")


if __name__ == "__main__":
    main()
