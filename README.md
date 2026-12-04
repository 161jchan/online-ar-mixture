# Online mixture of autoregressive experts

ECE 685D Project 1: Online Mixture of Autoregressive Experts — Learning to Gate Levinson–Durbin Predictors.

Jenny implements data, AR experts and FPE; Tasnuba implements Algorithm 1, Hedge, learned gates and gate ablations; Kurt handles RLS, shared evaluation, real-data integration, L/lambda/K sweeps and non-AR experiments.

The directions PDF is authoritative. The report uses the supplied ICLR 2024 LaTeX template and its nine-page main-text limit.

## Gate implementation — handoff for Kurt

### Quick start

Run from the repository root in the project virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.backbone_example
python -m experiments.residual_gate_example
```

The gate requires PyTorch in addition to NumPy. Ensure `requirements.txt` includes `torch>=2.2,<3`.

### Folder structure (Tasnuba's contribution)

```text
gates/
├── __init__.py
├── backbone.py
├── features.py
├── residual_mlp.py
├── online_gate.py
├── warmup.py
├── ablation_features.py
├── ablation_gate.py
├── learnable_backbone.py
├── plain_mlp.py
├── sparse_gate.py
└── evaluation.py

experiments/
├── backbone_example.py
├── residual_gate_example.py
├── gate_ablations.py
├── tune_gates.py
└── evaluate_tuned_gates.py

tests/
├── test_backbone.py
├── test_gate.py
├── test_warmup.py
└── test_ablations.py

results/
└── gates/
    ├── synthetic_results.csv
    ├── ablation_results.csv
    ├── ablation_summary.csv
    ├── ablation_by_setting.csv
    ├── tuning_real.csv
    ├── tuning_synthetic.csv
    ├── selected_real_hyperparameters.json
    ├── selected_synthetic_hyperparameters.json
    ├── tuned_synthetic_results.csv
    └── tuned_synthetic_summary.csv
```

| File | Purpose |
| --- | --- |
| `gates/backbone.py` | `FixedShareBackbone`: Algorithm 1; set `alpha=0` for Hedge. |
| `gates/features.py` | `GateFeatures`: historical log-centered expert errors, two EWMAs and centered backbone log-weights. |
| `gates/residual_mlp.py` | `ResidualMLP`: two-layer ReLU network with zero-initialized output layer; adds learned corrections to backbone logits. |
| `gates/online_gate.py` | `OnlineResidualGate`: combines the backbone, features and MLP; performs one AdamW update per observed target. Set `train_residual=False` for frozen residual verification. |
| `gates/warmup.py` | `prefix_forecast` and `build_warmup_errors`: causal historical errors from warm-up prefixes. |
| `gates/evaluation.py` | `evaluate_saved_forecasts`: interface for comparisons using Jenny's cached forecasts. |
| `gates/ablation_features.py` | Five configurable feature sets. |
| `gates/ablation_gate.py` | Online wrapper for residual, plain and sparse gates. |
| `gates/learnable_backbone.py` | Online differentiable eta/alpha with one-step truncated gradients. |
| `gates/plain_mlp.py` | MLP gate without backbone inputs or residual logits. |
| `gates/sparse_gate.py` | Top-k masked softmax residual gate. |
| `experiments/backbone_example.py` | Standalone Algorithm 1 integration example. |
| `experiments/residual_gate_example.py` | Live expert-bank comparison of Hedge, Algorithm 1, residual, frozen residual, FPE and individual AR experts. |
| `experiments/gate_ablations.py` | Shared-cache synthetic ablation runner. |
| `experiments/tune_gates.py` | Sequential backbone and residual optimizer tuning. |
| `experiments/evaluate_tuned_gates.py` | Locked-parameter evaluation, three-seed real-data support, prediction export and aggregate summaries. |
| `tests/test_backbone.py` | 12 backbone tests. |
| `tests/test_gate.py` | 17 feature, architecture and online-training tests. |
| `tests/test_warmup.py` | 12 causal warm-up tests. |
| `tests/test_ablations.py` | 11 additional gate tests. |
| `results/gates/synthetic_results.csv` | Preliminary results from 21 synthetic runs; not final tuned results. |

### Architecture and online update

For expert errors $e_t(i)=\|y_t-\hat y_t^{(i)}\|_2^2$, Algorithm 1 uses normalized exponential weighting followed by uniform sharing.

Hedge is the special case `alpha=0`.

The uniform baseline uses `alpha=1` with a valid positive eta, maintaining equal expert weights.

The residual gate computes:

`softmax(center(log(w)) + MLP(u))`

where `u` contains the previous K log-centered error vectors, log-centered EWMAs of squared errors (beta=.90,.99), and centered backbone logits.

The default feature dimension is `(K+3)*L=64`.

At each step:

1. Obtain the pre-target expert forecasts.
2. Predict using the current gate weights.
3. Cache the features, logits and expert forecasts.
4. Observe the target.
5. Update the backbone.
6. Take one AdamW step using the cached pre-target inputs.
7. Update the error history.

Expert forecasts and backbone logits are detached.

The final MLP layer starts at zero, so the initial gate matches Algorithm 1. A frozen residual matches Algorithm 1 throughout up to floating-point tolerance.

The first 5L observations initialize the expert bank and gate history. Warm-up predictions use only available prefixes, with historical residuals expressed using the final warm-up scale.

No backbone or MLP training occurs during warm-up. This prefix-based initialization is an implementation convention.

### Default parameters (preliminary, not tuned)

| Parameter | Default |
| --- | --- |
| L (expert count) | 8 |
| K (error history) | 5 |
| EWMA betas | .90, .99 |
| Hidden width | 64 |
| eta (backbone learning rate) | .1 |
| alpha (fixed share) | .01 |
| lr (AdamW) | .001 |
| weight_decay | .1 |
| Default initialization seed | 685 |
| Evaluation seeds | 685, 686, 687 |
| Synthetic forgetting factor | .99 |
| Warm-up | 5L |

### Recommended evaluation entry point

Use `gates/evaluation.py` to avoid refitting the AR experts for each gate configuration. All gates receive identical pre-target forecasts.

```python
import numpy as np
import torch
from experts.online import ExpertConfig
from gates.evaluation import evaluate_saved_forecasts

torch.set_num_threads(1)

dataset = "stationary/n1/seed_685"

config = ExpertConfig(
    max_order=8,
    forgetting_factor=.99,
)

with np.load(
    f"data/generated/{dataset}/observations.npz"
) as data:
    values = data["observations_raw"]

result = evaluate_saved_forecasts(
    forecast_path=(
        f"outputs/experts_fpe/synthetic/"
        f"{dataset}/forecasts.npz"
    ),
    warmup_values=values[:5 * config.max_order],
    config=config,
    K=5,
    eta=.1,
    alpha=.01,
    hidden_dim=64,
    lr=.001,
    weight_decay=.1,
    seed=685,
    update_on_imputed=False,
)

print(result["mse_standardized"])
print(result["mse_raw"])
```

For locked hyperparameter evaluation and three-seed real-data evaluation, use `experiments.evaluate_tuned_gates` as described below.

### Evaluation output dictionary

Let T be the number of post-warm-up forecast rows, L the number of experts, and n the number of channels.

| Key | Contents / shape |
| --- | --- |
| `target_indices` | Original target indices `(T,)`. |
| `scoring_mask` | Boolean mask `(T,)`; use for every reported metric. |
| `observed_mask` | Per-channel observation mask `(T,n)`. |
| `predictions_standardized`, `predictions_raw` | Dictionaries keyed by `hedge`, `backbone`, `residual`, `frozen`, `fpe`; each `(T,n)`. |
| `weights` | Dictionaries keyed by `hedge`, `backbone`, `residual`, `frozen`; each `(T,L)`. Weights are pre-target. |
| `losses_standardized`, `losses_raw` | Per-step losses `(T,)` for each method; `expert` is `(T,L)`. |
| `mse_standardized`, `mse_raw` | Masked mean losses; `expert` contains one value per AR order. |
| `scored_observations` | Number of scored targets. |
| `training_steps` | Number of residual gate updates. |

Example for comparison metrics:

```python
mask = result["scoring_mask"]
loss = result["losses_standardized"]

residual = loss["residual"][mask]
backbone = loss["backbone"][mask]
expert = loss["expert"][mask]

best_fixed_loss = expert.sum(axis=0).min()

regret_best_fixed = (
    residual.sum() - best_fixed_loss
)

per_step_oracle = expert.min(axis=1)

regret_per_step_oracle = (
    residual - per_step_oracle
).sum()

improvement_pct = (
    100
    * (backbone.mean() - residual.mean())
    / backbone.mean()
)
```

Use original target indices for regime/segment boundaries. Compare methods on identical masks and units.

Losses sum squared errors across channels (not divided by n).

### Real-data evaluation protocol

| Dataset | Channels | Forgetting factor | Split index | Held-out scored targets |
| --- | ---: | ---: | ---: | ---: |
| Sunspots | 1 | .995 | 666 | 2667 |
| ETTh1 | 7 | .98 | 3484 | 13936 |

Reuse `load_real(name)` from `data.real` and the configuration in the corresponding `summary.json`.

Saved forecasts are under:

```text
outputs/experts_fpe/real/<name>/forecasts.npz
```

For tuning, `experiments.tune_gates` restricts processing to target indices strictly before the split.

`evaluation_start` alone restricts scoring, not training.

During final evaluation the gate is replayed from warm-up through the tuning prefix and continues causal updates on held-out targets with locked hyperparameters.

Incomplete targets are excluded from scoring and gate updates; the expert bank uses its existing forward-filled inputs.

The real-data gate runner supports three predefined initialization seeds:

```python
REAL_SEEDS = (685, 686, 687)
```

Both ETTh1 and Sunspots use these seeds.

All three seeds share:

- The same chronological data trajectory.
- The same expert forecasts.
- The same development/holdout boundary.
- The same scoring and observation masks.
- The same selected hyperparameters.
- The same architecture and feature configuration.
- The same causal online update procedure.

Only the initialization seed changes for the learned residual gate.

The mathematical baselines are deterministic and are expected to produce identical results across the three seeds.

The seed-based standard deviation measures initialization variability on the same real-data trajectory, not variability across independent datasets.

### Gate ablations and tuning

| Experiment | Configuration |
| --- | --- |
| Learning ladder | Hedge, fixed-share, learnable eta/alpha, residual MLP, plain MLP |
| Feature modes | `last_error`, `window`, `window_ewma`, `recent_x`, `logdet_sigma` |
| Learning rate | 0.0001, 0.0003, 0.001 |
| Weight decay | 0, 0.01, 0.1, 0.3 |
| Sparse gate | Top-3 (or fewer if L < 3) |
| Backbone eta grid | 0.01, 0.05, 0.1, 0.3, 1.0 |
| Backbone alpha grid | 0, 0.001, 0.005, 0.01, 0.05 |
| Replay | Not used |

Residual feature comparisons retain centered backbone logits.

Recent observations and stabilized centered log determinants are separate additions to the window+EWMA features, using only pre-target information.

The plain MLP excludes backbone features and logits.

The learnable backbone uses positive eta (softplus), alpha in (0,1) (sigmoid), Adam at 0.001 and gradient clipping at 1; it differentiates through one transition, not the full history.

Sparse gating masks all but the top-k logits before softmax. Only k=3 was evaluated in the main sparse comparison.

Run from the repository root after generating Jenny's cached expert forecasts (see Reproduce below):

```bash
python -m unittest discover -s tests -v

python -m experiments.gate_ablations --max-steps 200

python -m experiments.gate_ablations --all

python -m experiments.tune_gates --mode real

python -m experiments.tune_gates --mode synthetic

python -m experiments.evaluate_tuned_gates \
    --mode synthetic \
    --max-steps 200

python -m experiments.evaluate_tuned_gates \
    --mode synthetic
```

Tuning first selects Hedge and positive-share fixed-share separately from 25 combinations, then selects the residual optimizer from 12 combinations using the best positive-share backbone.

Synthetic selection uses seed 685 separately for each setting; all three seeds were previously examined, so these are development comparisons, not independent tests.

Real tuning uses only the first 20% of each stream.

Selected settings are saved in:

```text
results/gates/selected_real_hyperparameters.json
results/gates/selected_synthetic_hyperparameters.json
```

Do not retune after inspecting held-out results.

| Real dataset | Fixed-share eta | alpha | Residual lr | weight decay |
| --- | ---: | ---: | ---: | ---: |
| ETTh1 | .05 | .05 | .001 | .3 |
| Sunspots | .3 | .001 | .001 | 0 |

The Hedge hyperparameters are selected separately and are also stored in the frozen JSON configuration.

### Three-seed real-data evaluation

The updated gate runner supports seeds 685, 686 and 687 for both ETTh1 and Sunspots.

It automatically evaluates four gate configurations:

- Uniform.
- Hedge.
- Fixed-share (Algorithm 1).
- Residual MLP.

This produces 24 model runs:

```text
2 datasets x 3 seeds x 4 models = 24 runs
```

All runs reuse the previously selected hyperparameters.

The runner validates the development split and expert configuration against the saved tuning configuration before evaluation.

#### Development-only smoke test

Use the following command to test the runner without evaluating held-out targets:

```bash
python -m experiments.evaluate_tuned_gates \
    --mode real \
    --development-only \
    --max-steps 100
```

The smoke test processes at most 100 post-warm-up targets for each dataset and seed, strictly within the development prefix.

To evaluate the entire development prefix without entering the holdout:

```bash
python -m experiments.evaluate_tuned_gates \
    --mode real \
    --development-only
```

Development outputs are stored separately from final held-out outputs.

The smoke test writes:

```text
outputs/tuned_gates/real_development/smoke_test/
├── etth1/
│   ├── seed_685/predictions.npz
│   ├── seed_686/predictions.npz
│   └── seed_687/predictions.npz
└── sunspots/
    ├── seed_685/predictions.npz
    ├── seed_686/predictions.npz
    └── seed_687/predictions.npz
```

The corresponding CSV files are:

```text
results/gates/tuned_real_results_development_smoke_test.csv
results/gates/tuned_real_summary_development_smoke_test.csv
```

These are development diagnostics, not final report results.

#### Development boundary verification

After running the smoke test, verify that all saved target indices remain strictly before the holdout split:

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np

config = json.loads(
    Path(
        "results/gates/selected_real_hyperparameters.json"
    ).read_text()
)

root = Path(
    "outputs/tuned_gates/real_development/smoke_test"
)

for dataset in ("etth1", "sunspots"):

    split = config[dataset]["split_index"]

    for seed in (685, 686, 687):

        path = (
            root
            / dataset
            / f"seed_{seed}"
            / "predictions.npz"
        )

        with np.load(path) as data:

            assert data["target_indices"].max() < split
            assert int(data["seed"]) == seed

            print(
                f"PASS: {dataset}, seed={seed}"
            )

print(
    "All six runs stayed within the development prefix."
)
PY
```

All six boundary checks passed during development testing.

#### Final held-out evaluation

The previous real holdouts have already been evaluated with gate initialization 685. Existing archived results are documented in the [shared evaluation instructions](results/evaluation/README.md).

The updated runner adds seeds 686 and 687 and supports aggregation across all three initializations.

The updated three-seed held-out evaluation has not been executed as part of this gate-runner update.

Before executing the final three-seed evaluation:

1. Confirm the interpretation of the assignment's single-pass requirement.
2. Preserve the existing seed-685 archived predictions and metrics.
3. Confirm that the previously selected hyperparameters remain unchanged.
4. Update the shared evaluation scripts to consume the new per-seed output paths.
5. Coordinate the final evaluation with the team.

Once the protocol has been agreed upon, the final evaluation command is:

```bash
python -m experiments.evaluate_tuned_gates \
    --mode real \
    --confirm-heldout
```

The current runner evaluates each initialization separately in chronological order, with one predict-before-update pass per seed.

Hyperparameters remain fixed throughout. The model parameters and gate weights continue to update causally after observing each target.

Only the held-out 80% contributes to final held-out metrics.

If the assignment requires a literal single traversal of the real stream across all three initializations, the seeded gates must instead be advanced together within one chronological loop.

The interpretation of this requirement should be confirmed before the final evaluation.

The runner rejects truncated held-out evaluations and protects existing held-out outputs against accidental overwriting.

If existing outputs prevent execution, do not delete them or bypass the protection without coordinating with the team.

Previously archived seed-685 results should be reused where appropriate to avoid unnecessary repeated evaluation.

### Locked evaluation output files

Synthetic predictions retain the existing directory structure:

```text
outputs/tuned_gates/synthetic/<setting>/seed_<seed>/predictions.npz
```

Real-data predictions use separate directories for each dataset and initialization seed:

```text
outputs/tuned_gates/real/
├── evaluation_manifest.json
├── etth1/
│   ├── seed_685/predictions.npz
│   ├── seed_686/predictions.npz
│   └── seed_687/predictions.npz
└── sunspots/
    ├── seed_685/predictions.npz
    ├── seed_686/predictions.npz
    └── seed_687/predictions.npz
```

The older single-seed real-data output layout was:

```text
outputs/tuned_gates/real/<dataset>/predictions.npz
```

Downstream evaluation scripts that assume the older layout need to be updated to read the new seed-specific paths.

The updated runner exports:

```text
results/gates/tuned_real_results.csv
results/gates/tuned_real_summary.csv
```

The first CSV contains individual model results for each dataset and seed.

The summary CSV contains the mean and sample standard deviation across the three seeds.

### Prediction archive contents

Each `predictions.npz` contains:

| Field | Description |
| --- | --- |
| `seed` | Initialization seed. |
| `target_indices` | Original chronological target indices. |
| `scoring_mask` | Boolean mask for valid evaluation targets. |
| `observed_mask` | Per-channel observation mask. |
| `targets_standardized` | Standardized targets. |
| `targets_raw` | Raw-unit targets. |
| `normalization_mean` | Frozen warm-up normalization mean. |
| `normalization_scale` | Frozen warm-up normalization scale. |
| `<model>_predictions_standardized` | Standardized predictions. |
| `<model>_predictions_raw` | Raw-unit predictions. |
| `<model>_weights` | Pre-target expert mixture weights. |
| `<model>_losses_standardized` | Per-target standardized squared vector losses. |
| `<model>_losses_raw` | Per-target raw squared vector losses. |

The model names are:

```text
uniform
hedge
fixed_share
residual
```

Predictions have shape `(T,n)`, weights have shape `(T,L)`, and losses have shape `(T,)`.

Use the scoring mask for every reported metric.

The prediction archive includes the processed chronological stream, including the development prefix during final evaluation. Only entries selected by `scoring_mask` contribute to held-out metrics.

### Loading predictions for shared evaluation

Example:

```python
from pathlib import Path
import numpy as np

root = Path("outputs/tuned_gates/real")

for dataset in ("etth1", "sunspots"):

    for seed in (685, 686, 687):

        path = (
            root
            / dataset
            / f"seed_{seed}"
            / "predictions.npz"
        )

        with np.load(path) as data:

            mask = data["scoring_mask"]

            indices = data["target_indices"][mask]

            residual_loss = (
                data["residual_losses_standardized"][mask]
            )

            fixed_share_loss = (
                data["fixed_share_losses_standardized"][mask]
            )

            residual_weights = (
                data["residual_weights"][mask]
            )

            print(
                dataset,
                seed,
                residual_loss.mean(),
                fixed_share_loss.mean(),
            )
```

The older `evaluate_saved_forecasts` interface remains available for frozen-residual/FPE checks.

The shared evaluation scores RLS and the three hindsight comparators, and includes a separate non-AR expert experiment.

See the [shared evaluation instructions](results/evaluation/README.md) for integration and figure generation.

### Three-seed result summary

The updated real-data summary contains the following columns:

```text
dataset
model
num_seeds
seeds
mse_standardized_mean
mse_standardized_std
mse_raw_mean
mse_raw_std
improvement_pct_mean
improvement_pct_std
scored_steps_per_seed
```

Sample standard deviation is computed using `ddof=1`.

Improvement is measured relative to the tuned fixed-share baseline:

```text
Improvement (%) =
100 * (MSE_fixed_share - MSE_model) / MSE_fixed_share
```

Positive values indicate lower loss than fixed-share.

For deterministic methods, standard deviation across initialization seeds is expected to be zero.

The evaluation manifest records:

- Evaluation status.
- Dataset names.
- Initialization seeds.
- Selected hyperparameters.
- Evaluation protocol.
- Number of completed model runs.

The manifest is marked `started` before held-out evaluation and `completed` after successful result export.

An interrupted run must be reviewed before any further held-out processing.

### Gate results and verification

The latest repository verification passed all 97 unit tests, including the 11 gate-ablation tests.

Completed gate experiments:

| Experiment | Model runs |
| --- | ---: |
| Synthetic ablations | 357 |
| Real-prefix tuning | 74 |
| Synthetic tuning | 259 |
| Locked synthetic evaluation | 84 |
| Three-seed real development smoke test | 24 |

The updated three-seed runner successfully generated six separate prediction archives and both individual and aggregate result CSV files.

All six development boundary checks passed.

Default-setting ablations are not tuned comparisons.

| Gate ablation (default settings) | Mean improvement vs fixed-share (%) | Wins / 21 |
| --- | ---: | ---: |
| Residual, last error | .642 | 21 |
| Residual, window | .618 | 20 |
| Residual, window + EWMA | .628 | 20 |
| Residual, recent X | .648 | 20 |
| Residual, log-det covariance | .636 | 20 |
| Sparse top-3 | .630 | 20 |
| Plain MLP | .366 | 14 |
| Learnable backbone | .191 | 19 |
| Hedge | -.093 | 9 |

Locked synthetic results (standardized squared vector loss, mean +/- sample SD across three seeds):

| Setting | Uniform | Hedge | Fixed-share | Residual |
| --- | --- | --- | --- | --- |
| Drifting n=1 | .361090 +/- .103005 | .359123 +/- .099408 | .354150 +/- .095861 | .354048 +/- .095805 |
| Stationary n=1 | .652245 +/- .205523 | .642558 +/- .206490 | .643486 +/- .207043 | .642763 +/- .206553 |
| Stationary n=3 | 1.047763 +/- .361290 | 1.024168 +/- .364427 | 1.022886 +/- .363619 | 1.020876 +/- .365113 |
| Switching n=1 T=2000 | .546443 +/- .364083 | .539574 +/- .364409 | .535702 +/- .360269 | .535542 +/- .360201 |
| Switching n=1 T=500 | .673894 +/- .439629 | .665481 +/- .434640 | .653970 +/- .431701 | .653924 +/- .431473 |
| Switching n=3 T=2000 | 1.262916 +/- .459547 | 1.238143 +/- .446477 | 1.228891 +/- .441573 | 1.227710 +/- .442572 |
| Switching n=3 T=500 | 1.461553 +/- .572714 | 1.441344 +/- .558475 | 1.432979 +/- .551809 | 1.431542 +/- .552964 |

Residual wins against tuned fixed-share in 19/21 streams and has the lowest mean among these four gates in 6/7 settings.

Gains are small; significance is not established.

Hedge has the lowest mean in stationary n=1.

ETTh1 expert stale/fallback diagnostics must be considered in interpreting results.

The [integrated evaluation and figures](results/evaluation/README.md) cover all synthetic streams and the previously evaluated real holdouts.

The updated three-seed real-data results still require integration.

### Three-seed development smoke test results

The following results are based on the first 100 post-warm-up development targets for each dataset and seed.

They are included only to verify the functionality of the updated runner.

| Model | ETTh1 mean +/- SD | Sunspots mean +/- SD |
| --- | --- | --- |
| Uniform | 15.173222 +/- .000000 | .269222 +/- .000000 |
| Hedge | 4.437727 +/- .000000 | .263580 +/- .000000 |
| Fixed-share | 5.172659 +/- .000000 | .265627 +/- .000000 |
| Residual MLP | 4.800061 +/- .005998 | .265481 +/- .000038 |

The residual gate produces different predictions across initialization seeds, while the deterministic baselines produce identical metrics.

The residual improves upon fixed-share in all six smoke test dataset-seed combinations. Hedge has the lowest loss among the four tested methods in these short development runs.

These smoke test results must not be presented as final held-out performance.

### Regenerate the locked synthetic summary

Regenerate the locked synthetic summary table without refitting:

```bash
python - <<'PYCODE'
import csv
from collections import defaultdict
import numpy as np

with open(
    "results/gates/tuned_synthetic_results.csv"
) as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for r in rows:

    setting = r["dataset"].rsplit("/", 1)[0]

    groups[
        (setting, r["model"])
    ].append(
        float(r["mse_standardized"])
    )

with open(
    "results/gates/tuned_synthetic_summary.csv",
    "w",
    newline=""
) as f:

    w = csv.writer(f)

    w.writerow([
        "setting",
        "model",
        "mean_mse",
        "std_mse",
        "num_seeds",
    ])

    for (setting, model), v in sorted(groups.items()):

        w.writerow([
            setting,
            model,
            np.mean(v),
            np.std(v, ddof=1),
            len(v),
        ])
PYCODE
```

### Gate handoff status

Completed:

- Algorithm 1 fixed-share backbone.
- Hedge and uniform baselines.
- Residual MLP architecture and online training.
- Causal warm-up history.
- Frozen residual equivalence checks.
- Five feature configurations.
- Learnable eta/alpha backbone.
- Plain MLP gate.
- Sparse top-3 gate.
- Synthetic gate ablations.
- Synthetic hyperparameter tuning.
- Real-prefix hyperparameter tuning.
- Locked synthetic evaluation across three seeds.
- Three-seed real-data runner.
- Separate real-data prediction archives.
- Automatic mean and standard deviation summaries.
- Development-only testing.
- Holdout boundary verification.
- Held-out rerun protection.
- All 97 repository unit tests.

Remaining integration tasks:

- Confirm the single-pass evaluation interpretation.
- Preserve the existing seed-685 real-data results.
- Coordinate evaluation of the additional real-data seeds.
- Integrate seed-specific predictions into the shared evaluation.
- Update final real-data tables and figures.
- Complete report integration.

No additional hyperparameter tuning should be performed after inspecting held-out results.

## Reproduce

Run from the repository root after installing requirements.txt:

~~~powershell
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p test_multichannel.py -v
python -m unittest discover -s tests -k LevinsonTests -v
python -m data.real --download
python -m experiments.experts_fpe synthetic --variants
python -m experiments.experts_fpe real
python -m experiments.experts_fpe aggregate
python -m experiments.experts_fpe plots
~~~

Downloads occur only when a cache is absent. Cache hits verify SHA-256 and use no network.

Existing run summaries skip completed experiments.

To independently recompute into a separate destination, append `--output outputs/reproduction` to the synthetic, real, aggregate and plots commands.

A reproduction is an audit of frozen settings, not a new opportunity to tune held-out data.

The plots command reads saved forecasts and redraws every new PDF without refitting or examining real targets to choose settings.

It creates expert_fpe.pdf for all 23 main streams; stationary coefficient_paths.pdf, coefficients_by_order.pdf, covariance_paths.pdf and covariance_by_order.pdf for n=1,3 and all three seeds; and comparisons.pdf.

Coefficient figures compare raw-unit estimates with generating coefficients.

Covariance entries and trace(Sigma)/n summaries are labeled. Temporal SD describes fluctuations, not confidence intervals.

Original data-overview figures:

```bash
python -m experiments.generate_synthetic
```

This recreates the original seeded datasets.

Original scalar diagnostics:

```bash
python -m experiments.stationary
```

This now reads saved observations.

These reproduce all PDFs under `outputs/synthetic_data` and `outputs/stationary`, respectively.

## Teammate contract

~~~python
from experts import ExpertConfig, OnlineARExperts

bank = OnlineARExperts(
    ExpertConfig()
).initialize(values[:40])

forecasts_z = bank.predict()               
# (L,n), before target arrives

before = bank.snapshot()                  
# copied pre-target state

target_z = bank.standardize(values[40])    
# score saved forecasts

bank.update(values[40])                   
# refit for the next target
~~~

Inputs are raw observations (M,n); initialization consumes exactly 5L rows.

Warm-up per-channel mean and population SD are frozen; constant channels use scale 1.

No generating coefficients enter the forecasting loop.

Legacy scalar coefficients/covariances retain their old shapes; explicitly named coefficient arrays use (order,lag,output,input).

`forecasts.npz` contains pre-target expert forecasts (time,L,n), error covariances (time,L,n,n), targets, FPE forecasts/orders/log-scores/fallback flags, fresh/stale diagnostics, observed/scoring masks, target indices and normalization.

Raw and standardized fields are named explicitly.

Coefficient paths are saved every 10 targets (n<=3), or 25 (ETT), with their own target indices; covariances/forecasts are saved every target.

Load with `numpy.load(...)`, without pickle.

Loss is squared Euclidean error summed across channels; divide by n for per-channel MSE.

Gate/comparison owners should use standardized forecasts/targets consistently.

For x=mu+D z, A_raw[k]=D A_z[k] D^-1, Sigma_raw=D Sigma_z D, and the raw intercept is mu-sum(A_raw[k])mu.

Thus multichannel standardized coefficients cannot be compared directly with raw generating matrices.

## Recursion and verification

Use R[k]=E[z_t z_(t-k)^T] and newest-first lag vectors.

In the dense check, block T[i,j] is R[j-i] for j>=i and R[i-j]^T otherwise; solve A T=[R[1] ... R[p]] independently with numpy.linalg.solve.

At order p, the forward/backward recursion uses preceding coefficients A,B and error covariances F,G:

- Delta=R[p]-sum_j A[j] R[p-j], for j=1..p-1.
- Kf=Delta G^-1; Kb=Delta^T F^-1.
- Anew[j]=A[j]-Kf B[p-j]; Bnew[j]=B[j]-Kb A[p-j]; append Kf,Kb.
- Fnew=F-Kf Delta^T; Gnew=G-Kb Delta.

All updates use unchanged preceding-order arrays.

This is one O(L^2 n^3) order recursion, not repeated block fitting.

Regularize only a working copy: R[0]+=epsilon*trace(R[0])/n I, epsilon=1e-6.

Both updated covariances must be positive definite above 1e-12; the largest singular value of Cholesky-whitened Delta must be below 1-1e-10.

Whitening gives the assignment's normalized singular values; raw Kf norm may exceed one.

A failed order and every higher order retain their previous estimates, with stale counters.

Never-successful orders start at zero coefficients and identity covariance.

Tests obtain deterministic population covariances from an independent companion Lyapunov equation, check scalar reduction, nonsymmetric lag covariances, cross-channel lag orientation, seven channels, valid raw reflections above one, failure retention, copied snapshots and causality.

Every fresh order at every main-run pre-target state is also checked against the independent dense solve.

Inspected derivation: [Scherrer and Funovits, RLDM technical notes, Durbin-Levinson-Whittle section](https://berndfunovits.com/RLDM/articles/b_RLDM_technicaldetails.html).

Also inspected: [Barnett/Seth MVGC solver documentation](https://users.sussex.ac.uk/~lionelb/MVGC/html/autocov_to_var.html).

Original Whittle (1963) and Akaike (1969) full texts were inaccessible in this session; Wiggins-Robinson (1965) was not accessed.

FPE follows the assignment's explicit formula.

**Human multichannel derivation/code review remains PENDING.**

## FPE and experimental protocol

FPE(p)=det(Sigma_p)*((Neff+p*n+1)/(Neff-p*n-1))^n, Neff=1/(1-lambda).

Evaluate in log space.

Exclude stale, asymmetric, nonfinite, non-PD covariances and nonpositive denominators (including roundoff-zero).

Ties choose the smallest order.

If all are excluded, retain the previous selected order (initially 1), flag fallback, and forecast with its retained coefficients.

All 21 existing 10,000-row synthetic datasets are reused, seeds 685,686,687; main L=8, lambda=.99 was fixed in advance.

L=4,8,12 and lambda=.98,.99,.995 are compared on stationary and T=500 data for n=1,3.

L and lambda vary separately; no gate ablations in the expert-only experiments.

Each L uses its required 5L warm-up.

Comparisons use common targets 60..9999 and raw loss, with sample SD across three seeds; aggregate removes the short earlier prefix by deterministic replay.

Main metrics retain the assignment's full post-warm-up interval.

For each real series, select lambda from the same three-value grid using only first-20% prequential standardized FPE loss; write frozen_protocol.json before the full pass.

L=8 stays fixed.

The expert evaluation processes the remaining 80% once with ongoing causal updates.

Held-out metrics are separate from descriptive full-stream metrics.

The expert forecasts and FPE choices are deterministic for the frozen real streams.

The learned residual can change across gate initializations.

The updated gate runner supports seeds 685, 686 and 687 while retaining the frozen expert forecasts and hyperparameters.

The three-seed gate evaluation protocol and existing seed-685 archives should be coordinated before executing additional held-out runs.

ETTh1: [ETDataset, Zhou et al., Informer (AAAI 2021)](https://github.com/zhouhaoyi/ETDataset), all seven numeric columns in source order; date is excluded from model inputs.

Hourly timestamps are timezone-naive source labels.

Sunspots: [WDC-SILSO, Royal Observatory of Belgium, Brussels](https://www.sidc.be/SILSO/datafiles), monthly V2.0 column 4, [DOI](https://doi.org/10.24414/qnza-ac80), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Monthly timestamps label the first of the month.

These are frozen historical vintages, not an as-published historical-vintage backtest.

Both loaders reject duplicate/out-of-order timestamps, insert missing grid rows, and forward-fill each channel; leading missing cells use zero.

Incomplete targets are excluded from losses.

SILSO -1 is missing. Its documented future-interpolated February 1824 is also masked and past-filled.

Cached source bytes remain unmodified; manifests record URLs, retrieval times, version/credit and hashes.

## Observed results

All 43 expert/data correctness checks passed in the original expert verification.

The latest full repository test suite passed all 97 tests.

At L=8 and lambda=.99, stationary FPE raw loss was 1.04270 +/- 0.01826 for n=1 and 3.34593 +/- 0.13200 for n=3 (three-seed mean +/- sample SD; vector loss sums channels).

Population tests recover exact coefficients and the AR(4) covariance plateau; finite-stream estimates fluctuate under fixed forgetting, and additional orders can lower fitted covariance while worsening prediction.

Held-out standardized FPE loss was 9.83540 on ETTh1 (lambda=.98, n=7) and .37224 on sunspots (lambda=.995, n=1).

ETTh1 used the explicitly flagged FPE fallback on 8,215 of 13,936 held-out targets; sunspots used it on none of 2,667 observed held-out targets.

These ETTh1 results include retained fits and must be interpreted with the guard/stale diagnostics.

Human multichannel review remains pending.

## Files

- `data/synthetic.py`: Original seeded generators; observations and truth are separate.
- `data/real.py`: Causal parsing, cached downloads and source verification.
- `experts/scalar.py`: Scalar Levinson-Durbin and independent direct solve.
- `experts/multichannel.py`: Forward/backward Whittle recursion and block direct solve.
- `experts/online.py`: Causal normalized scalar/vector expert bank and copied handoff.
- `experts/fpe.py`: Guarded log-FPE order selection with explicit fallback.
- `experiments/experts_fpe.py`: Saved-data runs, tuning freeze, verification and PDF figures.
- `experiments/stationary.py`: Original scalar diagnostics, reading saved data.
- `experiments/generate_synthetic.py`: Original synthetic datasets/data-overview figures.
- `experiments/gate_example.py`: Forecast/score/update hooks for Tasnuba.
- `gates/backbone.py`: Algorithm 1 and Hedge.
- `gates/features.py`: Historical error and backbone features.
- `gates/residual_mlp.py`: Residual neural gate.
- `gates/online_gate.py`: Causal online gate updates.
- `gates/warmup.py`: Causal warm-up error history.
- `gates/ablation_features.py`: Configurable feature modes.
- `gates/ablation_gate.py`: Configurable online gate architectures.
- `gates/learnable_backbone.py`: Online learning of eta and alpha.
- `gates/plain_mlp.py`: Standalone MLP gate.
- `gates/sparse_gate.py`: Sparse top-k residual gate.
- `gates/evaluation.py`: Shared forecast evaluation interface.
- `experiments/gate_ablations.py`: Gate architecture, feature and optimizer ablations.
- `experiments/tune_gates.py`: Development-only hyperparameter selection.
- `experiments/evaluate_tuned_gates.py`: Locked evaluation and three-seed real-data prediction export.
- `tests/test_pipeline.py` and `tests/test_synthetic.py`: Original scalar/data checks.
- `tests/test_multichannel.py`: Independent population, matrix and online checks.
- `tests/test_fpe_real.py`: FPE boundaries, missing cells, timestamp/cache checks.
- `tests/test_experiments.py`: Saved handoff causality and FPE alignment.
- `tests/test_backbone.py`: Fixed-share and Hedge correctness.
- `tests/test_gate.py`: Neural gate and online training correctness.
- `tests/test_warmup.py`: Causal warm-up verification.
- `tests/test_ablations.py`: Gate ablation verification.
- `outputs/experts_fpe`: Main forecasts, variant summaries, PDFs, aggregate and verification.
- `outputs/tuned_gates`: Locked gate predictions and evaluation manifests.
- `results/gates`: Gate ablations, tuning configurations, evaluation results and summaries.
- `results/evaluation`: Shared evaluation results and reproduction instructions.

## Repository hygiene

Development smoke test outputs are temporary diagnostics and should not be committed as final experiment results.

When submitting changes to the gate runner, stage only the intended source code and documentation.

Do not accidentally commit:

- `.DS_Store`
- Local virtual environments.
- Python cache files.
- Temporary smoke test CSV files.
- Temporary development prediction archives.
- Duplicate generated experiment outputs.

Preserve existing tracked experiment artifacts required for the shared evaluation.
