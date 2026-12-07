# Online Mixture of Autoregressive Experts: Learning to Gate Levinson–Durbin Predictors

**Tasnuba Islam, Kurt Ma, and Jenny Chan**

Duke University  
ECE 685D: Introduction to Deep Learning | Fall 2026

## Overview

This project investigates online time-series forecasting by combining autoregressive (AR) experts of different orders. We extend a mathematical fixed-share backbone with a residual neural gate that learns to adapt expert weights using historical prediction errors.

The framework is evaluated on stationary, switching and drifting synthetic time series, along with two real-world datasets: ETTh1 and Sunspots.

## Contributors

- **Tasnuba Islam:** Fixed-share backbone, residual neural gate, feature construction, online training, gate ablations and hyperparameter tuning.
- **Kurt Ma:** RLS baseline, integrated evaluation, sensitivity experiments, non-AR experts and visualization.
- **Jenny Chan:** Data pipelines, scalar and multichannel AR experts, Levinson–Durbin recursion, FPE baseline and expert diagnostics.

## Repository Structure

```text
data/           # Data generation and preprocessing
experts/        # AR experts and FPE baseline
gates/          # Mathematical and neural gating methods
experiments/    # Experiment and evaluation scripts
outputs/        # Cached forecasts and predictions
results/        # Experimental results and figures
tests/          # Unit tests
requirements.txt
```

## Installation

```bash
git clone https://github.com/161jchan/online-ar-mixture.git
cd online-ar-mixture

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

All experiments can be executed on CPU. Run the following reproduction commands from the repository root.

## 1. Data Generation and Autoregressive Experts

### 1.1 Synthetic Data Generation

```bash
python -m experiments.generate_synthetic
```

The synthetic experiments include seven stationary, switching and drifting settings.

- Development seeds: 685, 686, 687.
- Fresh confirmation seeds: 688, 689, 690.

Generated datasets are stored in:

```text
data/generated/
```

### 1.2 Real-Data Preprocessing

Real datasets:

- [ETTh1](https://github.com/zhouhaoyi/ETDataset)
- [Sunspots](https://www.sidc.be/SILSO/datafiles)

Download or verify the cached datasets:

```bash
python -m data.real --download
```

<!-- Jenny: Add dataset specifications, preprocessing and data provenance here. -->

### 1.3 Scalar and Multichannel AR Experts

<!-- Jenny: Add expert implementation details and usage instructions here. -->

### 1.4 FPE Baseline

<!-- Jenny: Add FPE implementation and configuration details here. -->

### 1.5 Generate Expert Forecasts

```bash
python -m experiments.experts_fpe synthetic --variants
python -m experiments.experts_fpe real
python -m experiments.experts_fpe aggregate
python -m experiments.experts_fpe plots
```

Expert forecasts are saved in:

```text
outputs/experts_fpe/
```

All gating methods use shared expert forecasts for consistent comparison. If using the provided forecast archives, regeneration is not required.

### 1.6 Expert Diagnostics and Results

<!-- Jenny: Add expert verification, sensitivity experiments, diagnostic commands and result locations here. -->

## 2. Mathematical and Neural Gating

### 2.1 Gate Implementation

The gating framework combines a mathematical fixed-share backbone with a residual MLP that learns corrections to the expert mixture weights.

All gates follow a causal predict-then-update protocol. Historical features are constructed before observing the current target, and neural parameters are updated online after the target becomes available.

| File | Description |
|---|---|
| `gates/backbone.py` | Fixed-share backbone and Hedge |
| `gates/features.py` | Historical error features |
| `gates/residual_mlp.py` | Residual neural network |
| `gates/online_gate.py` | Online prediction and training |
| `gates/warmup.py` | Causal warm-up initialization |
| `gates/evaluation.py` | Gate evaluation using cached forecasts |
| `gates/ablation_features.py` | Alternative feature configurations |
| `gates/ablation_gate.py` | Configurable gate architectures |
| `gates/learnable_backbone.py` | Learnable backbone parameters |
| `gates/plain_mlp.py` | Plain neural gate |
| `gates/sparse_gate.py` | Sparse residual gate |

### 2.2 Default Gate Configuration

| Parameter | Value |
|---|---:|
| Number of experts | 8 |
| Error-history length | 5 |
| Warm-up observations | 40 |
| Input dimension | 64 |
| Hidden dimension | 64 |
| EWMA decay rates | 0.90, 0.99 |
| Backbone learning rate (eta) | 0.1 |
| Sharing coefficient (alpha) | 0.01 |
| Residual learning rate | 0.001 |
| Weight decay | 0.1 |
| Optimizer | AdamW |
| Forgetting factor | 0.99 |
| Default seed | 685 |

The default gate uses historical centered log-errors, exponentially weighted error statistics and mathematical backbone logits.

The residual MLP uses ReLU activation and a zero-initialized output layer. Setting `train_residual=False` disables neural updates and reproduces the mathematical backbone within numerical tolerance.

These defaults are used for the gate ablations. Final evaluation uses the selected hyperparameter configurations.

### 2.3 Standalone Examples

Run the mathematical backbone and residual gate demonstrations:

```bash
python -m experiments.backbone_example
python -m experiments.residual_gate_example
```

These examples demonstrate expert weighting, online updates and frozen-residual equivalence.

### 2.4 Gate Architecture and Feature Ablations

Run the complete ablation experiment:

```bash
python -m experiments.gate_ablations --all
```

For a shorter verification run:

```bash
python -m experiments.gate_ablations --max-steps 200
```

The complete experiment evaluates 17 configurations across 21 synthetic streams, producing 357 model runs.

Architecture comparisons:

| Architecture | Description |
|---|---|
| Hedge | Exponential weighting without fixed sharing |
| Fixed-share | Mathematical backbone |
| Learnable backbone | Online learning of eta and alpha |
| Residual MLP | Neural correction to backbone logits |
| Plain MLP | Neural gating without backbone information |
| Sparse residual | Top-3 residual gating |

Feature comparisons:

| Feature Mode | Description |
|---|---|
| `last_error` | Most recent centered log-errors |
| `window` | Previous K centered log-error vectors |
| `window_ewma` | Historical error window and EWMA statistics |
| `recent_x` | Window, EWMA and recent observations |
| `logdet_sigma` | Window, EWMA and expert covariance features |

All residual feature configurations retain the mathematical backbone logits.

Optimizer ablations:

- Learning rates: 0.0001, 0.0003, 0.001.
- Weight decay: 0, 0.01, 0.1, 0.3.

Learning rate and weight decay are varied separately in the default-setting ablations.

Results:

- [Individual ablation results](results/gates/ablation_results.csv)
- [Ablation summary](results/gates/ablation_summary.csv)
- [Results by setting](results/gates/ablation_by_setting.csv)

### 2.5 Hyperparameter Tuning

Run synthetic and real-data hyperparameter tuning:

```bash
python -m experiments.tune_gates --mode synthetic
python -m experiments.tune_gates --mode real
```

Search space:

| Parameter | Candidates |
|---|---|
| Backbone learning rate | 0.01, 0.05, 0.1, 0.3, 1.0 |
| Sharing coefficient | 0, 0.001, 0.005, 0.01, 0.05 |
| Residual learning rate | 0.0001, 0.0003, 0.001 |
| Weight decay | 0, 0.01, 0.1, 0.3 |

Hedge and fixed-share parameters are selected separately from 25 backbone configurations. The residual optimizer is subsequently selected from 12 learning-rate and weight-decay combinations using the selected fixed-share backbone.

Synthetic tuning uses seed 685 for each of the seven settings at forgetting factor 0.99. Real-data tuning uses only the first 20% of each chronological trajectory.

The selected configurations are saved in:

- [Synthetic hyperparameters](results/gates/selected_synthetic_hyperparameters.json)
- [Real-data hyperparameters](results/gates/selected_real_hyperparameters.json)

These files can be reused to reproduce the evaluation without repeating the hyperparameter search.

### 2.6 Synthetic Gate Evaluation

Run the original locked synthetic evaluation:

```bash
python -m experiments.evaluate_tuned_gates --mode synthetic
```

This evaluates uniform, Hedge, fixed-share and residual gating using the selected hyperparameters across seven synthetic settings and three development seeds.

Results:

- [Individual synthetic results](results/gates/tuned_synthetic_results.csv)
- [Synthetic summary](results/gates/tuned_synthetic_summary.csv)

Prediction archives:

```text
outputs/tuned_gates/synthetic/<setting>/seed_<seed>/predictions.npz
```

The original synthetic evaluation uses forgetting factor 0.99 and seeds 685–687.

For forgetting-factor selection and fresh synthetic confirmation using seeds 688–690, see Section 3 and the [integrated evaluation README](results/evaluation/README.md).

### 2.7 Real-Data Development Evaluation

Run the development-only evaluation:

```bash
python -m experiments.evaluate_tuned_gates --mode real --development-only
```

For a shorter verification run:

```bash
python -m experiments.evaluate_tuned_gates \
    --mode real \
    --development-only \
    --max-steps 100
```

The development-only mode restricts processing to the development prefix.

| Dataset | Development Split Index | Forgetting Factor |
|---|---:|---:|
| ETTh1 | 3484 | 0.98 |
| Sunspots | 666 | 0.995 |

Both datasets use initialization seeds 685, 686 and 687.

Development prediction archives are stored in:

```text
outputs/tuned_gates/real_development/
```

These outputs are development diagnostics and are not the final held-out results.

The final joint real-data evaluation is documented in Section 3.

### 2.8 Gate Results and Prediction Archives

Gate experiment results are stored in:

```text
results/gates/
├── ablation_results.csv
├── ablation_summary.csv
├── ablation_by_setting.csv
├── selected_synthetic_hyperparameters.json
├── selected_real_hyperparameters.json
├── tuned_synthetic_results.csv
└── tuned_synthetic_summary.csv
```

Prediction archives contain:

- Standardized and raw predictions.
- Expert mixture weights.
- Per-target prediction losses.
- Original chronological target indices.
- Observation and scoring masks.
- Frozen normalization statistics.

The scoring mask must be applied when computing evaluation metrics from the saved predictions.

## 3. Integrated Evaluation

Detailed evaluation documentation is available in the [integrated evaluation README](results/evaluation/README.md).

### 3.1 RLS Baseline

<!-- Kurt: Add RLS implementation, configuration and reproduction instructions here. -->

### 3.2 Evaluation Metrics and Baseline Comparisons

<!-- Kurt: Add evaluation metrics, hindsight comparators and comparison protocols here. -->

### 3.3 Final Joint Real-Data Evaluation

The final three-seed real-data evaluation is implemented in:

```text
experiments/evaluation/joint_real.py
```

Final results and prediction archives:

```text
results/evaluation/joint-real/
```

<!-- Kurt: Add the final joint evaluation commands and chronological evaluation protocol here. -->

### 3.4 Forgetting-Factor Selection and Fresh Synthetic Confirmation

The fresh synthetic confirmation uses seeds 688–690, with forgetting factors selected using development seeds 685–687.

Results:

```text
results/evaluation/synthetic-lambda/
```

<!-- Kurt: Add forgetting-factor selection and fresh confirmation reproduction commands here. -->

### 3.5 Sensitivity Experiments

<!-- Kurt: Add expert-count, forgetting-factor and history-length sensitivity experiments here. -->

### 3.6 Non-AR Expert Experiments

<!-- Kurt: Add non-AR expert implementation and reproduction instructions here. -->

### 3.7 Reproducing Tables and Figures

Regenerate the main evaluation tables and overview figures from archived predictions:

```bash
OUT="$(mktemp -d)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -m experiments.evaluation.score --repo . --output "$OUT"
python -m experiments.evaluation.overview "$OUT"
```

<!-- Kurt: Add remaining visualization, diagnostic and evaluation commands here. -->

## 4. Results and Output Locations

| Location | Contents |
|---|---|
| `data/generated/` | Generated synthetic datasets |
| `outputs/experts_fpe/` | Expert forecasts and FPE predictions |
| `outputs/tuned_gates/` | Gate predictions, weights and losses |
| `results/gates/` | Gate ablations, tuning and synthetic evaluation |
| `results/evaluation/` | Integrated comparison metrics and figures |
| `results/evaluation/joint-real/` | Final real-data evaluation |
| `results/evaluation/synthetic-lambda/` | Forgetting-factor selection and fresh confirmation |

## 5. Unit Tests

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

Run individual gate test suites:

```bash
python -m unittest discover -s tests -p "test_backbone.py" -v
python -m unittest discover -s tests -p "test_gate.py" -v
python -m unittest discover -s tests -p "test_warmup.py" -v
python -m unittest discover -s tests -p "test_ablations.py" -v
```
