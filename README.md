# Online Mixture of Autoregressive Experts: Learning to Gate Levinson–Durbin Predictors

**Tasnuba Islam, Kurt Ma, and Jenny Chan**

Department of Electrical and Computer Engineering  
Duke University  
ECE 685D: Introduction to Deep Learning | Fall 2026

## Overview

This repository contains the implementation and experimental evaluation of an online mixture of autoregressive (AR) experts. We investigate whether a residual neural gate can improve upon a fixed-share weighting algorithm by learning from historical expert prediction errors.

The framework is evaluated on stationary, regime-switching, and drifting synthetic time series, as well as two real-world datasets: ETTh1 and Sunspots.

## Contributors

| Contributor | Contributions |
|---|---|
| Tasnuba Islam | Fixed-share backbone, residual neural gating, feature construction, online optimization, gate ablations, and hyperparameter tuning |
| Kurt Ma | RLS baseline, integrated evaluation, sensitivity analysis, non-AR expert experiments, and visualization |
| Jenny Chan | Data generation and preprocessing, scalar and multichannel AR experts, Levinson–Durbin recursion, FPE baseline, and expert diagnostics |

## Repository Structure

```text
data/           # Data generation and preprocessing
experts/        # Autoregressive experts and FPE baseline
gates/          # Mathematical and neural gating methods
experiments/    # Experimental and evaluation scripts
outputs/        # Forecast and prediction archives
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

python -m pip install -r requirements.txt
```

All reproduction commands should be executed from the repository root.

## 1. Data and Autoregressive Experts

### 1.1 Datasets

The synthetic benchmark consists of seven stationary, regime-switching, and drifting settings.

- Development seeds: 685, 686, 687
- Fresh confirmation seeds: 688, 689, 690

Generate the synthetic datasets:

```bash
python -m experiments.generate_synthetic
```

The real-world experiments use:

- [ETTh1](https://github.com/zhouhaoyi/ETDataset)
- [Sunspots](https://www.sidc.be/SILSO/datafiles)

Download the real datasets:

```bash
python -m data.real --download
```

### 1.2 Autoregressive Experts and FPE

<!-- Jenny: Add AR expert and FPE implementation details here. -->

### 1.3 Expert Forecast Generation

```bash
python -m experiments.experts_fpe synthetic --variants
python -m experiments.experts_fpe real
python -m experiments.experts_fpe aggregate
python -m experiments.experts_fpe plots
```

Forecast archives are stored in `outputs/experts_fpe/`.

### 1.4 Expert Verification and Diagnostics

<!-- Jenny: Add verification procedures, diagnostic commands, and result locations here. -->

## 2. Mathematical and Neural Gating

### 2.1 Implementation

The proposed gate learns a residual correction to the fixed-share backbone logits using historical expert prediction errors. All methods follow a causal predict-then-update protocol.

| Module | Description |
|---|---|
| `gates/backbone.py` | Fixed-share and Hedge updates |
| `gates/features.py` | Historical error feature construction |
| `gates/residual_mlp.py` | Residual MLP |
| `gates/online_gate.py` | Online prediction and optimization |
| `gates/warmup.py` | Warm-up initialization |
| `gates/evaluation.py` | Evaluation using cached expert forecasts |
| `gates/ablation_features.py` | Feature ablations |
| `gates/ablation_gate.py` | Gate architecture ablations |
| `gates/learnable_backbone.py` | Learnable backbone parameters |
| `gates/plain_mlp.py` | Neural gate without the backbone |
| `gates/sparse_gate.py` | Sparse residual gating |

### 2.2 Default Configuration

| Parameter | Value |
|---|---:|
| Number of experts (L) | 8 |
| Error-history length (K) | 5 |
| Warm-up length | 40 |
| Input dimension | 64 |
| Hidden dimension | 64 |
| EWMA decay rates | 0.90, 0.99 |
| Backbone learning rate (eta) | 0.1 |
| Sharing coefficient (alpha) | 0.01 |
| Residual learning rate | 0.001 |
| Weight decay | 0.1 |
| Optimizer | AdamW |
| Forgetting factor | 0.99 |

The default feature representation includes historical centered log-errors, exponentially weighted error statistics, and centered backbone logits.

The residual MLP uses ReLU activation and a zero-initialized output layer. Setting `train_residual=False` recovers the fixed-share backbone within numerical tolerance.

These configurations are used for the default-setting ablations. Tuned evaluation configurations are stored separately.

### 2.3 Implementation Examples

```bash
python -m experiments.backbone_example
python -m experiments.residual_gate_example
```

These scripts demonstrate the backbone updates and residual gate optimization.

### 2.4 Gate Ablations

Run the complete ablation study:

```bash
python -m experiments.gate_ablations --all
```

For a shorter verification run:

```bash
python -m experiments.gate_ablations --max-steps 200
```

The full study evaluates 17 configurations across 21 synthetic streams.

Architecture comparisons include Hedge, fixed-share, residual MLP, learnable backbone, plain MLP, and top-3 sparse residual gating.

Feature configurations:

| Configuration | Features |
|---|---|
| `last_error` | Most recent centered log-errors |
| `window` | Historical log-error window |
| `window_ewma` | Historical window and EWMA statistics |
| `recent_x` | Window, EWMA, and recent observations |
| `logdet_sigma` | Window, EWMA, and covariance features |

All residual feature configurations retain the backbone logits.

Optimizer ablations vary the learning rate and weight decay separately:

- Learning rate: 0.0001, 0.0003, 0.001
- Weight decay: 0, 0.01, 0.1, 0.3

Results:

- [Per-run results](results/gates/ablation_results.csv)
- [Aggregate results](results/gates/ablation_summary.csv)
- [Results by synthetic setting](results/gates/ablation_by_setting.csv)

### 2.5 Hyperparameter Selection

```bash
python -m experiments.tune_gates --mode synthetic
python -m experiments.tune_gates --mode real
```

Search space:

| Parameter | Candidate Values |
|---|---|
| Backbone learning rate (eta) | 0.01, 0.05, 0.1, 0.3, 1.0 |
| Sharing coefficient (alpha) | 0, 0.001, 0.005, 0.01, 0.05 |
| Residual learning rate | 0.0001, 0.0003, 0.001 |
| Weight decay | 0, 0.01, 0.1, 0.3 |

Hedge and fixed-share configurations are selected separately from the backbone grid. The residual optimizer is subsequently tuned using the selected fixed-share configuration.

Synthetic tuning uses seed 685 for each setting with a forgetting factor of 0.99. Real-data tuning is restricted to the first 20% of each chronological trajectory.

Selected configurations:

- [Synthetic hyperparameters](results/gates/selected_synthetic_hyperparameters.json)
- [Real-data hyperparameters](results/gates/selected_real_hyperparameters.json)

The saved configurations can be reused without repeating the hyperparameter search.

### 2.6 Synthetic Evaluation

```bash
python -m experiments.evaluate_tuned_gates --mode synthetic
```

The original tuned evaluation compares uniform weighting, Hedge, fixed-share, and residual gating across seven synthetic settings using seeds 685–687 and a forgetting factor of 0.99.

Results:

- [Per-run results](results/gates/tuned_synthetic_results.csv)
- [Aggregate results](results/gates/tuned_synthetic_summary.csv)

Prediction archives:

```text
outputs/tuned_gates/synthetic/<setting>/seed_<seed>/predictions.npz
```

For forgetting-factor selection and independent synthetic confirmation using fresh seeds, refer to the integrated evaluation documentation.

### 2.7 Real-Data Development Evaluation

```bash
python -m experiments.evaluate_tuned_gates --mode real --development-only
```

Development-only verification:

```bash
python -m experiments.evaluate_tuned_gates --mode real --development-only --max-steps 100
```

| Dataset | Development Split Index | Forgetting Factor |
|---|---:|---:|
| ETTh1 | 3484 | 0.98 |
| Sunspots | 666 | 0.995 |

The development evaluation uses initialization seeds 685, 686, and 687.

Outputs are stored in:

```text
outputs/tuned_gates/real_development/
```

These runs are restricted to the development prefix and are not used as final held-out results.

### 2.8 Saved Predictions

The prediction archives contain standardized and raw predictions, mixture weights, prediction losses, target indices, observation masks, scoring masks, and normalization statistics.

Evaluation metrics should be computed using the stored scoring masks.

## 3. Integrated Evaluation

See the [evaluation documentation](results/evaluation/README.md) for detailed reproduction instructions.

### 3.1 RLS Baseline and Evaluation Protocol

<!-- Kurt: Add RLS implementation and evaluation protocol here. -->

### 3.2 Final Real-Data Evaluation

The final joint evaluation is implemented in `experiments/evaluation/joint_real.py`.

Results and prediction archives are stored in:

```text
results/evaluation/joint-real/
```

<!-- Kurt: Add final joint evaluation commands here. -->

### 3.3 Forgetting-Factor Selection and Synthetic Confirmation

Forgetting factors are selected using development seeds 685–687 and evaluated on fresh seeds 688–690.

Results are stored in:

```text
results/evaluation/synthetic-lambda/
```

<!-- Kurt: Add reproduction commands here. -->

### 3.4 Sensitivity Analysis and Non-AR Experts

<!-- Kurt: Add sensitivity and non-AR expert experiments here. -->

### 3.5 Reproducing Tables and Figures

```bash
OUT="$(mktemp -d)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -m experiments.evaluation.score --repo . --output "$OUT"
python -m experiments.evaluation.overview "$OUT"
```

<!-- Kurt: Add remaining evaluation and visualization commands here. -->

## 4. Experimental Outputs

| Directory | Contents |
|---|---|
| `data/generated/` | Synthetic datasets |
| `outputs/experts_fpe/` | Expert forecasts and FPE predictions |
| `outputs/tuned_gates/` | Gate prediction archives |
| `results/gates/` | Ablations, hyperparameter configurations, and gate evaluation |
| `results/evaluation/` | Integrated evaluation results and figures |
| `results/evaluation/joint-real/` | Final real-data evaluation |
| `results/evaluation/synthetic-lambda/` | Forgetting-factor selection and fresh synthetic confirmation |

## 5. Tests

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

Gate-specific tests:

```bash
python -m unittest discover -s tests -p "test_backbone.py" -v
python -m unittest discover -s tests -p "test_gate.py" -v
python -m unittest discover -s tests -p "test_warmup.py" -v
python -m unittest discover -s tests -p "test_ablations.py" -v
```
