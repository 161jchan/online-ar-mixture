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

To rebuild the report tables and evaluation figures, start with [Section 3.5](#35-reproducing-tables-and-figures). The repository includes the original data caches and forecast archives needed for those commands. The reference CPU environment used Python 3.12.16, NumPy 2.5.5, PyTorch 2.15.0 and Matplotlib 3.11.2. See the [evaluation archive](results/evaluation/README.md) for results and the commands to rerun the original synthetic gate forecasts.

### 3.1 RLS Baseline and Evaluation Protocol

Recursive least squares (RLS) stacks the AR forecasts using one unconstrained coefficient per expert, shared across channels. Coefficients start at $1/L$, with the inverse covariance initialized to the identity. RLS predicts with those coefficients and updates once per observed channel after the target arrives, with a forgetting factor of 1. The AR experts use a separate forgetting factor $\lambda$. See [the RLS implementation](experiments/evaluate.py).

The main runs use AR orders 1–8 ($L=8$), a $5L=40$ observation warm-up and a $K=5$ gate error history. Channel means and standard deviations come from the warm-up and stay fixed. Standardized MSE is the average over scored targets of the **sum** of squared errors across channels. The scorer excludes warm-up and incomplete target rows. Decayed loss starts at zero on the scored interval and updates as $D_j=0.99D_{j-1}+0.01\ell_j$.

All six online methods use the same targets. Cumulative regret sums each method's loss minus the reference loss over those targets. The best fixed AR expert is selected for the whole scored interval of each run. The segment oracle selects one order per regime, splitting drifting AR(1) at its jump. On real data, segments are consecutive 500-time-step blocks starting at the holdout boundary, with the last partial block included. The step oracle selects the lowest-loss expert at each target. All three reference selections use hindsight.

### 3.2 Final Real-Data Evaluation

The frozen runs use all seven ETTh1 channels and the monthly SILSO series. ETTh1 uses a development prefix of 3,484 hours and $\lambda=0.98$, leaving 13,936 scored hours. Sunspots uses a prefix of 666 months and $\lambda=0.995$, leaving 2,667 scored months after excluding the missing February 1824 target. Missing values in the input history are filled from past observations. The [run manifest](results/evaluation/joint-real/evaluation_manifest.json) records the exact cache hashes and scored counts. The [frozen configuration](results/evaluation/joint-real/results/gates/selected_real_hyperparameters.json) records the gate settings.

The joint runner starts fresh models, carries their state from the first 20% into the final 80%, and makes all three predictions before each target is revealed. Only the residual initialization varies across seeds 685–687. The team had already reviewed seed 685 on these periods. The reported sample SD measures initialization sensitivity on the same histories.

Use Section 3.5 for the published numbers. To verify the runner on the development prefix, use a new directory.

```bash
CHECK="$(mktemp -d)"
python -m experiments.evaluation.joint_real --development-only --output "$CHECK/run"
python -m experiments.evaluation.score --repo . --mode real_development --real-run "$CHECK/run" --output "$CHECK/metrics"
```

To independently rerun the full forecast at the frozen settings, use the committed data caches and a separate destination.

```bash
REAL="$(mktemp -d)"
python -m experiments.evaluation.joint_real --confirm-heldout --output "$REAL/run"
python -m experiments.evaluation.score --repo . --mode real --real-run "$REAL/run" --output "$REAL/metrics"
```

### 3.3 Forgetting-Factor Selection and Synthetic Confirmation

Section 5.2 of the report uses seven development settings, seeds 685–687, fixed $\lambda=0.99$ and 9,960 scored targets per run. For the separate confirmation experiment, choose $\lambda$ per setting from $\{0.98,0.99,0.995\}$ by lowest mean residual MSE on seeds 685–687 with the gate settings fixed. Then compare the selected factor with $0.99$ on matched streams and initializations for seeds 688–690.

```bash
TUNE="$(mktemp -d)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.evaluation.tune_synthetic_lambda --stage select --output "$TUNE/synthetic-lambda"
python -m experiments.evaluation.tune_synthetic_lambda --stage confirm --output "$TUNE/synthetic-lambda"
python -m experiments.evaluation.plot_synthetic_lambda "$TUNE/synthetic-lambda"
```

`selection.json` records the frozen choices. `paired_comparison.csv` gives the paired comparison with $\lambda=0.99$, and `confirmation_by_method.csv` gives the fresh-stream means and sample SDs for all methods. See the [archived confirmation outputs](results/evaluation/synthetic-lambda/).

### 3.4 Sensitivity Analysis and Non-AR Experts

Both experiments use the three-channel switching series with 500-step regimes and seeds 685–687. Start each command from the repository root.

```bash
ABLATIONS="$(mktemp -d)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.evaluation.run_sensitivity --output "$ABLATIONS/sensitivity"
python -m experiments.evaluation.run_non_ar --repo . --synthetic-gates outputs/tuned_gates/synthetic --output "$ABLATIONS/non-ar"
```

- **Sensitivity.** Vary one of $L\in\{4,8,12\}$, $\lambda\in\{0.98,0.99,0.995\}$ or $K\in\{3,5,10\}$ at a time from $(8,0.99,5)$, using the locked gate optimizer and sharing settings. Each expert bank has its own $5L$ warm-up. The comparison uses the same 9,940 targets (indices 60–9,999, zero-based) and reports raw vector MSE plus MSE with a common 40-observation scale. See [the sensitivity summary](results/evaluation/sensitivity/sensitivity_summary.csv).
- **Non-AR expert.** Add a ninth forecast from exponential smoothing with factor 0.2 to the eight AR experts. Compare fixed-share and the residual gate at $\lambda=0.99$ and $K=5$ on the same 9,960 targets as the original runs. The output records each method's paired MSE change and the average weight on the smoothing forecast. See [the non-AR summary](results/evaluation/non-ar/non_ar_summary.csv).

### 3.5 Reproducing Tables and Figures

From the repository root after [installation](#installation), run the following commands. The scorer uses the saved synthetic forecasts and the archived joint real-data run. These commands write to a temporary directory without fitting models or repeating the real-data holdout pass.

```bash
OUT="$(mktemp -d)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

python -m experiments.evaluation.score --repo . --output "$OUT"
python -m experiments.evaluation.overview "$OUT"
python -m experiments.evaluation.gate_diagnostics --repo . --synthetic-gates outputs/tuned_gates/synthetic --output "$OUT/gate-diagnostics"
python -m experiments.evaluation.drift_tracking --repo . --output "$OUT/gate-diagnostics"
python -m experiments.evaluation.plot_real_forecasts "$OUT"
printf 'Evaluation outputs: %s\n' "$OUT"
```

- **Synthetic and real results tables.** `group_metrics.csv` contains the means, sample SDs and the three cumulative regrets. Use the `synthetic` rows for Section 5.2 and the detailed synthetic table, and the `real` rows for Section 5.3. `fixed_share` is Algorithm 1 and `best_fixed` is Best AR. Round directly from the CSV at the final display precision. `run_metrics.csv` has 243 rows (27 dataset/seed runs × 9 methods) and `group_metrics.csv` has 81 rows (9 settings × 9 methods). See [archived per-run results](results/evaluation/run_metrics.csv) and [archived group results](results/evaluation/group_metrics.csv).
- **Real-data loss figure.** `real-forecast-loss.pdf` plots decayed loss for selected methods and the cumulative loss difference between fixed-share and the residual gate. Its shaded range spans the three initializations. The all-method mean loss figures are under `per_run/real/<dataset>/mean-losses.png`.
- **Switching, drift and overview.** `gate-diagnostics/post_switch_tracking.csv` gives per-switch recovery outcomes. Recovery begins with the first of 20 consecutive targets where the generating order has the largest weight before the next switch or the end of the stream. The same folder has the weight trajectories and `drifting-ar1.png`. `gate-comparison.png` summarizes the mean residual impact relative to fixed-share across settings.

Compare the CSVs to the archived copies in `results/evaluation/`. `verification.csv` records differences against the reference tables and runner exports. A different CPU or numerical library build can introduce small floating-point differences when fitting models. The scorer also supports `--mode synthetic` and `--mode real` for rebuilding only one set of tables.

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
