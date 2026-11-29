# Online mixture of autoregressive experts

ECE 685D Project 1: Online Mixture of Autoregressive Experts — Learning to Gate Levinson–Durbin Predictors. Jenny implements data, AR experts and FPE; Tasnuba implements Algorithm 1, Hedge and the online residual MLP gate; Kurt handles RLS, comparisons and ablations. The directions PDF is authoritative. The report uses the supplied ICLR 2024 LaTeX template and its nine-page main-text limit.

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
└── evaluation.py
experiments/
├── backbone_example.py
└── residual_gate_example.py
tests/
├── test_backbone.py
├── test_gate.py
└── test_warmup.py
results/
└── gates/
    └── synthetic_results.csv
```

| File | Purpose |
| --- | --- |
| `gates/backbone.py` | `FixedShareBackbone`: Algorithm 1; set `alpha=0` for Hedge. |
| `gates/features.py` | `GateFeatures`: historical log-centered expert errors, two EWMAs and centered backbone log-weights. |
| `gates/residual_mlp.py` | `ResidualMLP`: two-layer ReLU network with zero-initialized output layer; adds learned corrections to backbone logits. |
| `gates/online_gate.py` | `OnlineResidualGate`: combines the backbone, features and MLP; performs one AdamW update per observed target. Set `train_residual=False` for frozen residual verification. |
| `gates/warmup.py` | `prefix_forecast` and `build_warmup_errors`: causal historical errors from warm-up prefixes. |
| `gates/evaluation.py` | `evaluate_saved_forecasts`: main interface for Kurt's comparisons using Jenny's cached forecasts. |
| `experiments/backbone_example.py` | Standalone Algorithm 1 integration example. |
| `experiments/residual_gate_example.py` | Live expert-bank comparison of Hedge, Algorithm 1, residual, frozen residual, FPE and individual AR experts. |
| `tests/test_backbone.py` | 12 backbone tests. |
| `tests/test_gate.py` | 17 feature, architecture and online-training tests. |
| `tests/test_warmup.py` | 12 causal warm-up tests. |
| `results/gates/synthetic_results.csv` | Preliminary results from 21 synthetic runs; not final tuned results. |

### Architecture and online update

For expert errors $e_t(i)=\|y_t-\hat y_t^{(i)}\|_2^2$, Algorithm 1 uses normalized exponential weighting followed by uniform sharing. Hedge is the special case `alpha=0`.

The residual gate computes `softmax(center(log(w)) + MLP(u))`, where `u` contains the previous K log-centered error vectors, log-centered EWMAs of squared errors (beta=.90,.99), and centered backbone logits. The default feature dimension is `(K+3)*L=64`.

At each step, predict before observing the target, cache the features, logits and expert forecasts, observe the target, update the backbone, take one AdamW step using the cached pre-target inputs, then update the error history. Expert forecasts and backbone logits are detached. The final MLP layer starts at zero, so the initial gate matches Algorithm 1. A frozen residual matches Algorithm 1 throughout up to floating-point tolerance.

The first 5L observations initialize the expert bank and gate history. Warm-up predictions use only available prefixes, with historical residuals expressed using the final warm-up scale. No backbone or MLP training occurs during warm-up. This prefix-based initialization is an implementation convention.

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
| seed | 685 |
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
config = ExpertConfig(max_order=8, forgetting_factor=.99)
with np.load(f"data/generated/{dataset}/observations.npz") as data:
    values = data["observations_raw"]

result = evaluate_saved_forecasts(
    forecast_path=f"outputs/experts_fpe/synthetic/{dataset}/forecasts.npz",
    warmup_values=values[:config.warmup_length],
    config=config,
    K=5, eta=.1, alpha=.01, hidden_dim=64,
    lr=.001, weight_decay=.1, seed=685,
    update_on_imputed=False,
)

print(result["mse_standardized"])
print(result["mse_raw"])
```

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
regret_best_fixed = residual.sum() - best_fixed_loss
per_step_oracle = expert.min(axis=1)
regret_per_step_oracle = (residual - per_step_oracle).sum()
improvement_pct = 100 * (backbone.mean() - residual.mean()) / backbone.mean()
```

Use original target indices for regime/segment boundaries. Compare methods on identical masks and units. Losses sum squared errors across channels (not divided by n).

### Real-data evaluation protocol

| Dataset | Channels | Forgetting factor | Split index | Held-out scored targets |
| --- | ---: | ---: | ---: | ---: |
| Sunspots | 1 | .995 | 666 | 2667 |
| ETTh1 | 7 | .98 | 3484 | 13936 |

Reuse `load_real(name)` from `experiments.experts_fpe` and the configuration in the corresponding `summary.json`. Saved forecasts are under `outputs/experts_fpe/real/<name>/forecasts.npz`.

For tuning, physically restrict cached time-indexed arrays to `target_indices < split_index`, retaining normalization arrays unchanged. **Do not use `evaluation_start` alone for tuning:** it restricts scoring, not processing or training. After selecting and recording hyperparameters using only the first 20%, use the following for the final prequential evaluation:

```python
# Run only after gate hyperparameters are frozen.
import json
from pathlib import Path
from experiments.experts_fpe import load_real

name = "etth1"  # or "sunspots"
directory = Path(f"outputs/experts_fpe/real/{name}")
summary = json.loads((directory / "summary.json").read_text())
config = ExpertConfig(**summary["configuration"])
values, timestamps, observed, metadata = load_real(name)

# frozen_gate_kwargs: dictionary of selected gate hyperparameters
result = evaluate_saved_forecasts(
    forecast_path=directory / "forecasts.npz",
    warmup_values=values[:config.warmup_length],
    config=config,
    evaluation_start=summary["split_index"],
    **frozen_gate_kwargs,
)
assert result["scored_observations"] == summary["heldout_scored_observations"]
```

The gate continues causal online updates during held-out evaluation; hyperparameters must remain fixed. Incomplete targets are excluded from scoring. By default, gate updates are skipped on imputed targets (`update_on_imputed=False`); agree on this policy before final evaluation. Jenny's expert bank still uses its existing forward-filled inputs.

### Ablation guide

| Experiment | How to configure / status |
| --- | --- |
| Hedge | Returned as `hedge` automatically. |
| Algorithm 1 | Returned as `backbone` automatically. |
| Residual MLP | Returned as `residual` automatically. |
| Frozen residual | Returned as `frozen` automatically. |
| K, eta, alpha, lr, weight decay, hidden width | Change arguments to `evaluate_saved_forecasts`. |
| L=4/8/12 or different forgetting factors | Pass matching `ExpertConfig` and regenerate matching cached expert forecasts where absent; use common scored indices for comparisons. |
| Feature subsets, recent observations, log-det covariance | Additional implementation required in feature preparation and gate integration. |
| Plain MLP without backbone | Additional implementation required. |
| Learnable eta/alpha | Additional implementation required. |
| Top-k sparse gating | Additional implementation required. |
| RLS / non-AR expert | Separate baseline or expert integration required. |

### Verification and preliminary results

- 41 gate unit tests passed (12 backbone, 17 gate, 12 warm-up); separate missing-target checks also passed.
- All 21 synthetic integration runs completed. Residual MLP improved over Algorithm 1 in 20/21 runs with preliminary settings.
- Saved scalar and multichannel stationary forecasts reproduced the live-stream results.
- Real-data normalization, target and mask alignment passed for Sunspots and ETTh1.
- Real gate training was verified on the first 20% only.

| Method | Stationary n=1, seed 685 | Stationary n=3, seed 685 | Sunspots first 20% | ETTh1 first 20% |
| --- | ---: | ---: | ---: | ---: |
| Best fixed AR | .866374 | 1.260556 | .436626 | 5.175487 |
| FPE | .882741 | 1.280336 | .444074 | 5.562682 |
| Hedge | .867382 | 1.260935 | .440760 | 5.182211 |
| Algorithm 1 | .872081 | 1.269538 | .441530 | 5.069998 |
| Residual MLP | .869059 | 1.258478 | .441693 | 4.950408 |
| Frozen residual | .872081 | 1.269538 | .441530 | 5.069998 |

All values are standardized mean squared Euclidean losses. These are preliminary checks, not final tuned comparisons or evidence of statistical significance. The final real-data held-out gate evaluation, additional ablations, and combined repository regression test after the latest changes remain pending.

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

Downloads occur only when a cache is absent. Cache hits verify SHA-256 and use no network. Existing run summaries skip completed experiments. To independently recompute into a separate destination, append --output outputs/reproduction to the synthetic, real, aggregate and plots commands. A reproduction is an audit of frozen settings, not a new opportunity to tune held-out data.

The plots command reads saved forecasts and redraws every new PDF without refitting or examining real targets to choose settings. It creates expert_fpe.pdf for all 23 main streams; stationary coefficient_paths.pdf, coefficients_by_order.pdf, covariance_paths.pdf and covariance_by_order.pdf for n=1,3 and all three seeds; and comparisons.pdf. Coefficient figures compare raw-unit estimates with generating coefficients. Covariance entries and trace(Sigma)/n summaries are labeled. Temporal SD describes fluctuations, not confidence intervals.

Original data-overview figures: python -m experiments.generate_synthetic (recreates the original seeded datasets). Original scalar diagnostics: python -m experiments.stationary (now reads saved observations). These reproduce all PDFs under outputs/synthetic_data and outputs/stationary, respectively.

## Teammate contract

~~~python
from experts import ExpertConfig, OnlineARExperts
bank = OnlineARExperts(ExpertConfig()).initialize(values[:40])
forecasts_z = bank.predict()               # (L,n), before target arrives
before = bank.snapshot()                  # copied pre-target state
target_z = bank.standardize(values[40])    # score saved forecasts
bank.update(values[40])                   # refit for the next target
~~~

Inputs are raw observations (M,n); initialization consumes exactly 5L rows. Warm-up per-channel mean and population SD are frozen; constant channels use scale 1. No generating coefficients enter the forecasting loop. Legacy scalar coefficients/covariances retain their old shapes; explicitly named coefficient arrays use (order,lag,output,input).

forecasts.npz contains pre-target expert forecasts (time,L,n), error covariances (time,L,n,n), targets, FPE forecasts/orders/log-scores/fallback flags, fresh/stale diagnostics, observed/scoring masks, target indices and normalization. Raw and standardized fields are named explicitly. Coefficient paths are saved every 10 targets (n<=3), or 25 (ETT), with their own target indices; covariances/forecasts are saved every target. Load with numpy.load(...), without pickle. Loss is squared Euclidean error summed across channels; divide by n for per-channel MSE. Gate/comparison owners should use standardized forecasts/targets consistently.

For x=mu+D z, A_raw[k]=D A_z[k] D^-1, Sigma_raw=D Sigma_z D, and the raw intercept is mu-sum(A_raw[k])mu. Thus multichannel standardized coefficients cannot be compared directly with raw generating matrices.

## Recursion and verification

Use R[k]=E[z_t z_(t-k)^T] and newest-first lag vectors. In the dense check, block T[i,j] is R[j-i] for j>=i and R[i-j]^T otherwise; solve A T=[R[1] ... R[p]] independently with numpy.linalg.solve.

At order p, the forward/backward recursion uses preceding coefficients A,B and error covariances F,G:

- Delta=R[p]-sum_j A[j] R[p-j], for j=1..p-1.
- Kf=Delta G^-1; Kb=Delta^T F^-1.
- Anew[j]=A[j]-Kf B[p-j]; Bnew[j]=B[j]-Kb A[p-j]; append Kf,Kb.
- Fnew=F-Kf Delta^T; Gnew=G-Kb Delta.

All updates use unchanged preceding-order arrays. This is one O(L^2 n^3) order recursion, not repeated block fitting. Regularize only a working copy: R[0]+=epsilon*trace(R[0])/n I, epsilon=1e-6. Both updated covariances must be positive definite above 1e-12; the largest singular value of Cholesky-whitened Delta must be below 1-1e-10. Whitening gives the assignment's normalized singular values; raw Kf norm may exceed one. A failed order and every higher order retain their previous estimates, with stale counters. Never-successful orders start at zero coefficients and identity covariance.

Tests obtain deterministic population covariances from an independent companion Lyapunov equation, check scalar reduction, nonsymmetric lag covariances, cross-channel lag orientation, seven channels, valid raw reflections above one, failure retention, copied snapshots and causality. Every fresh order at every main-run pre-target state is also checked against the independent dense solve.

Inspected derivation: [Scherrer and Funovits, RLDM technical notes, Durbin-Levinson-Whittle section](https://berndfunovits.com/RLDM/articles/b_RLDM_technicaldetails.html). Also inspected: [Barnett/Seth MVGC solver documentation](https://users.sussex.ac.uk/~lionelb/MVGC/html/autocov_to_var.html). Original Whittle (1963) and Akaike (1969) full texts were inaccessible in this session; Wiggins-Robinson (1965) was not accessed. FPE follows the assignment's explicit formula. **Human multichannel derivation/code review remains PENDING.**

## FPE and experimental protocol

FPE(p)=det(Sigma_p)*((Neff+p*n+1)/(Neff-p*n-1))^n, Neff=1/(1-lambda). Evaluate in log space. Exclude stale, asymmetric, nonfinite, non-PD covariances and nonpositive denominators (including roundoff-zero). Ties choose the smallest order. If all are excluded, retain the previous selected order (initially 1), flag fallback, and forecast with its retained coefficients.

All 21 existing 10,000-row synthetic datasets are reused, seeds 685,686,687; main L=8, lambda=.99 was fixed in advance. L=4,8,12 and lambda=.98,.99,.995 are compared on stationary and T=500 data for n=1,3. L and lambda vary separately; no gate ablations in the expert-only experiments. Each L uses its required 5L warm-up. Comparisons use common targets 60..9999 and raw loss, with sample SD across three seeds; aggregate removes the short earlier prefix by deterministic replay. Main metrics retain the assignment's full post-warm-up interval.

For each real series, select lambda from the same three-value grid using only first-20% prequential standardized FPE loss; write frozen_protocol.json before the full pass. L=8 stays fixed. The remaining 80% is evaluated once with ongoing causal updates. Held-out metrics are separate from descriptive full-stream metrics. Experts/FPE are deterministic, so real-stream repetitions under different gate seeds would be identical.

ETTh1: [ETDataset, Zhou et al., Informer (AAAI 2021)](https://github.com/zhouhaoyi/ETDataset), all seven numeric columns in source order; date is excluded from model inputs. Hourly timestamps are timezone-naive source labels. Sunspots: [WDC-SILSO, Royal Observatory of Belgium, Brussels](https://www.sidc.be/SILSO/datafiles), monthly V2.0 column 4, [DOI](https://doi.org/10.24414/qnza-ac80), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Monthly timestamps label the first of the month. These are frozen historical vintages, not an as-published historical-vintage backtest.

Both loaders reject duplicate/out-of-order timestamps, insert missing grid rows, and forward-fill each channel; leading missing cells use zero. Incomplete targets are excluded from losses. SILSO -1 is missing. Its documented future-interpolated February 1824 is also masked and past-filled. Cached source bytes remain unmodified; manifests record URLs, retrieval times, version/credit and hashes.

## Observed results

All 43 correctness checks passed. At L=8 and lambda=.99, stationary FPE raw loss was 1.04270 +/- 0.01826 for n=1 and 3.34593 +/- 0.13200 for n=3 (three-seed mean +/- sample SD; vector loss sums channels). Population tests recover exact coefficients and the AR(4) covariance plateau; finite-stream estimates fluctuate under fixed forgetting, and additional orders can lower fitted covariance while worsening prediction.

Held-out standardized FPE loss was 9.83540 on ETTh1 (lambda=.98, n=7) and .37224 on sunspots (lambda=.995, n=1). ETTh1 used the explicitly flagged FPE fallback on 8,215 of 13,936 held-out targets; sunspots used it on none of 2,667 observed held-out targets. These ETTh1 results include retained fits and must be interpreted with the guard/stale diagnostics. Human multichannel review remains pending.

## Files

- data/synthetic.py: Original seeded generators; observations and truth are separate.
- data/real.py: Causal parsing, cached downloads and source verification.
- experts/scalar.py: Scalar Levinson-Durbin and independent direct solve.
- experts/multichannel.py: Forward/backward Whittle recursion and block direct solve.
- experts/online.py: Causal normalized scalar/vector expert bank and copied handoff.
- experts/fpe.py: Guarded log-FPE order selection with explicit fallback.
- experiments/experts_fpe.py: Saved-data runs, tuning freeze, verification and PDF figures.
- experiments/stationary.py: Original scalar diagnostics, reading saved data.
- experiments/generate_synthetic.py: Original synthetic datasets/data-overview figures.
- experiments/gate_example.py: Forecast/score/update hooks for Tasnuba.
- tests/test_pipeline.py and tests/test_synthetic.py: Original scalar/data checks.
- tests/test_multichannel.py: Independent population, matrix and online checks.
- tests/test_fpe_real.py: FPE boundaries, missing cells, timestamp/cache checks.
- tests/test_experiments.py: Saved handoff causality and FPE alignment.
- outputs/experts_fpe: Main forecasts, variant summaries, PDFs, aggregate and verification.
