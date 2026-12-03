# Online mixture of autoregressive experts

ECE 685D Project 1: Online Mixture of Autoregressive Experts — Learning to Gate Levinson–Durbin Predictors. Jenny implements data, AR experts and FPE; Tasnuba implements Algorithm 1, Hedge, learned gates and gate ablations; Kurt handles RLS, shared evaluation, real-data integration, L/lambda/K sweeps and non-AR experiments. The directions PDF is authoritative. The report uses the supplied ICLR 2024 LaTeX template and its nine-page main-text limit.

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
| `gates/evaluation.py` | `evaluate_saved_forecasts`: main interface for Kurt's comparisons using Jenny's cached forecasts. |
| `experiments/backbone_example.py` | Standalone Algorithm 1 integration example. |
| `experiments/residual_gate_example.py` | Live expert-bank comparison of Hedge, Algorithm 1, residual, frozen residual, FPE and individual AR experts. |
| `tests/test_backbone.py` | 12 backbone tests. |
| `tests/test_gate.py` | 17 feature, architecture and online-training tests. |
| `tests/test_warmup.py` | 12 causal warm-up tests. |
| `results/gates/synthetic_results.csv` | Preliminary results from 21 synthetic runs; not final tuned results. |

| `gates/ablation_features.py` | Five configurable feature sets. |
| `gates/ablation_gate.py` | Online wrapper for residual, plain and sparse gates. |
| `gates/learnable_backbone.py` | Online differentiable eta/alpha with one-step truncated gradients. |
| `gates/plain_mlp.py` | MLP gate without backbone inputs or residual logits. |
| `gates/sparse_gate.py` | Top-k masked softmax residual gate. |
| `experiments/gate_ablations.py` | Shared-cache synthetic ablation runner. |
| `experiments/tune_gates.py` | Sequential backbone and residual optimizer tuning. |
| `experiments/evaluate_tuned_gates.py` | Locked-parameter evaluation and prediction export. |
| `tests/test_ablations.py` | 11 additional gate tests. |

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
    warmup_values=values[:5 * config.max_order],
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

Reuse `load_real(name)` from `data.real` and the configuration in the corresponding `summary.json`. Saved forecasts are under `outputs/experts_fpe/real/<name>/forecasts.npz`.

For tuning, `experiments.tune_gates` restricts processing to target indices strictly before the split. `evaluation_start` alone restricts scoring, not training. During final evaluation the gate is replayed from warm-up through the tuning prefix and continues causal updates on held-out targets with locked hyperparameters. Incomplete targets are excluded from scoring and gate updates; the expert bank uses its existing forward-filled inputs.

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

Residual feature comparisons retain centered backbone logits. Recent observations and stabilized centered log determinants are separate additions to the window+EWMA features, using only pre-target information. The plain MLP excludes backbone features and logits. The learnable backbone uses positive eta (softplus), alpha in (0,1) (sigmoid), Adam at 0.001 and gradient clipping at 1; it differentiates through one transition, not the full history. Sparse gating masks all but the top-k logits before softmax. Only k=3 was evaluated in the main sparse comparison.

Run from the repository root after generating Jenny's cached expert forecasts (see Reproduce below):

```bash
python -m unittest discover -s tests -v
python -m experiments.gate_ablations --max-steps 200
python -m experiments.gate_ablations --all
python -m experiments.tune_gates --mode real
python -m experiments.tune_gates --mode synthetic
python -m experiments.evaluate_tuned_gates --mode synthetic --max-steps 200
python -m experiments.evaluate_tuned_gates --mode synthetic
```

Tuning first selects Hedge and positive-share fixed-share separately from 25 combinations, then selects the residual optimizer from 12 combinations using the best positive-share backbone. Synthetic selection uses seed 685 separately for each setting; all three seeds were previously examined, so these are development comparisons, not independent tests. Real tuning uses only the first 20% of each stream. Selected settings are saved in the JSON files listed above. Do not retune after inspecting held-out results.

| Real dataset | Fixed-share eta | alpha | Residual lr | weight decay |
| --- | ---: | ---: | ---: | ---: |
| ETTh1 | .05 | .05 | .001 | .3 |
| Sunspots | .3 | .001 | .001 | 0 |

### Locked evaluation handoff

The real holdouts have already been evaluated with gate initialization 685. To reproduce their metrics and loss plots from the archived predictions, follow the [shared evaluation instructions](results/evaluation/README.md).

The runner exports `outputs/tuned_gates/<mode>/<dataset>/predictions.npz` and `results/gates/tuned_<mode>_results.csv`. The NPZ includes target indices, masks, targets, normalization, and `<model>_predictions_standardized`, `<model>_predictions_raw`, `<model>_weights`, `<model>_losses_standardized`, `<model>_losses_raw` for `uniform`, `hedge`, `fixed_share`, `residual`. Predictions have shape (T,n), weights (T,L), losses (T,). Use the scoring mask for every metric. The older `evaluate_saved_forecasts` interface above remains available for frozen-residual/FPE checks. The shared evaluation scores RLS and the three hindsight comparators, and includes a separate non-AR expert experiment.

### Gate results and verification

At the gate handoff, 95 repository unit tests passed (including 11 new ablation tests). Completed 357 synthetic ablation runs, 74 real-prefix tuning runs, 259 synthetic tuning runs and 84 locked synthetic evaluation runs. Default-setting ablations are not tuned comparisons.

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

Residual wins against tuned fixed-share in 19/21 streams and has the lowest mean among these four gates in 6/7 settings. Gains are small; significance is not established. Hedge has the lowest mean in stationary n=1. ETTh1 expert stale/fallback diagnostics must be considered in interpreting results. The [integrated evaluation and figures](results/evaluation/README.md) cover all synthetic streams and both real holdouts.

Regenerate the locked synthetic summary table without refitting:

```bash
python - <<'PYCODE'
import csv
from collections import defaultdict
import numpy as np
with open("results/gates/tuned_synthetic_results.csv") as f:
    rows = list(csv.DictReader(f))
groups = defaultdict(list)
for r in rows:
    groups[(r["dataset"].rsplit("/", 1)[0], r["model"])].append(float(r["mse_standardized"]))
with open("results/gates/tuned_synthetic_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "model", "mean_mse", "std_mse", "num_seeds"])
    for (setting, model), v in sorted(groups.items()):
        w.writerow([setting, model, np.mean(v), np.std(v, ddof=1), len(v)])
PYCODE
```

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

For each real series, select lambda from the same three-value grid using only first-20% prequential standardized FPE loss; write frozen_protocol.json before the full pass. L=8 stays fixed. The remaining 80% is evaluated once with ongoing causal updates. Held-out metrics are separate from descriptive full-stream metrics. The expert forecasts and FPE choices are deterministic for the frozen real streams. The learned residual can change across gate initializations.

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
