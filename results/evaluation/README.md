# Evaluation of the online AR mixture

The learned residual gate reduced standardized mean squared error relative to tuned fixed-share on 19 of 21 synthetic streams and on ETTh1. Uniform averaging performed best on monthly sunspots. Nine methods share the same expert forecasts and scored targets in each comparison. [Overview figure](gate-comparison.png) · [Per-setting results](gate-comparison.csv)

## Results

- **Synthetic streams.** Across the seven settings, reductions in mean squared error relative to fixed-share ranged from 0.007% to 0.197%. Among the six online methods, RLS had the lowest mean error on stationary scalar AR(4) and in all three multichannel settings. The residual had the lowest mean in the other three scalar settings. Each setting uses seeds 685, 686 and 687. Tuning used seed 685, and all three streams had already been examined during development. [All method means and sample standard deviations](group_metrics.csv) · [Per-seed metrics](run_metrics.csv)
- **ETTh1.** On 13,936 held-out hourly targets, the residual scored **8.41041**, fixed-share **8.50793**, RLS **8.70852** and FPE **9.83540**. The residual’s 1.15% reduction versus fixed-share gave it the lowest error among the six online methods. FPE retained its previous order on 8,215 targets when its guard excluded every candidate. [ETTh1 loss curves](per_run/real/etth1/losses.png)
- **Monthly sunspots.** On 2,667 observed held-out months, uniform averaging scored **0.36762**, fixed-share **0.36946**, RLS **0.37008** and the residual **0.37015**. Adding the residual increased error by 0.19% relative to fixed-share. [Monthly sunspot loss curves](per_run/real/sunspots/losses.png)
- **Switching and drift.** In 80 of 138 switches per gate, the generating AR order received the largest weight for at least 20 consecutive steps before the next switch. Among the switches where each gate met that criterion, the median time to the start of the streak was 170.5 steps for the residual and 180 for fixed-share. The dashed line in the weight plots marks the generating order. The separate drifting AR(1) figure shows a single expert’s coefficient estimate through the jump at index 5,000. [Example weight trajectory](gate-diagnostics/switching/n3/T500/seed_685/weights.png) · [All switch outcomes](gate-diagnostics/post_switch_tracking.csv) · [Drifting coefficient](gate-diagnostics/drifting-ar1.png)
- **Focused ablations.** On three-channel switching streams with 500-step regimes, increasing the AR expert count from 4 to 8 to 12 yielded mean raw vector MSEs of 4.2072, 4.0852 and 3.9722 on matched targets. At eight experts, changing the history from five steps to three or ten changed mean raw MSE by less than 0.001. In a separate comparison, adding a ninth expert using exponential smoothing with factor 0.2 reduced the residual’s mean standardized MSE from 1.43154 to 1.42560 across the same three seeds. [Expert count, forgetting factor and history](sensitivity/sensitivity_summary.csv) · [Non-AR comparison](non-ar/non_ar_summary.csv) · [Gate architecture ablations](../gates/ablation_by_setting.csv)

## What the metrics measure

The main experiment uses AR orders 1 through 8, a 40-observation warm-up, and a five-step gate error history. MSE averages the squared Euclidean forecast error over scored target times, summing errors across standardized channels. Compare methods within each dataset. The per-stream plots show one-step losses for the two gates and exponentially weighted losses for all nine methods, with decay 0.99. The results also include raw-unit vector MSE and cumulative standardized regrets relative to the best fixed AR expert, the segment oracle and the per-step oracle. All three references choose experts in hindsight. Segments follow the synthetic regimes or consecutive 500-target blocks in the real holdout. [Per-stream verification against the runner summaries](verification.csv)

### Real-data initialization and the single-pass holdout

ETTh1 and SILSO each have one fixed historical series. The real runner tuned on the first 20% and saved predictions on the remaining 80% with one learned-gate initialization, seed 685. The gate predicts each target before updating with that observation. Recomputing errors from those saved predictions gives the same one run. The real-data rows therefore report a single score and leave sample standard deviation blank. [Locked real results](../gates/tuned_real_results.csv)

The assignment asks for at least three seeds and one pass over each real holdout. Independent initializations measure how sensitive the learned residual is to its starting weights. A prospective run can satisfy both conditions by fixing the seeds and settings in advance and advancing three gates together, predicting with every gate before revealing each target. These held-out streams have already been processed and their scores reviewed. Record the seed limitation and confirm the course’s policy before considering a retrospective replay. Deterministic comparators such as uniform averaging, fixed-share and RLS give the same predictions for this fixed expert bank.

## Reproduce the tables and figures

The checkout includes the prediction-time gate archives for all 23 streams and the per-step losses for each method in the matching `per_run/` directory. To rebuild the tables and loss plots directly from these archives, run `python -m experiments.evaluation.score --repo . --output "$(mktemp -d)"` from the root. [Exact synthetic runner summary for the saved predictions](reproduced_synthetic_gates.csv)

Run from the repository root with Python and the dependencies in `requirements.txt` installed in the active environment. The commands build a fresh synthetic run and score the archived real predictions. `RUN` holds the new synthetic exports, and `OUT` holds the reproduced metrics, figures and per-step losses.

```sh
REPO="$(pwd -P)"
RUN="$(mktemp -d)"
OUT="$RUN/evaluation"
export PYTHONPATH="$REPO" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mkdir -p "$RUN/outputs" "$RUN/results/gates" "$OUT"
ln -s "$REPO/data" "$RUN/data"
ln -s "$REPO/outputs/experts_fpe" "$RUN/outputs/experts_fpe"
cp "$REPO/results/gates/selected_synthetic_hyperparameters.json" "$RUN/results/gates/"
(cd "$RUN" && python -m experiments.evaluate_tuned_gates --mode synthetic)

python -m experiments.evaluation.score --repo . --synthetic-run "$RUN" --output "$OUT"
python -m experiments.evaluation.overview "$OUT"
python -m experiments.evaluation.gate_diagnostics --repo . --synthetic-gates "$RUN/outputs/tuned_gates/synthetic" --output "$OUT/gate-diagnostics"
python -m experiments.evaluation.drift_tracking --repo . --output "$OUT/gate-diagnostics"
python -m experiments.evaluation.run_sensitivity --output "$OUT/sensitivity"
python -m experiments.evaluation.run_non_ar --repo . --synthetic-gates "$RUN/outputs/tuned_gates/synthetic" --output "$OUT/non-ar"
python -m unittest discover -s tests -q
```

To reproduce just the two real-data comparisons, use a fresh output directory and run the scorer in real mode.

```sh
OUT="$(mktemp -d)"
python -m experiments.evaluation.score --mode real --repo . --output "$OUT"
```

The reference evaluation used Python 3.12.16, NumPy 2.5.5, PyTorch 2.15.0 and Matplotlib 3.11.2 on CPU. The archived local synthetic results agreed with the tracked gate summary within 0.000024 in standardized vector MSE.
