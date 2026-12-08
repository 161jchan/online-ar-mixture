# Evaluation of the online AR mixture

With the selected forgetting factor, the residual gate beat fixed-share on **17 of 21 fresh synthetic streams**. The residual also had the lowest online error on ETTh1. Uniform averaging performed best on monthly sunspots. The synthetic portion of the overview uses development streams. [Fresh-stream comparison](synthetic-lambda/paired_comparison.png) · [Methodological limitations](#methodological-limitations) · [Overview figure](gate-comparison.png) · [Per-setting results](gate-comparison.csv)

## Results

- **Synthetic development streams.** With λ fixed at 0.99, the residual beat fixed-share on 19 of 21 streams. Across the seven settings, reductions in mean squared error relative to fixed-share ranged from 0.007% to 0.197%. Among the six online methods, RLS had the lowest mean error on stationary scalar AR(4) and in all three multichannel settings. The residual had the lowest mean in the other three scalar settings. Each setting uses seeds 685, 686 and 687. Tuning used seed 685, and all three streams had already been examined during development. [All method means and sample standard deviations](group_metrics.csv) · [Per-seed metrics](run_metrics.csv)
- **ETTh1.** Across seeds 685, 686 and 687, the residual scored **8.40858 ± 0.00253** on 13,936 held-out hourly targets. Fixed-share scored 8.50793, RLS 8.70852 and FPE 9.83540. The residual had the lowest error of the six online methods for every initialization, improving on fixed-share by 1.17% on average. FPE retained its previous order on 8,215 targets when its guard ruled out every candidate. [Mean ETTh1 loss curves](per_run/real/etth1/mean-losses.png)
- **Monthly sunspots.** Uniform averaging gave the lowest online MSE at 0.36762 across 2,667 observed held-out months. The residual scored **0.37019 ± 0.00022**, compared with 0.36946 for fixed-share and 0.37008 for RLS. It trailed fixed-share on each seed, with 0.20% higher error on average. [Mean sunspot loss curves](per_run/real/sunspots/mean-losses.png)
- **Switching and drift.** In 80 of 138 switches per gate, the generating AR order received the largest weight for at least 20 consecutive steps before the next switch. Among the switches where each gate met that criterion, the median time to the start of the streak was 170.5 steps for the residual and 180 for fixed-share. The dashed line in the weight plots marks the generating order. The separate drifting AR(1) figure shows a single expert’s coefficient estimate through the jump at index 5,000. [Example weight trajectory](gate-diagnostics/switching/n3/T500/seed_685/weights.png) · [All switch outcomes](gate-diagnostics/post_switch_tracking.csv) · [Drifting coefficient](gate-diagnostics/drifting-ar1.png)
- **Focused ablations.** On three-channel switching streams with 500-step regimes, increasing the AR expert count from 4 to 8 to 12 yielded mean raw vector MSEs of 4.2072, 4.0852 and 3.9722 on matched targets. The four-expert bank excludes the true orders 6 and 8. With eight experts, forgetting factors 0.98, 0.99 and 0.995 gave raw MSEs of 4.0233, 4.0852 and 4.4601. At eight experts, changing the history from five steps to three or ten changed mean raw MSE by less than 0.001. In a separate comparison, adding a ninth expert using exponential smoothing with factor 0.2 reduced the residual’s mean standardized MSE from 1.43154 to 1.42560 across the same three seeds. [Expert count, forgetting factor and history](sensitivity/sensitivity_summary.csv) · [Non-AR comparison](non-ar/non_ar_summary.csv) · [Gate architecture ablations](../gates/ablation_by_setting.csv)

## Synthetic forgetting factor

The original runs fixed λ at 0.99. For each setting, we selected λ from {0.98, 0.99, 0.995} by minimizing mean standardized residual MSE on seeds 685–687 while keeping the gate settings fixed. We froze the choices before comparing them with 0.99 on identical streams and initializations (688–690). Mean MSE fell in four settings, rose 1.71% for three channels switching every 2,000 steps, and was unchanged in two settings that selected 0.99. The largest reduction was 4.10% for one channel switching every 500 steps.

[Development grid](synthetic-lambda/development_grid.csv) · [Frozen settings](synthetic-lambda/selection.json) · [Paired results](synthetic-lambda/paired_comparison.csv) · [All methods, mean and sample SD](synthetic-lambda/confirmation_by_method.csv)

## Methodological limitations

- **Synthetic runs.** We knew the setting and varied λ alone. Each seed changes the data and gate initialization together. Some settings share random innovations, so the three paired runs per setting support descriptive comparisons only.
- **Real holdouts.** The team had reviewed seed 685 before the joint restart. Its single pass measures sensitivity to initialization on previously evaluated histories. Performance on new periods remains untested.
- **ETTh1.** The stability guard allowed a fresh AR(8) fit on only 19 of 13,936 scored hours. The FPE denominator 50 − 7p − 1 excludes orders 7 and 8. With no eligible fit, FPE kept its prior order on 58.95% of hours, which limits the interpretation of its error.

## What the metrics measure

The main experiment uses AR orders 1 through 8, a 40-observation warm-up, and a five-step gate error history. MSE averages the squared Euclidean forecast error over scored target times, summing errors across standardized channels. Compare methods within each dataset. The per-stream plots show one-step losses for the two gates and exponentially weighted losses for all nine methods, with decay 0.99. The results also include raw-unit vector MSE and cumulative standardized regrets relative to the best fixed AR expert, the segment oracle and the per-step oracle. All three references choose experts in hindsight. Segments follow the synthetic regimes or consecutive 500-target blocks in the real holdout. [Per-stream verification against the runner summaries](verification.csv)

### How the real-data evaluation was run

The team selected hyperparameters using only the first 20% of each series. We fixed those choices before restarting the models. All three residual gates, the AR bank and RLS started from scratch. The first 40 observations set channel means and standard deviations and initialized the experts and gate histories. The gate and RLS states continued from the development prefix into the scoring period. ETTh1 used all seven hourly channels. The monthly SILSO loader forward-filled missing history using only past data and excluded incomplete targets from scoring.

The joint runner used one chronological loop per series. At each time, it computed all predictions before reading the target and updating any model. Deterministic methods shared their forecasts across seeds. Only the residual network initialization varied. The sample SD summarizes initialization sensitivity on a fixed series. For each 500-step real block the segment oracle selects its best expert in hindsight. The final decayed loss is the terminal value of the running loss with decay 0.99, initialized at zero on the scored interval. The mean plots average the three loss series at matching times.

[Run manifest](joint-real/evaluation_manifest.json) · [Frozen configuration](joint-real/results/gates/selected_real_hyperparameters.json) · [Per-seed gate scores](joint-real/results/gates/tuned_real_results.csv) · [Gate summary](joint-real/results/gates/tuned_real_summary.csv)

The best fixed expert scored 9.51174 on ETTh1 and 0.37008 on sunspots. Mixtures can beat hindsight references restricted to one AR expert in a block because their weighted forecasts can differ from any single prediction. A follow-up experiment could regularize the residual correction toward zero when the experts make nearly identical forecasts and test that rule on a new evaluation period.

## Reproduce the tables and figures

Run from the repository root with the project dependencies installed. The default scorer uses the archived joint run and saved synthetic gate forecasts. The following commands rebuild the 243 method rows, three-seed summaries, regrets, loss plots, overview, and tracking diagnostics from saved predictions.

```sh
OUT="$(mktemp -d)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.evaluation.score --repo . --output "$OUT"
python -m experiments.evaluation.overview "$OUT"
python -m experiments.evaluation.gate_diagnostics --repo . --synthetic-gates outputs/tuned_gates/synthetic --output "$OUT/gate-diagnostics"
python -m experiments.evaluation.drift_tracking --repo . --output "$OUT/gate-diagnostics"
python -m experiments.evaluation.plot_real_forecasts "$OUT"
```

The combined real-data figure used in the report is written to `$OUT/real-forecast-loss.pdf`. The sensitivity and non-AR commands below run additional synthetic fits and write their outputs alongside the tables.

```sh
python -m experiments.evaluation.run_sensitivity --output "$OUT/sensitivity"
python -m experiments.evaluation.run_non_ar --repo . --synthetic-gates outputs/tuned_gates/synthetic --output "$OUT/non-ar"
python -m unittest discover -s tests -q
```

Use `--mode real` for the two real comparisons or `--mode synthetic` for only the 21 synthetic streams. The scorer uses `results/evaluation/joint-real/` for real data by default. The earlier single-seed exports remain available with `--mode real --real-run .` in the original checkout. Each `seed_<seed>/losses.npz` contains aligned raw, standardized and decayed losses and the method order. In both comparison figures, squares show the percentage reduction in mean MSE and circles show individual seeds. Positive values favor the residual gate in the overview and the selected λ in the tuning comparison. The two overview panels use different horizontal scales.

### Reproduce synthetic selection and confirmation

Run these commands from the repository root. They generate fresh synthetic streams from the recorded seeds and leave all real-data results untouched.

```sh
RUN="$(mktemp -d)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.evaluation.tune_synthetic_lambda --output "$RUN/synthetic-lambda" --workers 3
python -m experiments.evaluation.plot_synthetic_lambda "$RUN/synthetic-lambda"
```

To inspect the choices before generating any fresh streams, run the first Python command with `--stage select`, then repeat it with `--stage confirm` using the same directory. The plotting command reads the saved tables.

### Verify the joint runner on development data

These commands use the original data caches, validate their hashes, and stop before the holdout.

```sh
CHECK="$(mktemp -d)"
python -m experiments.evaluation.joint_real --development-only --output "$CHECK/run"
python -m experiments.evaluation.score --repo . --mode real_development --real-run "$CHECK/run" --output "$CHECK/metrics"
python -m experiments.evaluation.overview "$CHECK/metrics"
```

The registered joint run used the same module with `--confirm-heldout` in place of `--development-only` and a new destination. The archived scores and plots above can be regenerated without another holdout pass. Each run records its status, source hashes and target counts. The new directory also contains the exact expert and RLS forecasts for all subsequent scoring.

### Rebuild the original synthetic development forecasts

The synthetic gate run uses Jenny’s fixed synthetic observations and corresponding AR forecasts. Each of the seven settings uses its locked selection from seed 685. This command sequence isolates new predictions from the archived results.

```sh
REPO="$(pwd -P)"
RUN="$(mktemp -d)"
export PYTHONPATH="$REPO" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$RUN/outputs" "$RUN/results/gates"
ln -s "$REPO/data" "$RUN/data"
ln -s "$REPO/outputs/experts_fpe" "$RUN/outputs/experts_fpe"
cp "$REPO/results/gates/selected_synthetic_hyperparameters.json" "$RUN/results/gates/"
(cd "$RUN" && python -m experiments.evaluate_tuned_gates --mode synthetic)
python -m experiments.evaluation.score --repo . --synthetic-run "$RUN" --output "$RUN/evaluation"
python -m experiments.evaluation.overview "$RUN/evaluation"
```

The evaluation used Python 3.12.16, NumPy 2.5.5, PyTorch 2.15.0 and Matplotlib 3.11.2 on CPU. [Synthetic runner summary](reproduced_synthetic_gates.csv)
