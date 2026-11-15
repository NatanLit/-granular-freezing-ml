# v4 — more data + CV-tuned settings; claims fixed BEFORE test 5 is opened (2026-11-15)

Test 5 = new Sobol sets 3207..3606 × 5 seeds (2000 runs), generated before any v4 modelling. It is opened once, by
`v4/src/eval_test5.py`. The shipped v3 model (`v3/models/v3_models.joblib`) is evaluated on the same runs, so the
comparison is paired and the bootstrap resamples parameter sets.

What changes against v3 (same recipe, same inputs: params + fast theory, no DSMC):
- Train/val grows from 2407 to 5207 sets. Extension = new Sobol sets 3607..5606 × 5 seeds, 10 000 runs.
- Settings were tuned on CV only (`results/cv_tune*.csv`, `best_v4.json`): GRU hidden 64 / batch 128, and boosting f
  with 31 leaves, l2 1.0.
- The source of f was chosen on CV (`results/cv_core.csv`, 5207 sets, grouped folds): the ensemble gives 0.174 pp and
  GRU alone 0.184 pp, so f stays the ensemble.

CV, 5207 sets (`exp4.py core`): ens f 0.174 ± 0.014 pp, T_r 0.131 dex; stacked T_r 0.1225 ± 0.006 dex (after the exact-cache fix, see v4 README). Code check on 400 held-out extension sets (`--dry-run`): f 0.150 pp, stacked T_r 0.097 dex, median speedup 196×.
For reference, v3 CV on 2407 sets gave ens f 0.227 pp and stacked T_r 0.132 dex. The CV sets differ, so the comparison
that counts is the paired one on test 5.

## Claims (test 5, v4 final = stacked vs v3 final = stacked)
1. f MAE of v4 is lower than that of v3. The paired bootstrap 95 % CI of the difference lies entirely below 0.
   Expected value about 0.17–0.19 pp against about 0.21.
2. log10 T_r(3000) MAE of v4 is lower than that of v3. The CI of the difference lies entirely below 0. The expected gain
   is small, about 0.005–0.01 dex, so this claim may fail.
3. Speed does not change: median speedup ≥ 100×.

Reported whatever the outcome: the v4 ML ensemble without the stacker, theory alone, errors by regime, and within ×2.
Decision rule: if claim 1 fails, v3 stays the main result and v4 is reported as a negative result.

## Addendum (written before the curve check on test 5): curves T_t(t), T_r(t), TASK optional item
Model `src/curves_v4.py`: boosting predicts the correction to the theory at 23 output times. Settings were fixed in
advance, with no tuning. CV (5 grouped folds), mean over times: T_r 0.042 dex vs theory 0.716; T_t 0.003 vs 0.036.
Secondary check on test 5. Test 5 was already opened for f and T_r(3000), but never for curves, and nothing is tuned on
it. Claim: ML has a lower curve error than the theory alone for both T_t and T_r, averaged over the output times.
