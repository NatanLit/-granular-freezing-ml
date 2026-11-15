# v3b — physics expert where it is valid; claims fixed BEFORE test 4 is opened (2026-11-15)

Why a new test: the idea came after test 3 was opened (CV analysis showed that in parameter sets without any
freezing the two-temperature theory is more accurate than the ML: 0.069 vs 0.125 dex, out-of-fold). Test 4 = new
Sobol sets 2807..3206 × 5 seeds (2000 runs), generated after this decision, opened once by `v3/src/eval_test4.py`.

Method (chosen on CV, `exp3.py gate`, 15 grouped splits): mixture of two experts for log10 T_r(3000):
the theory and the no-DSMC ML ensemble (ens_nodsmc). Gate = classifier P(f(3000) > 0 | params + theory).
- hard gate (theory if P < 0.1): CV T_r 0.135 vs 0.147 dex, better in 14/15 splits; worse for 0 < f ≤ 1 % (0.272 vs 0.249)
- **stacked** (second-level boosting on ML, theory, P, params; nested): CV T_r 0.132 vs 0.147, better in 15/15 splits;
  f = 0: 0.163 vs 0.213; 0 < f ≤ 1 %: 0.247 vs 0.249; f > 1 %: 0.045 vs 0.039. f unchanged (same ML prediction).

## Claims (test 4)
1. stacked has lower log10 T_r(3000) MAE than ens_nodsmc: paired bootstrap 95 % CI of the difference entirely below 0.
2. For runs with f = 0 the stacked T_r error is lower than the ens_nodsmc one.
3. Speed unchanged within rounding: median speedup ≥ 100× (gate and stacker add < 1 ms).
Reported whatever the outcome: hard gate; errors by regime; f error (identical by construction).
