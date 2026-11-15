# Stage v3 — answer to the team feedback, checked once on a new test (2026-11-15)

Test: 400 new Sobol sets (2407..2806) × 5 seeds = 2000 runs, generated before v3 modelling, opened once
(`results/test3_*`). Train/val: all 2407 earlier sets. Claims fixed before the test: `docs/PREREG_v3.md`.
Commands: `src/fast_theory.py check`, `src/theory_all.py --sets 0:2807`, `src/exp3.py base|screen|extrap|importance|frag|lcurve`,
`src/eval_test3.py` (`--dry-run` for a code check on train sets).

## Main result: no DSMC at all, theory + ML
- Fast theory (same equations, vectorised quadrature): max |diff| to the original 8.6e-5 dex on the test sets; ODE 0.052 s vs 1.49 s.
- **ens_nodsmc** (GRU over the theory curve + boosting on params + rich theory features), test:
  f 0.213 pp (CI 0.162–0.269), T_r 0.146 dex (0.125–0.169), 87 % within ×2, **median speedup 215×** (total 281×).
- vs v2 no-DSMC model (shipped, original ODE): f −0.117 pp (CI −0.175…−0.057), T_r −0.013 dex (−0.020…−0.005); v2 speedup 7.7×.
- vs v2 ensemble WITH a t≤10 DSMC fragment: f −0.028 pp (CI −0.072…+0.013, same), T_r +0.019 dex (+0.013…+0.025, slightly worse),
  but ~100× faster (215× vs 2.0×).
- By regime (ens_nodsmc): f>10 %: T_r 0.020 dex; 1–10 %: 0.048 dex (100 % within ×2); f<1 %: 0.24 dex; f=0: 0.22 dex.

## Pre-registered claims: 1 ✓, 2 ✓ (215×), 3 ✓ (theory+linear 1.78 dex; params-only boosting 1.69 pp), 4 ✓
(f −0.028, T_r +0.019 ≤ 0.04, 107× faster). Secondary: 5 ✓ (Δ-learning −0.016 pp, CI −0.073…+0.040, no difference;
CV: worse), 6 ✓ (logistic + theory recall 0.985 / 1.000 / 0.983; at 10 % one missed run has f = 11.2 %, just above the
threshold), 7 ✓ (coverage f 0.93, T_r 0.93), 8: fragments add little (best ens3 N=20000 t≤10: 0.181 pp / 0.133 dex at 2.7×).

## Feedback items
1. Thesis "theory + ML": theory alone 2.13 dex / 4.8 pp; theory + 1 or 2 fitted numbers 1.8–2.2 dex (fails, the theory is stuck at
   T_r ≈ 2.5e-7 when freezing); params-only ML 1.69 pp; theory + ML 0.21 pp. With theory features a DSMC fragment is almost unnecessary.
2. Screening: ROC-AUC 0.98–1.00. Logistic + theory skips as much DSMC time as an ideal classifier (30 / 39 / 53 % at 0.1 / 1 / 10 %),
   i.e. a task-level speedup of only 1.4–2.1× — limited by the share of freezing points, not by the model.
3. Extrapolation (CV, train below/above the 20/80 % quantile): error grows 1.2–2.5× (e.g. T_t(0) above: T_r 0.31 vs 0.18 dex),
   still 6–10× better than theory. Wider parameter space: question to the team (not done).
4. Feature families (permutation, CV): theory dominates; K(t) (spin kurtosis) matters for T_r (+0.47–0.54 dex at t_obs=10);
   f(t) for f is nearly trivial (early value of the same quantity). Importance is not causality.
5. Baselines added: theory + scalar, theory + linear, ridge (+theory 2.10 pp / 0.44 dex), logistic. All far worse than ML.
6. One model for both targets everywhere; errors reported by regime instead of dropping f<0.1 %.

## Also
- Learning curve (CV): with theory, 250 sets beat params-only ML trained on 1925 sets; error still falls at 1925 sets.
- Conformal 90 % intervals (CV residuals, by predicted f): coverage 0.93. T_r interval within ×2 for 54 % of test runs (predicted f > 1 %);
  the rest (no or weak freezing) would need DSMC for a guaranteed ×2 on T_r.
- Break-even: dataset 49.5 CPU-h; saving 14.8 s per prediction → ML pays off after ~12 000 predictions.
- Limits: speedups measured under ~13-process load on one PC; extrapolation only on CV; same fixed physics; GRU settings not tuned.

## v3b — physics expert where it is valid (test 4, opened once; claims in docs/PREREG_v3b.md)
- CV finding: in sets without any freezing the theory beats the ML (0.069 vs 0.125 dex OOF). Mixture of experts:
  gate P(f>0) + second-level stacking of (ML, theory, P, params) for log T_r. f unchanged.
- Test 4 (sets 2807..3206, 2000 runs): T_r 0.142 → **0.131 dex** (diff −0.010, CI −0.016…−0.005), within ×2 88 → 90 %,
  f = 0 runs 0.195 → 0.149 dex; 0 < f ≤ 1 %: 0.262 → 0.272; f > 10 %: 0.023 → 0.028 (small trade-off). f 0.210 pp. Speedup 209×.
  Hard gate: 0.135 (CI of diff −0.012…−0.001). All three pre-registered claims ✓.
- Shipped: v3/models/v3_models.joblib (class V3 in src/eval_test4.py), predictions of test 4 in models/v3_test4_reference.npz.
