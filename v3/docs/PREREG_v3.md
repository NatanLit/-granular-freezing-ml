# v3 — claims fixed BEFORE the v3 test is opened (2026-11-15)

Test: new Sobol sets 2407..2806 × 5 seeds = 2000 runs (`v3/data/runs_test3`, + small-N fragments). Generated after v2,
never loaded by any experiment; evaluated once by `v3/src/eval_test3.py`. Train/val: all 2407 earlier sets (v1 data +
the spent v2 test). All models, features and settings below were chosen on grouped CV only (`v3/results/cv_*.csv`).

## What changed vs v2 (answer to the team feedback)
- Fast implementation of the same two-temperature theory (`fast_theory.py`): max difference to the original 5.7e-5 dex on
  200 sets, ODE 0.053 s instead of 1.59 s. Physics unchanged.
- Richer theory features (whole theory curve) and a GRU that reads the theory curve as a sequence (no DSMC).
- Baselines from the feedback: theory + one scalar, theory + linear, ridge, logistic; Δ-learning variant.
- Classification, extrapolation, feature importance, learning curve (CV only).

## CV reference values (mean over 15 grouped splits)
| model | f MAE pp | T_r MAE dex |
|---|---|---|
| theory only / + scalar / + linear | 4.84 / 4.96 / 6.40 | 2.23 / 2.18 / 1.83 |
| boosting, params only | 2.10 | 0.198 |
| boosting, params + v2 theory features | 0.356 | 0.157 |
| boosting, params + rich theory | 0.331 | 0.148 |
| Δ-learning | 0.407 | 0.149 |
| GRU on theory curve | 0.234 | 0.173 |
| **ens_nodsmc** (GRU theory + boosting rich theory) | **0.227** | **0.147** |
| ens3, fragment N=20000 t≤10 | 0.185 | 0.128 |

## Primary claims (test)
1. **ens_nodsmc is more accurate in f than the v2 no-DSMC model** (`v2_no_dsmc`, shipped): 95% paired-bootstrap CI of the
   f-MAE difference entirely below 0. For T_r: difference ≤ +0.01 dex (not worse).
2. **ens_nodsmc median speedup ≥ 100×** (all costs: fast theory ODE + inference; no DSMC).
3. **Simple alternatives fail**: theory_linear T_r MAE > 1 dex; boosting on params only f MAE > 1.5 pp.
4. **ens_nodsmc is within 0.06 pp (f) and 0.04 dex (T_r) of the v2 shipped ensemble with a t≤10 DSMC fragment**
   (`v2_ens_t10`), while ≥ 50× faster.

## Secondary (reported whatever the outcome)
5. Δ-learning is not better than boosting on params + rich theory (f).
6. Screening classifier (logistic, params + rich theory, cut fixed on CV for recall ≥ 0.99): test recall ≥ 0.98 at
   thresholds 0.1 %, 1 %, 10 %; DSMC time skipped reported next to the ideal value.
7. Conformal 90 % intervals (Mondrian by predicted f, from CV out-of-fold residuals) for ens_nodsmc: coverage 0.85–0.95.
8. Fragment models (N = 2000 / 20000, t_obs 0.3–10) and ens3: reported as the trade-off; expected gain over ens_nodsmc small.

## Not decided by the test
Extrapolation, feature importance, learning curve: CV only (`cv_extrap.csv`, `cv_importance.csv`, `cv_lcurve.csv`).
