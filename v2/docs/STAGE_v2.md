# Stage v2 — improvements, checked once on a fresh test (2026-11-14)

- Fresh test: 400 new Sobol sets × 5 seeds (2000 runs), generated before v2 modelling, used once (`results/test2_metrics.csv|md`). Train/val: all 2007 v1 sets.
- v1 saved model on the fresh test: f 0.337 pp, T_r 0.140 dex (v1 test: 0.34 / 0.136) — v1 generalizes, test is consistent.
- Pre-registered claims (`docs/PREREG.md`), all confirmed:
  1. No DSMC, parameters + two-temperature theory features: f 0.301 pp vs 1.515 params-only; same as v1 with a t=10 fragment (diff −0.04, CI −0.11…+0.05), speedup 7.2× (ODE 1.6 s) vs 2.7×.
  2. Ensemble (GRU + boosting with theory features), t_obs=10: f 0.209 pp (−38% vs v1, CI of diff −0.17…−0.08), T_r 0.117 dex (−17%, CI −0.030…−0.018), speedup 1.9×.
  3. GRU at t_obs=1: f 0.391 vs 0.890 pp for boosting (v1 method), 9.8× speedup; GRU at t_obs=0.1: 0.595 pp at 66×.
- Best trade-offs (median speedup, f, T_r): 66× 0.60/0.157 (GRU 0.1); 9.8× 0.39/0.139 (GRU 1); 7.2× 0.30/0.150 (no DSMC); 4.8× 0.245/0.143 (N=2000 t=10 + theory); 3.0× 0.25/0.128 (ens 3); 1.4× 0.132/0.099 (ens 30).
- Seed-noise floor of a params-only predictor (train sets): T_r 0.115 dex, f 0.094 pp (fresh test: 0.109 / 0.077). No-DSMC model: T_r 0.150. Fragment models see their own realization and can go below it (ens t_obs=30: 0.099 dex).
- Did not help (CV): step-budget stopping, set-mean targets, params-only MLP, more boosting tuning for f.
- Bug found by an independent review before the test: sklearn early stopping turns on for >10000 rows (final fits) — disabled.
- Speedup check on a lightly loaded PC (`results/bench_speed.csv`): N=20000 and small-N ratios match the dataset timings.
- Theory restarted from the fragment still fails with freezing (T_r 2.2 dex).
- Limits: CV choices made after seeing CV numbers (test independent); ODE time counted as one core; same fixed physics as v1.
- Decision: v2 is clearly better on the primary claims → v2 becomes the main result; v1 kept untouched as backup.
- Figures: `figs/tradeoff.png`, `figs/v1_vs_v2.png`, `figs/pred_vs_dsmc_v2.png`, `figs/demo_v2.png`.
- Post-test edits (results unchanged): eval_test2.py — dry-run outputs moved to results/dryrun/, assert 5 seeds/set in bootstrap; exp.py — theory columns moved into a shared helper (identical output, checked). GRU inference is not timed in eval (counted as boosting inference); measured afterwards: 0.05 ms/run vs ≥ 0.2 s fragment cost, effect < 0.03%.
- Final independent review (step 8 style): no high-severity issues; fixes applied to docs, requirements and asserts.
