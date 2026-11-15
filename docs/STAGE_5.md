# Stage 5 — final test, theory, speedup, demo (PASS)

- Model chosen by CV only (t_obs=10, gbr): f uses history + params; T_r(3000) uses last state + params. Evaluated once on 401 untouched test sets (2005 runs).
  Saved to models/best.joblib. Full table: results/metrics.{csv,md}; predictions: results/test_predictions.csv.
- Test, t_obs=10: f MAE 0.34 pp (history+params) vs 0.42 (last+params), 0.68 (last T only+params), 1.91 (params only);
  log10 T_r(3000) MAE 0.136 dex (last+params), 87.9% of runs within a factor 2.
- Two-temperature theory (theory.py) on test: runs without freezing (f=0, n=656) median error 0.02 dex, MAE 0.13 dex — accurate.
  Runs with freezing (n=1349): MAE 3.3 dex (theory from t=0), 3.1 dex (restarted at t=10). The Gaussian closure misses the frozen
  population; ML gives 0.12 dex there. Theory f (Maxwell tail) MAE 5.1 pp.
- Speedup (median over test runs, fragment DSMC time + inference included; full run median 11.8 s):
  t_obs=1: 10.8×, 3: 5.2×, 10: 2.8×, 30: 1.75×. The ratio in DSMC steps is the same, so it does not depend on the hardware. Theory ODE: 1.7 s.
- Demo (src/demo.py), Table 3 regimes from the test set, seed 0: A f 0.16% vs DSMC 0.17%, T_r ×0.99, speedup 2.2×;
  B f 62.8% vs 59.8%, T_r ×1.08, speedup 4.2×. The fragment is checked to be an exact prefix of the full run, and NaN padding guarantees no future data.
