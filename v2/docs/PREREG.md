# v2 pre-registration (written 2026-11-14, BEFORE the one-shot run of eval_test2.py on the fresh test)

Fresh test: v2/data/runs_test2, 400 new Sobol parameter sets × 5 seeds = 2000 runs; never loaded before this run.
All models, features and configs below were chosen on grouped CV over the 2007 train/val sets only
(results/cv_tobs.csv, cv_theory.csv, cv_ensemble.csv, cv_smalln.csv, cv_gru.csv, best_config.json).

## Reference
- R0 = v1_saved_gbr at t_obs = 10 (v1 models exactly as saved; f: hist+params gbr, T_r: last+params gbr).

## Primary claims to be tested (decided now)
1. **Theory prior without DSMC**: params_th (parameters + two-temperature theory features, no DSMC fragment) has f MAE below
   the params-only model (v1cfg_params). CV: 0.41 vs 2.05 pp.
2. **Best accuracy at the v1 fragment length**: ens (GRU + boosting with theory features) at t_obs = 10 beats R0
   on f and T_r (paired bootstrap 95% CI of the difference below 0). CV: f 0.24 pp, T_r 0.122 dex.
3. **Short fragments**: GRU at t_obs = 1 beats boosting without theory features (v1cfg_hist) at t_obs = 1 on f. CV: 0.60 vs 1.30 pp.
4. **History vs. last state** (v1 hypothesis) is not re-tested here; v1 conclusion stands with its own test.

## Reported for completeness (no claim decided in advance)
v1_saved_gru, v1cfg_hist at all t_obs, gru at 0.1–30, hist_th and ens at 1–30, smallN5000_th / smallN2000_th at 10 and 30,
theory_restart at 1 and 10, the params-only screening classifier.

## Decision rule (agreed with the user)
If v2 is not clearly better than v1 (CI of the difference includes 0 for the primary claim 2), keep v1 as the main result.

## Cost / speedup
Cost = DSMC fragment wall + theory ODE wall (when theory features are used) + inference, CPU seconds on one core, all measured
under the same 14-worker load. Report the median of per-run ratios and the ratio of totals. A separate light-load benchmark
(results/bench_speed.csv) checks the small-N and ODE timings.
After the run nothing is tuned on the test; any further change must be reported as post-hoc.
