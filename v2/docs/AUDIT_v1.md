# Audit of v1 results (2026-11-14), script: numerical re-checks from saved files

No error found that changes v1 numbers.

Checked, pass:
1. Split: 2007 sets × 5 seeds; train 1606 sets / test 401 sets; no set in both; no duplicate parameter points.
2. No future data: features (last, last_T, hist, +params) and GRU sequences computed from the fragment cut at t_obs are bit-identical to those computed from the full run (max diff 0.0) for all t_obs.
3. results/metrics.csv recomputed from results/test_predictions.csv: identical (e.g. t_obs=10 hist+params gbr f 0.344 pp, last+params gbr T_r 0.136 dex).
4. Targets in prediction files = raw f(3000), log10 T_r(3000) of the same runs.
5. CV: 15 splits per config, train/val only (assert in code). GRU test metrics recomputed from predictions: identical.
6. Speedup file uses the same full-run wall times as the raw data; medians 10.8 / 5.19 / 2.81 / 1.75.
7. Theory baseline: 2005 test runs, unique keys, all from test sets. Maxwell-tail formula for f checked (chi, 3 dof, variance T_r/I).
8. dsmc2 logging: f, K, step count, wall time use no RNG; return order (out, v, w) used correctly in gen_dataset.

Imprecisions (do not change conclusions, state them on the poster):
- The fragment ends at the last output time <= t_obs: actual ends t = 0.93, 2.72, 9.03, 30.0 for t_obs = 1, 3, 10, 30. Features, speedup and demo all use the same point, so results are consistent; labels are nominal.
- Values "at t=3000" are recorded at the first DSMC step with t >= 3000 (max 3009, late dt is large); effect on log10 T_r < 0.003 dex.
- dataset cache is validated only by file count (fine for this dataset, would be stale if files were replaced in place).
