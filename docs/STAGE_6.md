# Stage 6 — GRU and T_t(t), T_r(t) curve forecasts (PASS)

- src/gru.py: GRU (hidden 32) over the fragment sequence (lTt, lTr, f, lK, log t at all output times ≤ t_obs) + params.
  Same split and the same 5×3 group folds as the simple models; early stopping on 10% of the train sets. PyTorch 2.15 CPU.
- CV (results/cv_gru.csv), f MAE / log10 T_r(3000) MAE, GRU vs best boosting (history + params):
  t_obs=1: 0.68 vs 1.34 pp, 0.167 vs 0.209 dex (15/15 splits better); t_obs=3: 0.59 vs 0.86 pp (15/15);
  t_obs=10: 0.40 vs 0.43 pp (11/15), 0.139 vs 0.154 dex; t_obs=30: boosting better (0.26 vs 0.31 pp).
  The dense full sequence matters most for short fragments; with a long fragment the last state carries enough information.
- Test (results/metrics_gru.csv, mean over 3 model seeds; evaluated once): t_obs=1 0.54 pp / 0.145 dex; 3: 0.45 / 0.129;
  10: 0.35 / 0.130; 30: 0.26 / 0.116. At t_obs=1 (speedup ~11×) the GRU almost matches boosting at t_obs=10 (0.34 pp / 0.136 dex, ~2.8×).
- Curves (src/curves.py, t_obs=10, all 49 output times 10 < t ≤ 3000), test MAE in dex:
  T_t(t): GRU 0.008, boosting-PCA 0.012, ridge-PCA 0.10, theory restarted at t=10 0.072.
  T_r(t): GRU 0.051, boosting 0.065, ridge 0.16, theory 0.88. Without freezing, theory is best (0.032 vs GRU 0.060).
  With freezing, theory fails (1.30) while GRU gives 0.046.
- Figures: figs/gru_vs_simple.png, figs/curves_examples.png, figs/curves_error.png (src/plots_step6.py, from saved results only).
- Caveats: the test split is the same as in Stage 5 (no tuning on it). GRU hyperparameters are fixed, not tuned.
  Curve values are values at the given t ≤ 3000, not limits.
