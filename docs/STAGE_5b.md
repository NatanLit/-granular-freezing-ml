# Stage 5b — plots (PASS)

- `src/plots.py` reads only results/*.csv and models/best.joblib; it does not rerun DSMC. Outputs in figs/ (png, 160 dpi):
  pred_vs_dsmc.png (f and T_r(3000), log axes, test sets, t_obs=10; f=0 runs drawn at 0.001%),
  model_comparison.png (CV mean ± std over 5 folds × 3 repeats, gbr, t_obs=10, with/without params),
  error_vs_tobs.png (CV error vs fragment length, error bars from repeated group splits),
  speedup.png (median wall-time speedup with IQR + step-count speedup), theory_vs_dsmc.png (Gaussian theory vs DSMC, test).
  Demo figures: demo_A.png, demo_B.png (src/demo.py).
- Visual check: f and T_r points lie on the diagonal over 5 decades; largest relative T_r scatter is at T_r < 1e-4 (runs with very few frozen particles).
  Theory sticks at T_r ≈ 2.5e-7 wherever DSMC freezes.
