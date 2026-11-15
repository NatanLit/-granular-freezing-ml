# Stage 4 — three models, grouped CV (PASS)

- Data: 10,035 runs = 2007 sets × 5 seeds. Final test: 401 sets (incl. Table 3 sets) in data/split.json, untouched.
  CV on 1606 train/val sets (8030 runs): 5 folds × 3 repeats, grouped by set_id (assert no overlap). Results: results/cv_metrics.csv, results/cv_table.md.
- Seed-noise floor (std over 5 seeds of a set): f 0.11 pp mean (0.02 median), log10 T_r(3000) 0.13 dex mean (0.02 median).
- Main result at t_obs=10 (gbr, + params): M0 params 2.29 pp / 0.236 dex; M1-T last T_t,T_r 0.79 / 0.158;
  M1 last 4 obs 0.50 / 0.151; M2 history 0.43 / 0.154. Ridge is much worse (5–15 pp), so the relation is nonlinear.
- History vs last state (same 4 observables, + params, paired over the 15 splits): f error lower by 0.09/0.10/0.07/0.02 pp
  at t_obs=1/3/10/30 (13/12/14/11 of 15 splits better). Small but consistent gain for f, disappearing by t_obs=30.
  For T_r(3000) there is no gain (±0.004 dex).
- Rotational-shape observables (f(t), K(t)) vs temperatures only: f error lower by 0.22–0.33 pp for t_obs≥3 (15/15 splits);
  T_r gains only at t_obs=30 (−0.037 dex).
- Fragment vs params only: f error 2.29 → 0.43 pp, T_r 0.236 → 0.15 dex at t_obs=10. The gain grows with t_obs.
- Caveat: "hist" without params includes the t=0 state, which encodes T_t0 and θ0. The fair history test is therefore "+ params" on both sides.
