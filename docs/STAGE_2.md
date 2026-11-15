# Stage 2 — observables logging + dataset generator (pilot PASS; full run in progress)

- `dsmc2.py`: logging only. New kwarg `extra=False`; when True each output row adds f(t) = frac(σ|ω|/2 > v_S),
  K(t) = <ω_x^4>/<ω_x^2>^2, cumulative step count and cumulative wall time. No RNG use, physics untouched.
  Check: run with extra=True gives bit-identical (t, T_t, T_r) to extra=False (seed 1, N=4000, t≤50). Original backup: logs/dsmc2.orig.py.bak.
- `src/gen_dataset.py`: set ids 0–6 = Table 3 points A–G; ids ≥7 = scrambled Sobol (seed 20261113), log-uniform
  T_t0∈[1,1e4], θ0∈[0.01,1], μ_k∈[0.003,0.03]. Seed = 1000·set_id + k. N=2e4, t≤3000, 102 output times
  (61 log points ≤ 30 for the fragment). One npz per run in data/runs/, resumable, 14 workers.
- Pilot (10 sets × 2 seeds): 25 s total; f(3000) 0–99%, T_r(3000) 2.5e-7–17; seed pairs agree (26.1 vs 26.6%).
- Fragment cost (share of DSMC steps up to t_obs = 1/3/10/30): 4–25% / 9–38% / 19–55% / 32–70%.
  So the realistic speedup is ~2–5× at t_obs=10, up to ~10× at t_obs=1.
- Full dataset (user choice): 2000 Sobol sets + 7 Table 3 sets × 5 seeds = 10,035 runs, ~5 h.
- Note: one transient "paging file too small" DLL error happened while importing sklearn during the run; it did not recur.

## Checks (stage 2)
- K at t=0 (Gaussian ω): 3.033 for all Table 3 regimes (seed 0, N=2e4). PASS.
- Final f from dsmc2 logging vs run_freeze.py (same params, seed 0): A 0.170/0.170%, B 59.79/59.68%, D 2.24/2.41%,
  F 58.11/57.82%, C/E/G 0/0. PASS within seed noise. dsmc2 resets cmax from T_t after the step, run_freeze before it,
  so their RNG paths differ after the first reset. D shows the noise scale: T_r(3000) 6.3e-2 vs 8.9e-2 (~30%).
