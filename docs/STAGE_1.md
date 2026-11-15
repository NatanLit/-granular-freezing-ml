# Stage 1 — environment + Table 3 reproduction (PASS)

- Env: Python 3.12.10 (installed via `py install 3.12`), `.venv`, deps pinned in `requirements-ml.txt`
  (numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, scikit-learn 1.9.1, pandas 3.1.1, joblib 1.6.0).
- Runner: `src/run_regime.py --all` (or `--run A`) compiles only `dsmc_snap` from the untouched `run_freeze.py`,
  writes `data/table3/<run>.npz`, logs `logs/table3_<run>.log`.
- Result vs paper (n_f/N, n99, T_r(3000), K, tracked):
  A 0.17% 37 9.51e-4 1160 100% | A seed 7 0.155% 45 9.37e-4 1534 100% | A 2N 0.17% 76 1.11e-3 1665 100%
  B 59.7% 9883 3.61 15 100% | D 2.40% 419 8.85e-2 346 100% | F 57.8% 10867 0.976 7
  C, E, G: 0, T_r = 2.5e-7, K = 3.
  All values identical to Table 3 within rounding (paper's "seed 2" = seed 7 in code).
- Wall time per run (9 in parallel, one core each): 6–23 s; N=2e4 runs 6–23 s, A2 (N=4e4) 21 s.
  This is much faster than the README's 5 min estimate. Runs where freezing grows (B, F, D) are the slowest.
- Note: the cheap full run (~10–20 s) caps the possible speedup; Stage 2 measures the fragment cost with the step count.

## Difference vs paper (Table 3)
| run | f paper | f ours | Δf [pp] | T_r(3000) paper | T_r(3000) ours | ratio |
|---|---|---|---|---|---|---|
| A | 0.17% | 0.170% | 0.00 | 9.5e-4 | 9.51e-4 | 1.00 |
| A seed 2 (code seed 7) | 0.16% | 0.155% | -0.005 | 9.4e-4 | 9.37e-4 | 1.00 |
| A 2N | 0.17% | 0.172% | +0.002 | 1.1e-3 | 1.11e-3 | 1.01 |
| B | 60% | 59.68% | -0.3 (rounding) | 3.6 | 3.61 | 1.00 |
| C | 0 | 0 | 0 | 2.6e-7 | 2.56e-7 | 0.98 |
| D | 2.4% | 2.405% | 0.00 | 8.9e-2 | 8.85e-2 | 0.99 |
| E | 0 | 0 | 0 | 2.5e-7 | 2.53e-7 | 1.01 |
| F | 58% | 57.82% | -0.2 (rounding) | 0.98 | 0.976 | 1.00 |
| G | 0 | 0 | 0 | 2.5e-7 | 2.53e-7 | 1.01 |
All differences are within the paper's rounding. Same seeds, so the runs are exact reproductions.
