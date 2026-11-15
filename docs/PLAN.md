# PLAN — ML continuation of "Rotational freezing ... Coulomb–Amontons friction" (DSMC)

## Context
The paper (Sec. 5.3–5.4, Table 3) shows that the frozen population of fast rotators at t=3000 depends on the cooling
history, not only on the physics parameters. Goal: from (T_t(0), θ0, μ_k) plus a short early DSMC fragment, predict
f = n_f/N (σ|ω|/2 > v_S) and T_r(3000), and test whether history and rotational-shape observables (f(t), K(t)) beat
"current two temperatures". Fixed: e=0.98, b0=0, q=0.4, μ_s=0.12, v_S=1, p=2. Deliverables and rules: TASK.txt.
On approval, first action: copy this plan to `docs/PLAN.md` (nothing else changed in Stage 0).

## Stage 0 findings (read only)

**Files** (`physica_a.submission/`, 445 lines total)
- `theory.py` — `Model`: Stribeck law `mu(g)`, Walton rule constants (kt, eta0, c), exact quadratures `F12`, two-temperature ODE `cool(Tt0,Tr0,tmax)` (LSODA); `mc_brackets` = MC check of rates (Table 1).
- `dsmc2.py` — `dsmc(M,Tt0,Tr0,tmax,N,seed,touts,h_of_t,return_state)`: homogeneous DSMC, random pairing, Bird acceptance `un>rand*cmax`, dt=1/(4π cmax); records only (t, T_t, T_r) at `touts` (default 0 + 80 log points 1e-2..tmax). Output branch uses no RNG → adding observables keeps trajectories identical.
- `run_freeze.py` — Table 3. Own copy `dsmc_snap` (same physics; cmax reset uses T_t from before the step, so not bit-identical to dsmc2). Snapshots at T_t=10,1,0.1; final n99, n_f, K, identity tracking. Runs A,A2(N=4e4,seed 3),A3(seed 7 = "seed 2" in paper),B–G at module level (no `__main__` guard, no CLI) → writes `freeze.pkl`.
- `walton_dsmc_check.py` + `run_const.py` — constant-μ DSMC, bifurcation (Sec. 4, Fig. 3). `phase.py` — phase diagram, R_c (Fig. 2, Table 2). `driven.py` / `run_driven.py` — heated gas (Fig. 6, Sec. 5.1). `run_cool.py` — Stribeck cooling DSMC vs exact vs mean-field (Fig. 4). `figs.py`, `fig7.py` — PDFs. (figs.py reads `state_*.pkl`, which run_cool.py does not write — irrelevant to us.)

**Run one Table 3 regime** (no CLI exists): from `physica_a.submission/`
```
python -c "from theory import Model; import run_freeze"   # runs all 9; for one regime use a wrapper:
python -c "import numpy as np; from theory import Model; exec(open('run_freeze.py').read().split('runs={')[0]); M=Model(e=0.98,b0=0,q=0.4,mu_k=0.01,mu_s=0.12,vS=1,p=2); out,w,v,s=dsmc_snap(M,100.,10.,3000.,N=20000,seed=0); print(out[-1], (0.5*np.linalg.norm(w,axis=1)>1).mean())"
```
Stage 1 adds `src/run_regime.py --run A` (imports dsmc_snap without touching the original).

**Dependencies**: numpy, scipy, matplotlib (+ for ML: scikit-learn, pandas, joblib; optional torch for GRU).
PC has only Python 3.15 without numpy. Decision: install Python 3.12 + `.venv` (ask before installing).
16 cores → 14 workers, `OMP_NUM_THREADS=1` per worker.

**Runtime of one run** (estimate, to be measured in Stage 1): README says ~5 min for all 9 Table 3 runs →
~30–60 s per N=2·10^4 run on one core; run D (T_t0=1e4) ~1.3–1.5×, A2 (N=4·10^4) ~2×. Cost ∝ number of
collisions ∝ log of the temperature drop, so an early fragment is NOT cheap: e.g. T_t 100→1 is roughly 1/3 of
the total cost. Expect honest speedups ~2–10×, depending on fragment length — this must be measured, not assumed.
Theory ODE `Model.cool` (quad inside RHS) is ~seconds per run; to be timed too.

## Plan (calendar: 1 day ≈ 12 h of work; long compute runs overnight in background)
Compressed schedule: Day 1 = Stages 1–2 dev + pilot, Night 1 = full dataset; Day 2 = Stages 3–4 (first results);
Day 3 = Stage 5 (main plots); Day 4 = Stage 6; Day 5 = optional Stage 7 / buffer. Milestones (day 4 / day 8) met with margin.
Hour estimates below are kept; day labels are superseded by this schedule.

### Stage 1 — environment + reproduce Table 3 (day 1, ~3 h; compute ~10 min)
- Ask → install Python 3.12, create `.venv`, `pip install numpy scipy matplotlib scikit-learn pandas joblib`; freeze `requirements-ml.txt`.
- `src/run_regime.py --run A|B|...|G` (imports `dsmc_snap`, writes `data/table3/<run>.npz`, logs to `logs/table3_<run>.log`), run all 9 in parallel in background.
- Check: n_f/N, n99, T_r(3000), K, tracked vs Table 3 (A 0.17%/9.5e-4, B 60%/3.6, D 2.4%/8.9e-2, F 58%/0.98, C/E/G 0/~2.5e-7). Pass = same seeds give the paper's numbers.
- Record measured wall time per run; commands go to README.md. `docs/STAGE_1.md`.

### Stage 2 — observables logging + dataset generator (days 1–2, ~5 h dev; compute 2–4 h overnight)
- `dsmc2.py`: logging only — optional `extra=False` kwarg; when True, each output row also stores f(t)=mean(σ|ω|/2>v_S), K(t)=⟨ω_x⁴⟩/⟨ω_x²⟩², cumulative step count, cumulative wall time. Default output unchanged; check run with `extra=True` gives identical (t,T_t,T_r).
- Check dsmc2 vs dsmc_snap on run A: same statistics within seed noise.
- Output grid: default 80 log points plus dense early points (t ≤ 30) — free (no RNG).
- `src/gen_dataset.py`: parameter sets by Sobol/LHS, log-uniform T_t0∈[1,1e4], θ0∈[0.01,1], μ_k∈[0.003,0.03], plus the Table 3 points; ~250 sets × 3 seeds ≈ 750 runs, N=2·10^4, tmax=3000. One file per run `data/runs/set{ID}_seed{S}.npz` (+ params, labels, timings), skip existing, multiprocessing pool of 14, log to `logs/dataset.log`. Seeds = hash(set, seed index), fixed.
- Pilot 20 runs first → measure time, check f range covers 0…60% (adjust bounds / oversample transition region if needed).
- After the pilot: propose a larger dataset sized to fit one night (~10 h × 14 workers ≈ 140 core-h; at ~1 min/run that is up to ~8000 runs, e.g. 600–1000 sets × 4–5 seeds, keeping ~30% margin) → user confirms → overnight run.
- `docs/STAGE_2.md`.

### Stage 3 — split, features, baselines (day 3, ~5 h)
- `src/data.py`: load runs → table (one row per run per t_obs). Targets: f(3000) in [0,1]; y=log10 T_r(3000).
- Split by `set_id` only: untouched final test = 20% of sets (fixed seed), saved to `data/split.json`. Model comparison: repeated GroupKFold (5 folds × 3 repeats) on the rest; report mean ± std over splits and model seeds.
- Fragment lengths t_obs ∈ {1, 3, 10, 30} (adjust after looking at when T_t crosses 1 and 0.1). Features only from t ≤ t_obs; scalers fit on train fold only.
- Baselines: (B0) params-only ridge/GB on log T_t0, log θ0, log μ_k; (BT) two-temperature theory: `Model.cool` from t=0 and restarted from (T_t, T_r)(t_obs) → T_r(3000); f_theory = Maxwell tail P(σ|ω|/2>v_S | T_r).
- `docs/STAGE_3.md`.

### Stage 4 — last-state vs history models (day 4, ~5 h) → **first results, milestone day 4**
- M1-T: last state (log T_t, log T_r) at t_obs. M1: last state of all observables (log T_t, log T_r, f, log K). M2: history of the SAME 4 observables on a fixed grid of times ≤ t_obs (flattened + simple slopes). All with/without params.
- Models: ridge, HistGradientBoosting (f possibly via logit or two-stage zero/non-zero if needed).
- Metrics: f MAE/RMSE in percentage points; log10 T_r MAE/RMSE, median relative error, share within factor 2.
- Hypothesis test: M2 vs M1 paired difference over the same splits (mean ± std, sign test).
- `results/cv_metrics.csv`, `docs/STAGE_4.md`.

### Stage 5 — final test, speedup, plots (days 5–7, ~10 h)
- Pick best config per model class on CV only; then evaluate once on the held-out test; `results/metrics.csv` + `results/metrics.md`.
- Speedup = full DSMC wall time / (DSMC wall time to t_obs + feature + inference time), per run, median & IQR; also in DSMC steps (hardware-independent); compare with theory ODE time.
- `figs/`: pred vs DSMC for f and T_r(3000) (log axes), model comparison with error bars, speedup bar chart, error vs t_obs, temperatures vs two-temperature theory.
- Save model `models/best.joblib` + metadata (features, t_obs, versions). `docs/STAGE_5.md`.
- **Main plots, milestone day 8** (day 7 planned + 1 day buffer).

### Stage 6 — demo + poster (day 8, ~4 h)
- `src/demo.py --Tt0 --theta0 --mu_k --t_obs [--full]`: runs fragment → prediction → (optionally) full DSMC → comparison table + png, timings printed.
- `docs/POSTER.md`: question, method, split, results table, plots, speedup, limitations (free cooling only, 3 varied parameters, fixed e/q/μ_s, N=2·10^4, T_r(3000) is a value at t=3000, not a limit; no industrial claims). `docs/STAGE_6.md`.

### Stage 7 — optional (days 9–10): GRU on history (needs torch; ask), forecasting T_t(t), T_r(t) curves; only if Stages 1–6 pass.

## Execution after approval
1. Write this plan in full (all stages, Stage 3 complete) to `docs/PLAN.md`.
2. Stage 1: install Python 3.12 + `.venv` (approved by user), then continue as above.

## Verification
Each stage: quick check + 3-line pass/fail + `docs/STAGE_N.md`. Key checks: Table 3 reproduced with paper seeds;
dsmc2 `extra=True` gives identical T_t,T_r; no set_id in both train and test (assert); feature timestamps ≤ t_obs (assert);
demo reproduces a held-out run end to end.

## Risks
- Small speedup because the fragment holds a large share of collisions → report honestly, show error vs t_obs trade-off.
- f is bimodal (0 vs 0.2–60%) with sharp transition → oversample the transition, consider two-stage model.
- n_f small at f~0.2% (≈35 particles at N=2·10^4) → seed noise sets a floor on achievable f error; estimate it from seed spread.
