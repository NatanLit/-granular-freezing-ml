# v2 — improvements over v1 (main result; v1 in the project root stays untouched)

Goal: better accuracy / speed trade-off. Rule agreed with the user: if the v2 gain is small and v1 is equal or better, keep v1.

## Data and split
- train/val: all 2007 v1 parameter sets (10,035 runs in `../data/runs`, read only). The old v1 test (401 sets) was used once in v1, so it is no longer a clean test and joins training here.
- fresh final test: new Sobol sets 2007..2406 × 5 seeds (2000 runs) in `data/runs_test2`. Generated before any v2 modelling; loaded only by the final evaluation, once.
- `data/split.json`: written once by hand (see note inside).
- small-N fragments (t ≤ 30, N = 5000 / 2000): `data/runs_frag/N*/` (train sets), `data/runs_test2_frag/N*/` (test sets). Independent seeds (1000·set + 500 + k); targets come from the full N = 20000 runs.

## Code (`src/`, copied from `../src`, paths point to v2 outputs)
- `gen_dataset.py` (GG_RUN_DIR selects the output dir), `gen_fragments.py` (small-N fragments)
- `exp.py tune | tobs | budget | smalln | screen` — grouped CV on train/val only → `results/cv_<name>.csv`
- `gru.py cv --tobs ...` — GRU CV on the same folds

## Requires from v1
`../data/runs` (the 10,035 v1 runs = v2 train/val) and `../models/best.joblib`, `../models/gru.pt` (v1 saved models, compared in eval_test2.py).

## Commands (from the project root; bash syntax — in PowerShell set the variable first: `$env:GG_RUN_DIR="v2/data/runs_test2"`, then run the python line, then `Remove-Item Env:GG_RUN_DIR`)
```
GG_RUN_DIR=v2/data/runs_test2 .venv/Scripts/python.exe v2/src/gen_dataset.py --sets 2007:2407 --seeds 5
.venv/Scripts/python.exe v2/src/gen_fragments.py --sets 0:2007    --seeds 5 --N 5000,2000 --run-dir v2/data/runs_frag
.venv/Scripts/python.exe v2/src/gen_fragments.py --sets 2007:2407 --seeds 5 --N 5000,2000 --run-dir v2/data/runs_test2_frag
.venv/Scripts/python.exe v2/src/exp.py tune      # then tobs, budget, smalln, screen
```

## Full v2 pipeline (after the data above; all from the project root)
```
.venv/Scripts/python.exe v2/src/exp.py tune          # -> results/best_config.json
.venv/Scripts/python.exe v2/src/exp.py tobs          # then budget, smalln, screen, oof
.venv/Scripts/python.exe v2/src/gru.py cv --tobs 0.1,0.3,1,3,10,30
.venv/Scripts/python.exe v2/src/theory_feats.py --sets 0:2407   # theory features (parameters only)
.venv/Scripts/python.exe v2/src/exp.py theory
.venv/Scripts/python.exe v2/src/ensemble_cv.py
.venv/Scripts/python.exe v2/src/bench_speed.py       # light-load timing check
.venv/Scripts/python.exe v2/src/eval_test2.py --dry-run   # code check on 400 train sets
.venv/Scripts/python.exe v2/src/eval_test2.py        # ONE-SHOT fresh test (done 2026-11-14)
.venv/Scripts/python.exe v2/src/plots_v2.py              # figs: tradeoff, v1_vs_v2, pred_vs_dsmc_v2
.venv/Scripts/python.exe v2/src/final_models.py train    # -> models/v2_models.joblib (all 2007 sets, settings as evaluated)
.venv/Scripts/python.exe v2/src/final_models.py verify   # saved models reproduce test2_predictions (max diff ~1e-7)
.venv/Scripts/python.exe v2/src/demo_v2.py --Tt0 500 --theta0 0.3 --mu_k 0.007 --seed 42   # -> figs/demo_v2.png
```
Results: `results/test2_metrics.md` (main table), `results/dryrun/` (code check on train sets only, not a result), report `docs/STAGE_v2.md`, pre-registration `docs/PREREG.md`, audit of v1 `docs/AUDIT_v1.md`.
