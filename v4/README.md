# v4: the same theory + ML recipe, 2.2× more data, CV-tuned settings (main result)

v1–v3 are not changed. v3 (`../v3`) is kept as the previous main result. It is the reference v4 is compared against.

## Result (test 5, opened once, claims fixed before: `docs/PREREG_v4.md`)
v4 and the shipped v3 model are evaluated on the same 2000 runs. 95 % CIs come from a paired bootstrap over parameter
sets. T_r(3000) is the value at t = 3000, not a limit.

| model | f MAE [pp] (CI) | log10 T_r(3000) MAE [dex] (CI) | within ×2 | median speedup |
|---|---|---|---|---|
| theory alone | 4.006 | 2.189 | 46 % | 213× |
| v3 final (stacked) | 0.205 (0.153–0.263) | 0.129 (0.109–0.151) | 89 % | 211× |
| **v4 final (stacked)** | **0.157 (0.118–0.198)** | **0.124 (0.103–0.145)** | **89 %** | **211×** |
| v4 − v3 | −0.048 (−0.079…−0.022) | −0.0056 (−0.0100…−0.0013) | | |

All three claims hold:
- f is better; its CI lies below 0.
- T_r is better; its CI lies below 0, but the gain is small.
- The speedup is ≥ 100×.

Full table with regimes: `results/test5_metrics.md`. Figures (`src/plots_v4.py`, `src/report_v4.py`): `figs/v2_vs_v4.png`, `figs/pred_vs_dsmc_v4.png`, `figs/regimes_v4.png`, `figs/nscan_v4.png`, `figs/versions_v4.png` (v3 vs v4, paired), `figs/ladder_v4.png` and `figs/analyses_v4.png` (feedback analyses redone on the v4 data, CV only), `figs/history_v4.png` (TASK hypothesis on the v4 data).

**How to read it.** The gain comes mostly from more data (the v3 learning curve was still falling), not from a new
method. It is mostly in f (−23 %). For T_r the gain is 0.006 dex, which is about 4 %.

**Regimes (v4 final, T_r dex / f pp):**

| regime | T_r [dex] | f [pp] |
|---|---|---|
| f = 0 | 0.161 | 0.001 |
| 0 < f ≤ 1 % | 0.243 | 0.026 |
| 1–10 % | 0.036 | 0.128 |
| > 10 % | 0.024 | 0.487 |

The 0 < f ≤ 1 % regime (about ×1.75 in T_r) is the hardest one. Its error is at the level of the DSMC seed-to-seed
spread.

**The f(3000) = 0 regime: where the theory looks better, and why.** Over all f = 0 runs (661 runs, a third of
test 5) the theory gives 0.141 dex and v4 0.161. Split by set:

| f = 0 runs on test 5 | runs | theory | v4 |
|---|---|---|---|
| sets where no seed froze | 560 | 0.077 | 0.078 |
| borderline sets: this seed did not freeze, other seeds of the same set did | 101 | 0.498 | 0.623 |

On CV (26 035 runs) the same split gives 0.075 for the theory vs 0.066 for v4 where no seed froze, and 0.458 vs 0.587
on the borderline sets.

- **Where nothing freezes, v4 is as good as the theory**, and slightly better on CV.
- **The whole gap comes from borderline sets.** There, whether freezing happens is random in the DSMC itself: same
  parameters, different seed, different outcome. A model of the parameters can only predict the typical value.
  Selecting the runs that happened not to freeze favours the theory, which always predicts no freezing.
  This is a selection effect of grouping by the true outcome, not a model miss.
- **A hard rule does not help.** Using the theory when the gate is confident (P(freeze) < τ) makes CV worse
  (0.122 → 0.126 at τ = 0.1). Where the gate is confident, v4 is already better than the theory (0.037 vs 0.051).

**Borderline flag** (variant chosen by the team; `src/borderline_v4.py`, `results/borderline.csv`).
- **Rule.** v4 warns when the gate probability P(f(3000) > 0) is between 0.1 and 0.9. The thresholds were fixed in
  advance and not tuned.
- **Meaning.** In such a regime, whether particles freeze is random in the DSMC itself, so a single run can differ from
  the forecast by orders of magnitude.
- **"Borderline set"** = a parameter set where some seeds froze and others did not.

| | flagged runs | borderline runs caught | flagged runs that are borderline | T_r MAE flagged / not flagged [dex] | within ×2 flagged / not flagged |
|---|---|---|---|---|---|
| CV (26 035 runs) | 7.5 % | 62 % | 79 % | 0.626 / 0.081 | 32 % / 94 % |
| test 5 (2000 runs) | 9.0 % | 77 % | 83 % | 0.658 / 0.071 | 27 % / 96 % |

Without the flagged runs, v4 is accurate to ~0.07 dex (×1.18) for T_r(3000). The flag is a warning, not a correction:
the headline numbers above include all runs. The demo prints it and shows the expected error of flagged runs.

**Does the theory curve matter? Params-only baseline** (`src/baseline_test5.py`, `results/test5_baseline.csv`):
boosting on the 3 parameters only, trained on the same 5207 sets. This is a post-hoc secondary comparison, asked for
by the review and not preregistered.

| model | f MAE [pp] (CI) | T_r MAE [dex] (CI) | within ×2 | T_r: f = 0 / 0 < f ≤ 1 % / f > 1 % |
|---|---|---|---|---|
| params-only boosting | 1.229 (0.960–1.537) | 0.170 (0.148–0.192) | 84 % | 0.206 / 0.291 / 0.076 |
| v4 final | 0.157 (0.118–0.198) | 0.124 (0.103–0.145) | 89 % | 0.161 / 0.243 / 0.028 |

With the theory curve the f error is 8× smaller and the T_r error 27 % smaller, so the theory input is essential.

**Where the speed and the accuracy come from.** The speed comes from the fast theory: the ODE takes 0.056 s, about
99 % of the forecast time. The accuracy comes from the ML: theory alone gives 4.0 pp, theory + ML 0.16 pp. The training
dataset is a one-off cost of ~106 CPU-h, and it pays off after ~25 000 forecasts. A single 3-parameter scan rarely needs
that many, so the dataset is worth it when the model is reused.

**Warning for users.** For weak freezing (0 < f ≤ 1 %), T_r forecasts carry about ±0.25 dex (×1.75). Runs with f near
0 can be misclassified as f = 0 and the other way round.

**Speed and cost.**
- Fast theory ODE: median 0.056 s. Inference: 0.38 ms. Full DSMC: median 12.2 s.
- These are wall times on one PC (16 cores) under load. The speedup is DSMC wall / (ODE + inference), per run.
- The train/val dataset cost 105.6 CPU-h (26 035 runs). One forecast saves 15 s on average, so the dataset pays off after
  ~25 000 forecasts. For v3 this was ~12 000, because v4 has twice the data.

**Test history.** Tests 2, 3 and 4 were each opened once, for v2, v3 and v3b. Each was then added to the training data
of the next version. Test 5 is the only test v4 has seen, and it was opened once.

## What changed against v3
- Data:
  - Extension: new Sobol sets 3607..5606 × 5 seeds (10 000 runs, `data/runs_ext`).
  - Train/val now has 5207 sets: v1 runs, the spent tests 2–4, and the extension.
- Settings were tuned on CV only (`src/exp4.py tune`, `results/cv_tune*.csv`, `results/best_v4.json`; 3207 sets,
  5 folds × 1 repeat, chosen before the extension was complete):
  - GRU over the theory curve: hidden 64, batch 128.
  - Boosting for f: 31 leaves, l2 1.0.
  - Boosting for T_r: v2 setting.
- The source of f was chosen on CV (`exp4.py core`, 5207 sets, 5 folds × 3 repeats). The ensemble gives 0.174 pp and
  GRU alone 0.184 pp, so f comes from the ensemble. The CV row `final: f GRU, T_r stacked` is the alternative that was
  not chosen.
- Exact data cache (`common.load_exact`). The v2 loader caches run metadata with `DataFrame.to_json`, which rounds to
  10 decimal places. For T_r(3000) ~ 1e-7 this changes log10 T_r by up to ~1e-4 dex, and a run read from the files
  differs slightly from the same run read from the cache. Found by an assert in `eval_test5.py`. v4 uses its own exact
  caches; v2/v3 caches are left as they were.
  - Impact on old results: none on the test numbers, because test 4 was read from files (difference exactly 0, checked).
  - Training/CV of v1–v3 used targets rounded by ≤ 1e-4 dex, which is negligible against MAE ~0.13 dex.

## Known limits of the method (from the review, stated honestly)
- **CV stacked T_r is slightly optimistic.** The stacker in CV is not nested: the base-model OOF rows it is fit on were
  produced by models that saw the evaluation fold. The unbiased number is test 5 (0.1235 vs CV 0.1225, so the effect is
  small).
- **The stacker's inputs differ between training and use.** It is trained on repeat-0 OOF predictions (one seed, 80 % of
  the data) but applied to 3-seed averages of models trained on 100 %. On test 5 stacking still helps (0.124 vs 0.133).
- **The speedup column in `results/test5_metrics.csv` uses the v4 inference time for every row.** Per-model timings
  are in `results/test5_metrics.md` (`src/report_v4.py`). Inference is < 0.4 ms against a 56 ms ODE, so the rows differ
  by < 1 %.
- **The prereg was not committed before the test was opened.** It was written to `docs/PREREG_v4.md` before the run
  (log order: `logs/exp4_core.log`, then the prereg, then `logs/eval_test5.log`). The first commit containing it comes
  after the test.
- **Physics and range:** the same fixed physics (e = 0.98, b0 = 0, q = 0.4, μ_s = 0.12, v_S = 1, p = 2, N = 20 000) and
  the same parameter box. Extrapolation was checked on CV only, in v3, with an error 1.2–2.5× larger outside the box.
- No industrial claims.

## Feedback item "f < 1 %": N = 40 000 check (`src/nscan.py`, `results/nscan.csv`)
Question: is the T_r(3000) error for weak freezing a model miss, or DSMC finite-N seed noise?
- Sets: 150 new Sobol sets (5607..7606, never used anywhere), picked by the v4 PREDICTION 0.05 % < f ≤ 1 % (no DSMC labels
  used). Each set was run with 5 seeds at N = 20 000 and at N = 40 000.
- Physics as in TASK, only N changes. These runs are used for this check only; nothing was trained on them.
- Seed noise = error of predicting a run by the mean of the other 4 seeds of the same set, divided by √1.25.

| regime (set mean f, N = 20 000) | sets | seed noise N = 20k | seed noise N = 40k | v4 error N = 20k | v4 error N = 40k |
|---|---|---|---|---|---|
| 0 < f ≤ 0.1 % | 31 | 0.137 | 0.096 | 0.155 | 0.128 |
| 0.1 < f ≤ 1 % | 115 | 0.071 | 0.050 | 0.086 | 0.067 |

T_r values are log10 T_r(3000) MAE in dex.

- **The seed noise drops by ×0.70–0.71 when N doubles, which is exactly 1/√2.** It is finite-N noise of the DSMC itself:
  T_r(3000) here is set by a few tens of fast rotators.
- **The v4 error drops with it, by 17–22 %, without retraining.** The model did not get better; the DSMC "truth" it
  is compared against got cleaner. A rough split of the error into noise and model, in quadrature (model² ≈ error² − noise²),
  gives:
  - 0 < f ≤ 0.1 %: model part ≈ 0.07 dex at 20k and ≈ 0.085 at 40k;
  - 0.1–1 %: model part ≈ 0.045 dex at both N.

  So at N = 20 000 the seed noise is the larger part of the error. At N = 40 000 the model's own part is about as large
  as the noise. The weak-freezing error is therefore partly noise in the DSMC truth and partly a real model miss of about
  0.05–0.08 dex, and doubling N would not remove that part.
- **No systematic N effect.** The set-mean log10 T_r(3000) shifts by +0.004 ± 0.015 and +0.006 ± 0.005 dex between N = 40k and 20k,
  and the mean f is the same. So the N = 20 000 labels are not biased, only noisier.
- **The selection is easier than test 5.** It used predicted f > 0.05 %, so the noisiest near-zero sets are left out,
  and the absolute errors are lower than in the test-5 regime table.
- **Cost:** DSMC median 10.8 s at N = 20k and 21.4 s at N = 40k. N = 40 000 labels would cut the label noise only by
  √2 (×0.71) at twice the dataset cost. Since the model is trained with an MAE loss on 5 seeds per set, the gain is
  doubtful.
- **Details of the analysis:**
  - Regimes are binned by the noisy N = 20 000 set mean f.
  - 4 of the 150 picked sets had a set mean f > 1 % and are only in the "all picked" row.
  - `model_vs_setmean` in `results/nscan.csv` uses a 5-seed mean that includes the run itself, so it still carries
    about σ/√5 of noise.

## Feedback analyses redone on the v4 data (CV only, 5207 sets; `exp4.py base|screen|extrap|lcurve|importance`)
| analysis | v3 (2407 sets) | v4 (5207 sets) |
|---|---|---|
| theory alone, f / T_r | 4.84 pp / 2.23 dex | 4.90 pp / 2.21 dex |
| boosting on params only | 2.10 pp / 0.198 dex | 1.32 pp / 0.165 dex |
| final ensemble (v4: tuned + gate) | 0.227 pp / 0.147 dex | 0.174 pp / 0.122 dex |
| screening AUC (logistic, params + theory) | 1.000 | 1.000; DSMC time skipped 30 / 38 / 52 % at 0.1 / 1 / 10 % |
| extrapolation error vs interpolation | ×1.2–2.5 | ×1.7–2.3 (still 4–11× below the theory) |
| learning curve, f (params + theory) | 0.35 pp at 1925 sets | 0.33 pp at 2000, 0.25 pp at 4165 sets (still falling) |
| feature families (T_r, model with DSMC start t ≤ 10) | T_r(t) ≫ K(t) ≈ theory | same: T_r(t) 2.16, theory 0.48, K(t) 0.46, params 0.16 dex |

## TASK hypothesis on the v4 data (`src/history_v4.py`, `results/cv_history.csv`, `figs/history_v4.png`)
The hypothesis is about the information in the observed DSMC start, not about the v4 model (which uses no DSMC). It is
tested with the v1 protocol on the v4 data: the same boosting for every input set, grouped CV 5 × 3, 5207 sets, test 5
not used. Observables: T_t, T_r, f(t), K(t).

| inputs (DSMC start t ≤ 10) | f MAE [pp] | T_r MAE [dex] |
|---|---|---|
| params only (M0) | 1.317 | 0.165 |
| last T_t, T_r + params (M1-T) | 0.407 | 0.124 |
| last 4 observables + params (M1) | 0.295 | 0.114 |
| history of 4 observables + params (M2) | 0.280 | 0.115 |
| params + theory (v4 inputs, no DSMC) | 0.240 | 0.131 |
| + last state of the DSMC start | 0.200 | 0.113 |
| + history of the DSMC start | 0.197 | 0.114 |

Results:
- **Shape of the spin distribution:** f(t) and K(t) cut the f error by 27 % against the two temperatures.
- **History vs last state, for f:** −0.015 pp at t ≤ 10 (better in 14/15 splits) and −0.055 pp at t ≤ 1 (13/15).
- **History vs last state, for T_r:** no gain (better in 4/15 and 1/15 splits).
- **Verdict:** the hypothesis holds for f and not for T_r, the same as in v1.
- **With the theory:** the history adds nothing over the last state (better in 4–9/15 splits). The DSMC start up to
  t = 10 still helps a bit: f −17 %, T_r −14 %, better in 15/15 splits. It costs the speed, though: ~3× instead of
  ~200×. The v4 final model without DSMC gives 0.174 pp / 0.122 dex.

## Curves T_t(t), T_r(t) (TASK optional item; `src/curves_v4.py`, `results/curves_*.csv`, `figs/curves_v4.png`)
- **What is forecast.** The whole cooling curve from t ≈ 1 to 3000, at 23 output times, without DSMC.
- **Model** (`models/v4_curves.joblib`, 342 MB, not in git: rebuilt in ~1 min by `curves_v4.py test`). At each time, boosting predicts the correction to the fast theory, separately for log10 T_t and log10 T_r.
  Inputs are the v4 inputs. Settings were fixed in advance, with no tuning.
- **Claim written before the test-5 check:** `docs/PREREG_v4.md`, addendum, committed before the run. Test 5 had not
  been used for curves before.

| log10 MAE [dex] | t = 1 | 10 | 100 | 1000 | 3000 | mean over 23 times | within ×2 |
|---|---|---|---|---|---|---|---|
| T_r: theory alone | 0.006 | 0.048 | 0.599 | 1.717 | 2.189 | 0.720 | |
| **T_r: theory + ML** | 0.003 | 0.007 | 0.029 | 0.092 | 0.134 | **0.040** | 97 % |
| T_t: theory alone | 0.001 | 0.002 | 0.033 | 0.070 | 0.078 | 0.032 | |
| **T_t: theory + ML** | 0.001 | 0.001 | 0.003 | 0.004 | 0.005 | **0.003** | 100 % |

Test 5, 2000 runs; CV gives the same numbers (0.042 / 0.003). The claim holds. The theory error grows from t ≈ 10, as
freezing sets in. The ML correction keeps T_r within ~×1.1 up to t = 100 and within ~×1.36 at t = 3000. The T_t error
stays below 1.2 % at all times.

At t = 3000 the curve model (0.134 dex) is slightly worse than the dedicated v4 T_r(3000) model (0.124), which also has
the GRU and the theory gate. For T_r(3000) use v4; the curves are for the history.

In the "no freezing" example (`figs/curves_v4.png`), the DSMC T_r stops falling after t ≈ 1000. Neither the theory nor
the curve model follows this fully. This is the same f = 0 case where v4 is weakest.

## Demo (`src/demo_v4.py`): parameters → forecast → comparison with the full DSMC
```
.venv/Scripts/python.exe v4/src/demo_v4.py --Tt0 100 --theta0 0.1 --mu_k 0.01 --seeds 5 --png v4/figs/demo_v4_weak.png
```
- The forecast uses no DSMC: fast theory, then the saved v4 model.
- The full DSMC is run only for the comparison, with several seeds in parallel (seed numbers never used in the dataset),
  because the model predicts the typical value and single runs scatter around it.
- Also printed: the expected error from test 5 for the predicted regime, the borderline warning, and a warning outside the training range.

Examples, against the mean of 5 DSMC seeds:

| example | DSMC f / T_r(3000) | v4 f / T_r(3000) | theory T_r(3000) | speedup |
|---|---|---|---|---|
| Table 3 run A of the paper: T_t(0)=100, θ0=0.1, μ_k=0.01 (weak freezing) | 0.171 % / 9.58e-4 | 0.206 % / 1.07e-3 (×1.11) | 2.6e-7 (×0.0003) | 126× |
| T_t(0)=500, θ0=0.3, μ_k=0.007 (strong freezing) | 56.9 % / 2.79 | 56.2 % / 2.56 (×0.92) | 1.75 (×0.62) | 263× |
| borderline set from test 5: T_t(0)=53.03, θ0=0.0143, μ_k=0.00573 (flag on, P = 0.33) | 0.002 % / 2.1e-6 (seeds: 2.5e-7 … 3.7e-5) | 0.002 % / 3.6e-6 (×1.71) | 2.6e-7 (×0.125) | 110× |

The paper's Table 3 gives 0.17 % and 9.5e-4 for run A. Speedups are for a single forecast and include the model's
first-call overhead. Figures: `figs/demo_v4_weak.png`, `figs/demo_v4.png`, `figs/demo_v4_borderline.png`. In the borderline example the 5 seeds with the same parameters span ×150 in T_r(3000): some follow the theory, some keep a few frozen rotators.

## Commands (from the project root; PowerShell: set `$env:GG_RUN_DIR="..."` first)
```
GG_RUN_DIR=v4/data/runs_test5 .venv/Scripts/python.exe v2/src/gen_dataset.py --sets 3207:3607 --seeds 5   # test 5
GG_RUN_DIR=v4/data/runs_ext   .venv/Scripts/python.exe v2/src/gen_dataset.py --sets 3607:5607 --seeds 5   # extension
.venv/Scripts/python.exe v4/src/theory_all.py --sets 3207:5607 --out v4/data/theory_fast_v4.npz
.venv/Scripts/python.exe v4/src/exp4.py tune --no-ext      # then tune --no-ext --round2  -> results/best_v4.json
.venv/Scripts/python.exe v4/src/exp4.py core               # CV of the final recipe -> results/cv_core.csv, oof_core.npz
.venv/Scripts/python.exe v4/src/eval_test5.py --dry-run    # code check on 400 extension sets (no test data)
.venv/Scripts/python.exe v4/src/eval_test5.py              # ONE-SHOT test 5 + models/v4_models.joblib (done 2026-11-15)
.venv/Scripts/python.exe v4/src/report_v4.py               # verify shipped model, per-model speedup, break-even, table, figs
.venv/Scripts/python.exe v4/src/exp4.py base               # then screen, extrap, lcurve, importance: feedback analyses on CV
.venv/Scripts/python.exe v4/src/history_v4.py             # TASK hypothesis (history vs last state) on the v4 data, CV
.venv/Scripts/python.exe v4/src/plots_v4.py                # figures v2_vs_v4, regimes, nscan, curves, ladder, analyses
.venv/Scripts/python.exe v4/src/curves_v4.py cv            # then: curves_v4.py test (curves on test 5) + plots_v4.py
.venv/Scripts/python.exe v4/src/nscan.py select           # then: GG_NSCAN_N=40000 ... nscan.py gen --N 40000 (and 20000); nscan.py analyze
```
Raw DSMC runs are not in the git repository; the commands above regenerate them (fixed seeds).

## Requires
v2 code (`../v2/src`), v3 code, data and the shipped model (`../v3/src`, `../v3/data`, `../v3/models/v3_models.joblib`),
and the v1 runs `../data/runs`.
