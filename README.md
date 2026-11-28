<div align="center">

# Kinetra AI

### Physics-informed machine learning for rotational freezing in granular gases

**Imran Alishirov · Aisultan Sharden · Natan Litvinov**<br>
NIS Nauryzbay Almaty · KIMEP AI Challenge 2026 · Mathematics & Physics

| **211×** | **89%** | **×1.33** | **25×** | **26,035** |
|:---:|:---:|:---:|:---:|:---:|
| faster than the simulation | forecasts within ×2<br>(theory alone: 46%) | typical T<sub>r</sub>(3000) error<br>(theory alone: ×155) | smaller frozen-fraction error<br>(0.157 vs 4.0 pp) | DSMC simulations<br>to learn from |

[**Poster (A0, PDF)**](materials/Kinetra_AI_poster_A0.pdf) · [**Presentation (PDF)**](materials/Kinetra_AI_presentation.pdf) · [**Run the demo**](#live-demo) · [**Source paper**](paper.pdf)

</div>

---

## The problem

When rough grains with speed-dependent friction cool down, a few fast spinners **freeze**: they keep rotating while the rest of the gas slows down. In one typical run, **0.17% of the grains hold 96% of all spin energy**.

The standard two-temperature theory assumes a single group of grains. It cannot see the spinners, so it gets the rotational temperature wrong by **2–5 orders of magnitude** exactly where freezing happens. The exact simulation (DSMC, 20,000 grains, every collision) gets it right, but needs about **12 s per case**. Scanning 10,000 cases would take about 33 hours.

**Question:** can ML give fast forecasts that stay accurate where the theory fails, and tell us when not to trust them?

## How Kinetra AI works

<p align="center"><img src="poster/figs/fig_pipeline.png" width="850" alt="Pipeline: 3 inputs, physics theory, ML ensemble, forecast"></p>

1. **Input:** three numbers — the start temperature T<sub>t</sub>(0), the spin ratio θ<sub>0</sub> = T<sub>r</sub>(0)/T<sub>t</sub>(0), and the kinetic friction μ<sub>k</sub>.
2. **Physics:** the two-temperature theory equations are solved in 0.056 s. They give the curves T<sub>t</sub>(t), T<sub>r</sub>(t) and 26 physics features.
3. **ML ensemble:**
   - Gradient boosting (scikit-learn `HistGradientBoosting`) reads the features.
   - A GRU network (PyTorch, ~20k parameters) reads the whole theory curve.
   - Each is trained with 3 seeds, and the results are averaged.
4. **Gate + stacker:**
   - A classifier estimates P(freeze).
   - A stacked model blends theory and ML for T<sub>r</sub>(3000).
5. **Output:** the frozen fraction f(3000) and T<sub>r</sub>(3000), plus a **borderline warning** when 0.1 < P(freeze) < 0.9. In that range the outcome of a single simulation is partly random.

**Key idea:** the theory supplies the physics and the speed; ML learns only the theory's error.

## Data and honest validation

- **26,035 DSMC simulations:** 5,207 parameter sets × 5 random seeds, about 106 CPU-hours on a home PC.
  - Sampling: log-Sobol design over T<sub>t</sub>(0) ∈ [1, 10⁴], θ<sub>0</sub> ∈ [0.01, 1], μ<sub>k</sub> ∈ [0.003, 0.03].
  - Fixed: e = 0.98, q = 0.4, μ<sub>s</sub> = 0.12, v<sub>S</sub> = 1, N = 20,000.
- **Simulation code:** the code of the source paper is used unchanged (only logging added). It reproduces Table 3 of the paper.
- **No leakage:** data is split **by parameter set**, so all seeds of a set stay on one side.
- **Tuning and testing:**
  - Settings were tuned by 5-fold cross-validation only.
  - Expected results were **written down before testing** ([`v4/docs/PREREG_v4.md`](v4/docs/PREREG_v4.md)).
  - The **2,000-run test set was opened once**.
  - Errors are reported with 95% bootstrap confidence intervals.

## Results (2,000 unseen test runs)

<p align="center"><img src="poster/figs/fig_hero.png" width="850" alt="Predicted vs simulated Tr(3000): theory alone vs our model"></p>

| model | frozen-fraction error, pp | T<sub>r</sub>(3000) error, dex | within ×2 | speed-up |
|---|---|---|---|---|
| physics theory alone | 4.006 | 2.189 | 46% | 213× |
| ML on the 3 parameters only | 1.23 | 0.170 | | |
| **Kinetra AI (physics + ML)** | **0.157** (95% CI 0.118–0.198) | **0.124** (0.103–0.145) | **89%** | **211×** |

- **Physics + ML beats both alone:** 25× lower f error than the theory, 8× lower than pure ML.
- **Close to the noise floor:** our error is close to the scatter between the simulation's own random seeds.
- **Honest about uncertainty:**
  - 9% of runs get the borderline flag.
  - On the other 91%, 96% of forecasts are within ×2 of the simulation (error 0.071 dex).
- **Whole cooling curve, no simulation:** averaged over time, the T<sub>r</sub>(t) error is 18× smaller than the theory's.
- **Hypothesis test:** we asked whether the early history of a simulation predicts the future better than its current state.
  - History helps for f (better in 14 of 15 splits) but not for T<sub>r</sub>.
  - Once the theory is an input, the simulation adds almost nothing. So the final model needs no simulation at all.

<p align="center"><img src="poster/figs/fig_ladder.png" width="760" alt="Error ladder: theory, ML on parameters, physics + ML"></p>

### Four versions, each checked on a new test set

| version | what changed | f error | T<sub>r</sub> error | speed-up |
|---|---|---|---|---|
| v1 | ML on an early DSMC fragment | 0.337 pp | 0.140 dex | 2.7× |
| v2 | + GRU ensemble | 0.241 pp | 0.128 dex | 2.0× |
| v3 | fast theory replaces the DSMC fragment | 0.210 pp | 0.131 dex | 209× |
| **v4** | **2× more data + borderline flag** | **0.157 pp** | **0.124 dex** | **211×** |

## Live demo

Move three sliders, get a forecast in about 0.1 s, then press **Run DSMC** and watch the real simulation check it.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements-ml.txt -r requirements-demo.txt
python -m streamlit run v4/src/demo_web.py          # web demo (browser)
python v4/src/demo_v4.py --Tt0 100 --theta0 0.1 --mu_k 0.01 --seeds 1   # terminal demo
```

For the conference we use an **offline portable build**: Python and all packages in one folder, started with `START_DEMO.bat` (web) or `START_TERMINAL.bat` (terminal). It is built by [`poster/src/build_portable.py`](poster/src/build_portable.py).

## Repository map

| path | what it is |
|---|---|
| [`v4/`](v4/) | **final model**: training, evaluation on test 5, demo ([`v4/README.md`](v4/README.md)) |
| [`v3/`](v3/), [`v2/`](v2/), [`src/`](src/) | earlier versions (v3, v2, v1), kept unchanged for comparison |
| [`physica_a.submission/`](physica_a.submission/) | DSMC simulation and theory code of the source paper (physics unchanged) |
| [`poster/`](poster/) | poster, figure scripts, portable demo builder |
| [`materials/`](materials/) | poster and presentation PDFs |
| [`docs/`](docs/) | plan and stage-by-stage notes; [`docs/ru/`](docs/ru/) has the Russian versions |
| [`report/`](report/) | full technical report with every figure explained (in Russian) |

## Limitations

- Free cooling only.
- e, q and μ<sub>s</sub> are fixed.
- The data is synthetic, with N = 20,000 grains.
- The error grows to ×1.7–2.3 outside the training range.
- Real powders, dense mixtures and industrial equipment need separate experimental validation.

## References

1. O. Herbst, M. Huthmann, A. Zippelius, *Granular Matter* 2 (2000) 211–219.
2. N.V. Brilliantov, T. Pöschel, *Kinetic Theory of Granular Gases*, OUP, 2004.
3. P.K. Haff, *J. Fluid Mech.* 134 (1983) 401–430.
4. G.A. Bird, *Molecular Gas Dynamics and the Direct Simulation of Gas Flows*, Clarendon, 1994.
5. T.A. Tazhimov, A.R. Sharden, I.T. Alishirov, *Rotational freezing and history-dependent relaxation in a dilute granular gas with velocity-dependent Coulomb–Amontons friction*, SSRN preprint 7557198.
6. O.R. Walton, in: *Particulate Two-Phase Flow*, Butterworth-Heinemann, 1993, 884–911.
7. F. Pedregosa et al., Scikit-learn, *JMLR* 12 (2011) 2825–2830.
8. A. Paszke et al., PyTorch, *NeurIPS* 32 (2019) 8024–8035.
