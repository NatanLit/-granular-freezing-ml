# Kinetic theory and DSMC code for rough granular gases with velocity-dependent Coulomb–Amontons friction

Supplementary code for the article
*"Rotational freezing and history-dependent relaxation in a dilute granular gas with velocity-dependent
Coulomb–Amontons friction: a per-collision kinetic theory beyond mean field and its DSMC test"*
by T. A. Tazhimov, A. R. Sharden, I. T. Alishirov (Kazan National Research Technical University – KAI).

Every number, table and figure of the article is produced by the scripts below.
Units: m = σ = k_B = 1, n σ² = 1, I = q m σ²/4.

## Requirements
Python ≥ 3.10, `pip install -r requirements.txt` (numpy, scipy, matplotlib).

## Files
| file | content | article |
|---|---|---|
| `theory.py` | `Model` class: Walton impact rule + Stribeck friction μ(g); exact 1-D quadratures F1, F2; two-temperature ODEs; Monte Carlo check of the collisional rates | Eqs. (10)–(13), Table 1 |
| `dsmc2.py` | homogeneous DSMC (Bird acceptance–rejection, hard-sphere collision rate), optional stochastic thermostat | Sec. 6 |
| `walton_dsmc_check.py` | constant-friction version: closed-form F1, F2, bifurcation search, DSMC | Sec. 4 |
| `phase.py` | phase diagram μ1(e), μ2(e), R_c table, T_r(∞) check | Fig. 2, Table 2 |
| `driven.py` | exact steady-state curves h(T_t) of the heated gas | Fig. 6 |
| `run_const.py` | constant-friction cooling runs (writes `res.pkl`) | Fig. 3 |
| `run_cool.py` | Stribeck cooling: DSMC vs exact vs mean field (writes `cool.pkl`, `state_*.pkl`) | Figs. 4, 5 |
| `run_driven.py` | DSMC steady states from hot/cold initial conditions | Sec. 5.1 |
| `run_freeze.py` | history dependence of spin-selective freezing, identity tracking (writes `freeze.pkl`) | Table 3, Fig. 7 |
| `figs.py`, `fig7.py` | produce Figures 1–7 | |

## Reproduce everything
```bash
python3 theory.py        # Table 1 (Monte Carlo vs quadratures)
python3 phase.py         # Fig. 2 data, Table 2, T_r(inf) check
python3 run_const.py     # Fig. 3 data          (~1 min)
python3 run_cool.py      # Figs. 4, 5 data      (~1 min)
python3 driven.py        # Fig. 6 data
python3 run_driven.py    # Sec. 5.1 numbers     (~3 min)
python3 run_freeze.py    # Table 3, Fig. 7 data (~5 min)
python3 figs.py; python3 fig7.py   # Figures 1-7 (PDF)
```
Total wall time on a laptop: about 10 minutes. All random seeds are fixed.

## Notes
* `Model.F12(Tt, Tr)` returns the exact collision integrals (F1, F2) for any friction law; override `Model.mu` to use another law.
* `mc_brackets(model, Tt, Tr)` samples the collision rule directly and is independent of the quadratures.
* The DSMC time unit is set by n σ² = 1; the collision frequency ν = 4 n σ² sqrt(π T_t / m) is recovered to 0.2 %.

## License
MIT (see `LICENSE`). Please cite the article and this repository (see `CITATION.cff`).
