"""v4 demo:  parameters  ->  fast two-temperature theory (~0.05 s)  ->  v4 forecast of f(3000), T_r(3000)  ->  full DSMC.

No DSMC is needed for the forecast. The saved v4 model (v4/models/v4_models.joblib, the model evaluated on test 5).
The full DSMC is only for the comparison. It is run with several seeds in parallel, because the model predicts the
typical value for the parameters, and a single DSMC run scatters around it (seed noise; large for weak freezing).
Expected error = test-5 mean absolute error of v4 for runs whose PREDICTED f falls in the same regime.
T_r(3000) is the value at t = 3000, not a limit.

Usage: python v4/src/demo_v4.py --Tt0 500 --theta0 0.3 --mu_k 0.007 [--seeds 3] [--no-full] [--png v4/figs/demo_v4.png]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
sys.stdout.reconfigure(errors='replace')
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import fast_theory  # noqa: E402
from gen_dataset import FIXED, N_PART, TMAX, touts, BOUNDS, Model, dsmc  # noqa: E402
from eval_test5 import V4  # noqa: E402

BORDER = (0.1, 0.9)       # borderline flag on the gate probability P(f > 0), chosen by the team, fixed in advance
SEED0 = 900_000_000          # demo seeds: never used by the dataset (dataset seeds = 1000 * set_id + k, set_id < 8000)
REG = [('f = 0', 0, 0), ('0 < f <= 1 %', 1e-12, 0.01), ('1 % < f <= 10 %', 0.01 + 1e-12, 0.1), ('f > 10 %', 0.1 + 1e-12, 1.)]


def expected_error(f_pred):
    """test-5 MAE of v4 for runs with predicted f in the same regime (f_pred < 5e-4 counts as f = 0)."""
    P = pd.read_csv(C.RES / 'test5_predictions.csv'); P = P[P.model == 'v4 final (stacked)']
    fp = np.where(P.f_pred < 5e-4, 0, P.f_pred); x = 0 if f_pred < 5e-4 else f_pred
    for name, lo, hi in REG:
        if lo <= x <= hi:
            k = (fp >= lo) & (fp <= hi)
            return name, float(np.abs(P.y_pred - P.y_true)[k].mean()), float(100 * np.abs(P.f_pred - P.f_true)[k].mean()), int(k.sum())


def run_dsmc(args):
    Tt0, th0, mk, seed = args
    M = Model(mu_k=mk, **FIXED); t0 = time.perf_counter()
    out = dsmc(M, Tt0, th0 * Tt0, TMAX, N=N_PART, seed=seed, touts=touts(), extra=True)
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Tt0', type=float, default=500.); ap.add_argument('--theta0', type=float, default=0.3)
    ap.add_argument('--mu_k', type=float, default=0.007); ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--no-full', action='store_true'); ap.add_argument('--png', default=str(C.FIGS / 'demo_v4.png'))
    a = ap.parse_args()
    for k, v in (('Tt0', a.Tt0), ('theta0', a.theta0), ('mu_k', a.mu_k)):
        lo, hi = BOUNDS[k]
        if not lo <= v <= hi:
            print(f'WARNING: {k}={v} is outside the training range [{lo}, {hi}]: extrapolation, the forecast is not reliable')
    print(f'parameters: T_t(0)={a.Tt0:g}, theta0={a.theta0:g}, mu_k={a.mu_k:g}; fixed: {FIXED}, N={N_PART}')

    t0 = time.perf_counter(); m = V4(joblib.load(C.OUT / 'models' / 'v4_models.joblib')); t_load = time.perf_counter() - t0
    meta = pd.DataFrame(dict(Tt0=[a.Tt0], theta0=[a.theta0], mu_k=[a.mu_k])); g = touts()
    lTt, lTr, t_ode = fast_theory.cool(a.Tt0, a.theta0, a.mu_k, g, FIXED)
    t1 = time.perf_counter(); out = m.predict(meta, lTt[None], lTr[None]); t_ml = time.perf_counter() - t1
    cost = t_ode + t_ml
    f_hat, y_hat, p = float(out['f'][0]), float(out['y_stacked'][0]), float(out['p_freeze'][0])
    reg, eT, eF, nreg = expected_error(f_hat)
    border = BORDER[0] < p < BORDER[1]
    if border:     # expected T_r error for flagged runs on test 5 (results/borderline.csv, src/borderline_v4.py)
        b = pd.read_csv(C.RES / 'borderline.csv').set_index('data').loc['test 5 (400 sets)']
        eT, nreg, reg = float(b.Tr_mae_flagged), int(b.flagged), 'borderline flag'
    print(f'\nFORECAST (no DSMC): theory ODE {t_ode*1e3:.0f} ms + model {t_ml*1e3:.1f} ms = {cost:.3f} s   (model load {t_load:.1f} s, once)')
    print(f'  P(particles still frozen at t=3000) = {p:.2f}')
    print(f'  {"theory alone":14s} T_r(3000) = {10**lTr[-1]:.3e}')
    print(f'  {"v4":14s} f(3000) = {100*f_hat:.3f} %   T_r(3000) = {10**y_hat:.3e}')
    print(f'  expected error (test 5, "{reg}", {nreg} runs): f +-{eF:.3f} pp, T_r +-{eT:.3f} dex (x{10**eT:.2f})')
    if border:
        print(f'  WARNING: borderline regime (0.1 < P = {p:.2f} < 0.9). Whether particles freeze is random in the DSMC itself:\n'
              f'  for these parameters some seeds freeze and some do not, so T_r(3000) of a single run can differ from the\n'
              f'  forecast by orders of magnitude. The forecast is a typical value, not a single-run prediction.')
    if a.no_full:
        return

    from concurrent.futures import ProcessPoolExecutor
    seeds = [SEED0 + k for k in range(a.seeds)]
    t2 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(a.seeds, max(1, (os.cpu_count() or 2) - 2))) as ex:
        res = list(ex.map(run_dsmc, [(a.Tt0, a.theta0, a.mu_k, s) for s in seeds]))
    t_wall = time.perf_counter() - t2
    fulls = [r[0] for r in res]; t_one = float(np.median([r[1] for r in res]))
    f_t = np.array([o[-1, 3] for o in fulls]); Tr_t = np.array([o[-1, 2] for o in fulls]); y_t = np.log10(Tr_t)
    print(f'\nFULL DSMC ({a.seeds} seeds, {t_one:.1f} s per run, {t_wall:.1f} s wall in parallel):')
    for s, fv, tv in zip(seeds, f_t, Tr_t):
        print(f'  seed {s}: f(3000) = {100*fv:.3f} %   T_r(3000) = {tv:.3e}')
    print(f'  mean      : f(3000) = {100*f_t.mean():.3f} %   T_r(3000) = 10^{y_t.mean():.3f} = {10**y_t.mean():.3e}'
          f'   (seed spread: f +-{100*f_t.std(ddof=1) if a.seeds > 1 else 0:.3f} pp, T_r +-{y_t.std(ddof=1) if a.seeds > 1 else 0:.3f} dex)')
    print(f'\nCOMPARISON with the DSMC mean:')
    print(f'  v4    : f error {100*(f_hat-f_t.mean()):+.3f} pp,  T_r x{10**(y_hat-y_t.mean()):.2f} ({y_hat-y_t.mean():+.3f} dex)')
    print(f'  theory: T_r x{10**(lTr[-1]-y_t.mean()):.3g} ({lTr[-1]-y_t.mean():+.3f} dex)')
    print(f'  speedup vs one full DSMC run: {t_one/cost:.0f}x (one forecast incl. first-call overhead; in batches the model takes ~0.4 ms per run)')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sys.path.insert(0, str(C.ROOT / 'src')); from plots import C as CL  # noqa: E402
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, o in enumerate(fulls):
        ax[0].loglog(o[1:, 0], o[1:, 1], c='0.7', lw=.8, label='$T_t$ full DSMC' if j == 0 else None)
        ax[0].loglog(o[1:, 0], o[1:, 2], c='0.2', lw=.8, alpha=.8, label=f'$T_r$ full DSMC ({a.seeds} seeds)' if j == 0 else None)
        ax[1].semilogx(o[1:, 0], 100 * o[1:, 3], c='0.2', lw=.8, alpha=.8, label=f'full DSMC ({a.seeds} seeds)' if j == 0 else None)
    ax[0].loglog(g[1:], 10 ** lTr[1:], c=CL['theory'], lw=1.3, ls='--', label='$T_r$ two-temperature theory (model input)')
    ax[0].loglog(g[1:], 10 ** lTt[1:], c=CL['theory'], lw=.9, ls=':', label='$T_t$ theory (model input)')
    xf = TMAX * 1.25
    ax[0].errorbar([xf], [10 ** y_hat], yerr=[[10 ** y_hat - 10 ** (y_hat - eT)], [10 ** (y_hat + eT) - 10 ** y_hat]], fmt='*', c=CL['hist'],
                   ms=13, mec='black', mew=.5, capsize=3, label=f'v4 forecast $T_r(3000)$ ± expected error ({t_one/cost:.0f}× faster)')
    ax[1].errorbar([xf], [100 * f_hat], yerr=[[min(eF, 100 * f_hat)], [eF]], fmt='*', c=CL['hist'], ms=13, mec='black', mew=.5, capsize=3,
                   label=f'v4 forecast f = {100*f_hat:.3f} % ± {eF:.3f} pp')
    fmin = min([100 * f_hat] + [100 * x for x in f_t if x > 0] or [1e-2])
    ax[1].set_yscale('log'); ax[1].set_ylim(max(fmin / 5, 1e-3), 150)    # log axis: weak freezing (0.1 %) stays visible
    ax[0].set_xlabel('t'); ax[1].set_xlabel('t'); ax[0].set_ylabel('temperature')
    ax[1].set_ylabel(r'share of particles with $\sigma|\omega|/2>v_S$ [%]')
    ax[0].legend(fontsize=7, frameon=False, loc='lower left'); ax[1].legend(fontsize=7, frameon=False, loc='best')
    fig.suptitle(f'v4 demo (no DSMC in the forecast): $T_t(0)$={a.Tt0:g}, θ0={a.theta0:g}, $μ_k$={a.mu_k:g}  |  DSMC mean: '
                 f'f={100*f_t.mean():.3f} %, $T_r(3000)$={10**y_t.mean():.2e}  |  v4: f={100*f_hat:.3f} %, $T_r(3000)$={10**y_hat:.2e}'
                 + (f'\nBORDERLINE regime, P(freezing) = {p:.2f}: the outcome of a single run is random' if border else ''), fontsize=8.5)
    Path(a.png).parent.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(a.png, dpi=150); print('plot:', a.png)


if __name__ == '__main__':
    main()
