"""v3 demo:  parameters  ->  fast two-temperature theory (~0.05 s)  ->  ML forecast of f(3000), T_r(3000)  ->  full DSMC.

No DSMC is needed for the forecast. The saved v3 model (v3/models/v3_models.joblib, the model evaluated on test 4):
  ML      : GRU over the theory curve + boosting on parameters and theory features (mean of 3 seeds each)
  final   : the same f; T_r from the theory gate (stacking of ML, theory and P(freezing)): theory where nothing freezes
The full DSMC run is only for the comparison.

Usage: python v3/src/demo_v3.py --Tt0 500 --theta0 0.3 --mu_k 0.007 --seed 42 [--no-full] [--png v3/figs/demo_v3.png]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import fast_theory  # noqa: E402
from gen_dataset import FIXED, N_PART, TMAX, touts, BOUNDS, Model, dsmc  # noqa: E402
from eval_test4 import V3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Tt0', type=float, default=500.); ap.add_argument('--theta0', type=float, default=0.3)
    ap.add_argument('--mu_k', type=float, default=0.007); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-full', action='store_true'); ap.add_argument('--png', default=str(C.FIGS / 'demo_v3.png'))
    a = ap.parse_args()
    for k, v in (('Tt0', a.Tt0), ('theta0', a.theta0), ('mu_k', a.mu_k)):
        lo, hi = BOUNDS[k]
        if not lo <= v <= hi:
            print(f'WARNING: {k}={v} outside the training range [{lo}, {hi}] - extrapolation, forecasts are not reliable')
    t0 = time.perf_counter(); m = V3(joblib.load(C.OUT / 'models' / 'v3_models.joblib')); t_load = time.perf_counter() - t0
    meta = pd.DataFrame(dict(Tt0=[a.Tt0], theta0=[a.theta0], mu_k=[a.mu_k])); g = touts()
    lTt, lTr, t_ode = fast_theory.cool(a.Tt0, a.theta0, a.mu_k, g, FIXED)
    t1 = time.perf_counter(); out = m.predict(meta, lTt[None], lTr[None]); t_ml = time.perf_counter() - t1
    cost = t_ode + t_ml
    f_hat, y_ml, y_fin, p = float(out['f'][0]), float(out['y_ml'][0]), float(out['y_stacked'][0]), float(out['p_freeze'][0])
    print(f'parameters: Tt0={a.Tt0:g}, theta0={a.theta0:g}, mu_k={a.mu_k:g}; model load {t_load:.1f} s (once)')
    print(f'fast theory ODE {t_ode*1e3:.0f} ms, ML {t_ml*1e3:.0f} ms  -> forecast cost {cost:.3f} s')
    print(f'P(freezing at t=3000) = {p:.2f}')
    print(f'{"theory alone":32s} T_r(3000) = {10**lTr[-1]:.3e}')
    print(f'{"ML (theory + GRU + boosting)":32s} f = {100*f_hat:6.2f} %   T_r(3000) = {10**y_ml:.3e}')
    print(f'{"final (ML + theory gate)":32s} f = {100*f_hat:6.2f} %   T_r(3000) = {10**y_fin:.3e}')
    if a.no_full:
        return
    M = Model(mu_k=a.mu_k, **FIXED)
    t2 = time.perf_counter(); full = dsmc(M, a.Tt0, a.theta0 * a.Tt0, TMAX, N=N_PART, seed=a.seed, touts=g, extra=True)
    t_full = time.perf_counter() - t2
    f_true, Tr_true = full[-1, 3], full[-1, 2]
    print(f'{"full DSMC (truth)":32s} f = {100*f_true:6.2f} %   T_r(3000) = {Tr_true:.3e}   cost {t_full:.1f} s')
    print(f'  final forecast: error f {100*(f_hat-f_true):+.2f} pp, T_r x{10**y_fin/Tr_true:.2f}, speedup {t_full/cost:.0f}x')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sys.path.insert(0, str(C.ROOT / 'src')); from plots import C as CL  # noqa: E402
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(full[1:, 0], full[1:, 1], c='0.65', lw=1, label='$T_t$ full DSMC')
    ax[0].loglog(full[1:, 0], full[1:, 2], c='0.15', lw=1, label='$T_r$ full DSMC')
    ax[0].loglog(g[1:], 10 ** lTr[1:], c=CL['theory'], lw=1.2, ls='--', label='$T_r$ two-temperature theory (input)')
    ax[0].loglog(g[1:], 10 ** lTt[1:], c=CL['theory'], lw=0.8, ls=':', label='$T_t$ theory (input)')
    lab = f'forecast: $T_r$={10**y_fin:.2g} (×{10**y_fin/Tr_true:.2f}), {t_full/cost:.0f}× faster'
    ax[0].plot([TMAX * 1.2], [10 ** y_fin], '*', c=CL['extra'], ms=13, mec='white', label=lab)
    ax[1].semilogx(full[1:, 0], 100 * full[1:, 3], c='0.15', lw=1, label='full DSMC')
    ax[1].plot([TMAX * 1.2], [100 * f_hat], '*', c=CL['extra'], ms=13, mec='white',
               label=f'forecast: f={100*f_hat:.2f}% (error {100*(f_hat-f_true):+.2f} pp)')
    for x in ax:
        x.set_xlabel('t')
    ax[0].set_ylabel('temperature'); ax[1].set_ylabel(r'share with $\sigma|\omega|/2>v_S$ [%]')
    ax[0].legend(fontsize=6.5, frameon=False, loc='lower left'); ax[1].legend(fontsize=7, frameon=False, loc='best')
    fig.suptitle(f'v3 demo, no DSMC in the forecast: $T_t(0)$={a.Tt0:g}, θ0={a.theta0:g}, $μ_k$={a.mu_k:g}, seed {a.seed}  |  '
                 f'DSMC: f={100*f_true:.2f}%, $T_r(3000)$={Tr_true:.2e}', fontsize=9)
    Path(a.png).parent.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(a.png, dpi=150); print('plot:', a.png)


if __name__ == '__main__':
    main()
