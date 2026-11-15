"""v2 demo:  parameters (+ short DSMC fragment)  ->  forecast of f(3000), T_r(3000)  ->  comparison with the full DSMC.

Three forecasts from the saved v2 models (v2/models/v2_models.joblib), each with its own cost:
  1) no DSMC  : two-temperature theory ODE + boosting
  2) GRU t<=1 : DSMC fragment to t=1
  3) ensemble : DSMC fragment to t=10 + theory ODE (most accurate)
Fragments are cut from ONE DSMC run that is padded with NaN beyond each t_obs, so any use of future data would give NaN
(checked). The full run (same seed) must reproduce the fragment exactly (checked).

Usage: python v2/src/demo_v2.py --Tt0 500 --theta0 0.3 --mu_k 0.007 --seed 42 [--no-full] [--png v2/figs/demo_v2.png]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from gen_dataset import FIXED, N_PART, TMAX, touts, BOUNDS, Model, dsmc  # noqa: E402
from final_models import V2, theory_curve  # noqa: E402


def padded(frag, t_obs):
    """(1, n_grid, 7) array with the fragment up to t_obs and NaN after it."""
    g = touts(); R = np.full((1, g.size, 7), np.nan); i = data.idx_at(g, t_obs); R[0, :i + 1] = frag[:i + 1]
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Tt0', type=float, default=500.); ap.add_argument('--theta0', type=float, default=0.3)
    ap.add_argument('--mu_k', type=float, default=0.007); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-full', action='store_true'); ap.add_argument('--png', default=str(data.OUT / 'figs' / 'demo_v2.png'))
    a = ap.parse_args()
    for k, v in (('Tt0', a.Tt0), ('theta0', a.theta0), ('mu_k', a.mu_k)):
        lo, hi = BOUNDS[k]
        if not lo <= v <= hi:
            print(f'WARNING: {k}={v} outside the training range [{lo}, {hi}] - extrapolation, forecasts are not reliable')
    m = V2.load(); meta = pd.DataFrame(dict(Tt0=[a.Tt0], theta0=[a.theta0], mu_k=[a.mu_k]))
    g = touts(); M = Model(mu_k=a.mu_k, **FIXED)

    Tt, Tr, t_ode = theory_curve(a.Tt0, a.theta0, a.mu_k); Tt, Tr = Tt[None], Tr[None]
    t0 = time.perf_counter()
    frag = dsmc(M, a.Tt0, a.theta0 * a.Tt0, 10., N=N_PART, seed=a.seed, touts=g[g <= 10. * (1 + 1e-9)], extra=True)
    t_frag10 = time.perf_counter() - t0; t_frag1 = float(frag[data.idx_at(g, 1.), 6])

    fc = []
    t1 = time.perf_counter(); f, y = m.no_dsmc(meta, Tt, Tr); fc.append(('1) no DSMC: theory + ML', f[0], y[0], t_ode + time.perf_counter() - t1))
    t1 = time.perf_counter(); f, y = m.gru_t1(meta, padded(frag, 1.)); fc.append(('2) GRU, fragment t<=1', f[0], y[0], t_frag1 + time.perf_counter() - t1))
    t1 = time.perf_counter(); f, y = m.ens_t10(meta, padded(frag, 10.), Tt, Tr)
    fc.append(('3) ensemble, fragment t<=10', f[0], y[0], t_frag10 + t_ode + time.perf_counter() - t1))
    assert all(np.isfinite([x[1], x[2]]).all() for x in fc), 'a forecast used data beyond its t_obs'
    print(f'parameters: Tt0={a.Tt0:g}, theta0={a.theta0:g}, mu_k={a.mu_k:g}, seed {a.seed}; theory ODE {t_ode:.2f} s, fragment to t=10 {t_frag10:.1f} s')
    for name, f, y, c in fc:
        print(f'{name:30s} f = {100*f:6.2f} %   T_r(3000) = {10**y:.3e}   cost {c:5.1f} s')
    if a.no_full:
        return
    t2 = time.perf_counter(); full = dsmc(M, a.Tt0, a.theta0 * a.Tt0, TMAX, N=N_PART, seed=a.seed, touts=g, extra=True)
    t_full = time.perf_counter() - t2
    assert np.array_equal(full[:len(frag), :5], frag[:, :5]), 'fragment must be the prefix of the full run'
    f_true, Tr_true = full[-1, 3], full[-1, 2]
    print(f'{"full DSMC (truth)":30s} f = {100*f_true:6.2f} %   T_r(3000) = {Tr_true:.3e}   cost {t_full:5.1f} s')
    for name, f, y, c in fc:
        print(f'  {name:28s} error f {100*(f-f_true):+6.2f} pp   T_r x{10**y/Tr_true:5.2f}   speedup {t_full/c:5.1f}x')

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sys.path.insert(0, str(data.ROOT / 'src')); from plots import C  # noqa: E402
    cols = [C['theory'], C['extra'], C['hist']]; mk = ['*', 's', 'D']
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(full[1:, 0], full[1:, 1], c='0.65', lw=1, label='$T_t$ full DSMC')
    ax[0].loglog(full[1:, 0], full[1:, 2], c='0.15', lw=1, label='$T_r$ full DSMC')
    ax[0].loglog(g[1:], 10 ** Tr[0, 1:], c=C['theory'], lw=1, ls='--', label='$T_r$ two-temperature theory')
    ax[0].loglog(frag[1:, 0], frag[1:, 2], c=C['hist'], lw=3, alpha=0.8, label='observed fragment (t ≤ 10)')
    ax[1].semilogx(full[1:, 0], 100 * full[1:, 3], c='0.15', lw=1, label='full DSMC')
    ax[1].semilogx(frag[1:, 0], 100 * frag[1:, 3], c=C['hist'], lw=3, alpha=0.8, label='observed fragment')
    for (name, f, y, c), cl, mm, xs in zip(fc, cols, mk, (0.75, 1.0, 1.33)):   # small x offsets so markers do not hide each other
        lab = f'{name[3:]}: f={100*f:.1f}%, $T_r$={10**y:.2g} ({t_full / c:.1f}× faster)'
        ax[0].plot([TMAX * xs], [10 ** y], mm, c=cl, ms=11 if mm == '*' else 8, mec='white', label=lab)
        ax[1].plot([TMAX * xs], [100 * f], mm, c=cl, ms=11 if mm == '*' else 8, mec='white', label=lab)
    for x in ax:
        x.axvline(10, c=C['hist'], ls=':', lw=1); x.set_xlabel('t')
    ax[0].set_ylabel('temperature'); ax[1].set_ylabel(r'share with $\sigma|\omega|/2>v_S$ [%]')
    ax[0].legend(fontsize=6.5, frameon=False, loc='lower left'); ax[1].legend(fontsize=6.5, frameon=False, loc='best')
    fig.suptitle(f'v2 demo: $T_t(0)$={a.Tt0:g}, θ0={a.theta0:g}, $μ_k$={a.mu_k:g}, seed {a.seed}  |  '
                 f'DSMC: f={100*f_true:.2f}%, $T_r(3000)$={Tr_true:.2e}', fontsize=9)
    Path(a.png).parent.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(a.png, dpi=150); print('plot:', a.png)


if __name__ == '__main__':
    main()
