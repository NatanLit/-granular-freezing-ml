"""Demo: early DSMC fragment -> ML forecast of f = n_f/N and T_r(3000) -> comparison with full DSMC.
Usage: python src/demo.py --Tt0 100 --theta0 0.1 --mu_k 0.01 [--seed 0] [--model models/best.joblib] [--no-full]
Fixed physics: e=0.98, b0=0, q=0.4, mu_s=0.12, vS=1, p=2, N=20000. T_r(3000) is the value at t=3000, not a limit."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from gen_dataset import FIXED, N_PART, TMAX, touts, BOUNDS  # noqa: E402
from theory import Model  # noqa: E402
from dsmc2 import dsmc  # noqa: E402


def fragment_features(bundle, Tt0, th0, mk, out_frag):
    """Pad the fragment with NaN beyond t_obs: any use of future data would produce NaN features (checked)."""
    g = touts(); R = np.full((1, g.size, 7), np.nan); R[0, :len(out_frag)] = out_frag
    meta = pd.DataFrame([dict(Tt0=Tt0, theta0=th0, mu_k=mk)])
    X = {}
    for tgt in ('f', 'Tr'):
        X[tgt], _ = data.features(meta, R, bundle['t_obs'], bundle[f'kind_{tgt}'])
        assert np.isfinite(X[tgt]).all(), 'feature uses data beyond t_obs'
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Tt0', type=float, default=100.); ap.add_argument('--theta0', type=float, default=0.1)
    ap.add_argument('--mu_k', type=float, default=0.01); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--model', default=str(data.OUT / 'models' / 'best.joblib'))
    ap.add_argument('--no-full', action='store_true'); ap.add_argument('--png', default=str(data.OUT / 'figs' / 'demo.png'))
    a = ap.parse_args()
    for k, v in (('Tt0', a.Tt0), ('theta0', a.theta0), ('mu_k', a.mu_k)):
        lo, hi = BOUNDS[k]
        if not lo <= v <= hi:
            print(f'WARNING: {k}={v} outside training range [{lo}, {hi}] — extrapolation')
    b = joblib.load(a.model); to = b['t_obs']
    M = Model(mu_k=a.mu_k, **FIXED); g = touts()
    t0 = time.perf_counter()
    frag = dsmc(M, a.Tt0, a.theta0 * a.Tt0, to, N=N_PART, seed=a.seed, touts=g[g <= to * (1 + 1e-9)], extra=True)
    t_frag = time.perf_counter() - t0
    t1 = time.perf_counter(); X = fragment_features(b, a.Tt0, a.theta0, a.mu_k, frag)
    f_hat = float(b['model_f'].predict(X['f'])[0]); Tr_hat = 10 ** float(b['model_Tr'].predict(X['Tr'])[0])
    t_pred = time.perf_counter() - t1
    print(f'fragment: DSMC to t_obs={to:g}: {t_frag:.1f} s;  prediction: {1e3*t_pred:.1f} ms')
    print(f'ML forecast:  f = {100*f_hat:.2f} %   T_r(3000) = {Tr_hat:.3e}')
    if a.no_full:
        return
    t2 = time.perf_counter()
    full = dsmc(M, a.Tt0, a.theta0 * a.Tt0, TMAX, N=N_PART, seed=a.seed, touts=g, extra=True)
    t_full = time.perf_counter() - t2
    assert np.array_equal(full[:len(frag), :5], frag[:, :5]), 'fragment must be the prefix of the full run'
    f_true, Tr_true = full[-1, 3], full[-1, 2]
    print(f'full DSMC:    f = {100*f_true:.2f} %   T_r(3000) = {Tr_true:.3e}   ({t_full:.1f} s)')
    print(f'error: f {100*(f_hat-f_true):+.2f} pp;  T_r factor {Tr_hat/Tr_true:.2f};  '
          f'speedup {t_full/(t_frag+t_pred):.1f}x (fragment time included)')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].loglog(full[1:, 0], full[1:, 1], c='0.6', lw=1, label='$T_t$ full DSMC')
    ax[0].loglog(full[1:, 0], full[1:, 2], c='C0', lw=1, label='$T_r$ full DSMC')
    ax[0].loglog(frag[1:, 0], frag[1:, 2], c='C1', lw=2.5, label=f'observed fragment (t ≤ {to:g})')
    ax[0].plot([TMAX], [Tr_hat], 'r*', ms=12, label='ML forecast $T_r(3000)$')
    ax[0].axvline(to, c='C1', ls=':'); ax[0].set_xlabel('t'); ax[0].set_ylabel('temperature'); ax[0].legend(fontsize=7)
    ax[1].loglog(full[1:, 0], np.maximum(100 * full[1:, 3], 1e-3), c='C0', label='full DSMC')
    ax[1].loglog(frag[1:, 0], np.maximum(100 * frag[1:, 3], 1e-3), c='C1', lw=2.5, label='observed fragment')
    ax[1].plot([TMAX], [max(100 * f_hat, 1e-3)], 'r*', ms=12, label='ML forecast f(3000)')
    ax[1].set_xlabel('t'); ax[1].set_ylabel(r'share with $\sigma|\omega|/2>v_S$ [%]'); ax[1].legend(fontsize=7)
    fig.suptitle(f'Tt0={a.Tt0:g}, θ0={a.theta0:g}, μk={a.mu_k:g}, seed {a.seed}', fontsize=9)
    Path(a.png).parent.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(a.png, dpi=150); print('plot:', a.png)


if __name__ == '__main__':
    main()
