"""v3: fast implementation of the SAME two-temperature theory as physica_a.submission/theory.py (Model.cool).
Physics is not changed: same mu(g), lambda(y), inner analytic x-integrals, brackets A, B, Gamma, LSODA with the same
rtol/atol. Only the outer y-integrals F1, F2 are computed differently: instead of two adaptive scipy.quad calls per
right-hand-side evaluation, one vectorized fixed rule (8-point Gauss-Legendre on log-spaced panels, y in [1e-4, 14]),
shared by F1 and F2. Log-spaced panels resolve the small scales (y ~ lambda, y ~ vS/s) at any temperature.
Accuracy vs the original is checked by `check` (brackets at random states, trajectories vs v2/data/theory_t0.npz).

Usage: python v3/src/fast_theory.py check [--n 200]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'physica_a.submission'))
from theory import Model  # noqa: E402  (original, unchanged)

_PANELS, _ORDER, _YLO, _YHI = 64, 8, 1e-4, 14.
_e = np.geomspace(_YLO, _YHI, _PANELS + 1)
_x, _w = np.polynomial.legendre.leggauss(_ORDER)
_a, _b = _e[:-1, None], _e[1:, None]
Y = ((_b - _a) / 2 * _x + (_a + _b) / 2).ravel()
W = ((_b - _a) / 2 * _w).ravel() * Y ** 3 * np.exp(-Y ** 2 / 2)   # weight y^3 exp(-y^2/2) folded in
SQ = np.sqrt(np.pi / 2)


class FastModel(Model):
    """Model with vectorized F12; everything else inherited from the original theory.Model."""
    def F12(s, Tt, Tr):
        l = s.lam(Y, Tt, Tr)                      # original lambda(y), vectorized (numpy)
        ok = l > 0
        lp = np.where(ok, l, 1.)
        xc = Y / lp; E = np.exp(-xc ** 2 / 2); r = lp / Y
        g1 = E + r * (SQ * erf(xc / np.sqrt(2)) - xc * E)
        g2 = E + r ** 2 * (2 - (xc ** 2 + 2) * E)
        return float(W @ np.where(ok, g1, 0.)), float(W @ np.where(ok, g2, 0.))


def cool(Tt0, theta0, mu_k, teval, fixed):
    """log10 T_t, log10 T_r on teval, wall time. Same call as v2 theory_feats (Model.cool from t=0)."""
    M = FastModel(mu_k=mu_k, **fixed)
    t0 = time.perf_counter(); _, y = M.cool(Tt0, theta0 * Tt0, teval[-1], teval=teval)
    w = time.perf_counter() - t0
    return np.log10(np.maximum(y[0], 1e-300)), np.log10(np.maximum(y[1], 1e-300)), w


def check(n):
    sys.path.insert(0, str(ROOT / 'v2' / 'src'))
    import gen_dataset as g
    rng = np.random.default_rng(0)
    # 1) brackets at random states over the whole range met in the data
    worst = 0.
    for _ in range(300):
        mk = 10 ** rng.uniform(np.log10(3e-3), np.log10(3e-2))
        Tt, Tr = 10 ** rng.uniform(-9, 4.5), 10 ** rng.uniform(-9, 4.5)
        a, b = Model(mu_k=mk, **g.FIXED).rhs_brackets(Tt, Tr), FastModel(mu_k=mk, **g.FIXED).rhs_brackets(Tt, Tr)
        worst = max(worst, max(abs(a[i] - b[i]) / max(abs(a[i]), 1e-300) for i in (0, 1)))
    # largest differences only at extreme states (T_r/T_t ~ 1e11), where adaptive quad of the original is the less
    # accurate one (checked against a piecewise high-precision quad: fast rule agrees to 1e-11 there)
    print(f'brackets A,B at 300 random states (T in 1e-9..3e4): max relative diff {worst:.1e}')
    # 2) trajectories vs the stored original ones (v2/data/theory_t0.npz)
    z = np.load(ROOT / 'v2' / 'data' / 'theory_t0.npz'); grid = g.touts()
    ids = rng.choice(len(z['set_id']), n, replace=False)
    dmax, walls, w_orig = 0., [], z['wall'][ids]
    for i in ids:
        s = int(z['set_id'][i]); Tt0, th0, mk = g.param_set(s)
        lTt, lTr, w = cool(Tt0, th0, mk, grid, g.FIXED); walls.append(w)
        dmax = max(dmax, np.abs(lTt - z['lTt'][i]).max(), np.abs(lTr - z['lTr'][i]).max())
    print(f'{n} sets: max |diff| of log10 T_t, T_r over the whole grid {dmax:.1e} dex; '
          f'ODE wall median {np.median(walls):.3f} s (original, stored: {np.median(w_orig):.2f} s)')
    return worst, dmax


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['check']); ap.add_argument('--n', type=int, default=200)
    a = ap.parse_args()
    check(a.n)
