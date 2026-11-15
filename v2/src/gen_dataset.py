"""Resumable DSMC dataset generator (free cooling, Stribeck friction).
Fixed: e=0.98, b0=0, q=0.4, mu_s=0.12, vS=1, p=2, N=20000, tmax=3000.
Varied (log-uniform, scrambled Sobol, fixed seed): Tt0 in [1,1e4], theta0 in [0.01,1], mu_k in [0.003,0.03].
Set ids 0..6 = Table 3 parameter points A..G; ids >= 7 = Sobol points (prefix-stable: more sets keep old ids).
One file per run: data/runs/set{ID:04d}_seed{k}.npz, existing files are skipped.

Usage:  python src/gen_dataset.py --sets 7:27 --seeds 2          # sets 7..26, seed index 0..1
        python src/gen_dataset.py --sets 0:500 --seeds 4 --workers 14
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse, warnings, functools
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # project root; v2 lives inside it
sys.path.insert(0, str(ROOT / 'physica_a.submission'))
from theory import Model  # noqa: E402
from dsmc2 import dsmc  # noqa: E402

FIXED = dict(e=0.98, b0=0.0, q=0.4, mu_s=0.12, vS=1.0, p=2)
N_PART, TMAX = 20000, 3000.
BOUNDS = dict(Tt0=(1., 1e4), theta0=(0.01, 1.), mu_k=(0.003, 0.03))
TABLE3 = [(100., 0.1, 0.01), (100., 1.0, 0.01), (100., 0.01, 0.01), (1e4, 0.1, 0.01),
          (1., 0.1, 0.01), (100., 0.1, 0.003), (100., 0.1, 0.03)]  # A..G
SOBOL_SEED = 20261113
RUN_DIR = Path(os.environ.get('GG_RUN_DIR', ROOT / 'data' / 'runs'))
COLS = ['t', 'Tt', 'Tr', 'f', 'K', 'nstep', 'wall']


def touts():
    """Dense early grid (t<=30, for the observed fragment) + log grid to tmax. Output only, no RNG use."""
    early = np.logspace(-2, np.log10(30.), 61)
    late = np.logspace(np.log10(30.), np.log10(TMAX), 41)[1:]
    return np.concatenate([[0.], early, late])


@functools.lru_cache(maxsize=None)
def param_set(set_id):
    if set_id < len(TABLE3):
        return TABLE3[set_id]
    from scipy.stats import qmc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        u = qmc.Sobol(d=3, scramble=True, seed=SOBOL_SEED).random(set_id - len(TABLE3) + 1)[-1]
    lo = np.log10([BOUNDS[k][0] for k in ('Tt0', 'theta0', 'mu_k')])
    hi = np.log10([BOUNDS[k][1] for k in ('Tt0', 'theta0', 'mu_k')])
    return tuple(float(x) for x in 10 ** (lo + u * (hi - lo)))


def run_seed(set_id, k):
    return 1000 * set_id + k


def run_path(set_id, k):
    return RUN_DIR / f'set{set_id:04d}_seed{k}.npz'


def run_one(task):
    set_id, k = task
    path = run_path(set_id, k)
    if path.exists():
        return set_id, k, None
    Tt0, th0, mk = param_set(set_id)
    M = Model(mu_k=mk, **FIXED)
    t0 = time.perf_counter()
    out, v, w = dsmc(M, Tt0, th0 * Tt0, TMAX, N=N_PART, seed=run_seed(set_id, k), touts=touts(),
                     return_state=True, extra=True)
    wall = time.perf_counter() - t0
    I = FIXED['q'] / 4
    E = 0.5 * I * (w ** 2).sum(1); Es = np.sort(E)[::-1]
    n99 = int(np.searchsorted(np.cumsum(Es) / E.sum(), 0.99) + 1)
    lab = dict(set_id=set_id, seed_idx=k, seed=run_seed(set_id, k), Tt0=Tt0, theta0=th0, mu_k=mk, N=N_PART,
               f3000=float(out[-1, 3]), Tr3000=float(out[-1, 2]), Tt3000=float(out[-1, 1]), K3000=float(out[-1, 4]),
               n99=n99, wall_s=wall, nstep=int(out[-1, 5]))
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, out=out, cols=np.array(COLS), meta=json.dumps(lab))
    os.replace(tmp, path)
    return set_id, k, lab


def parse_range(s):
    a, b = s.split(':')
    return range(int(a), int(b))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', required=True, help='range a:b of set ids')
    ap.add_argument('--seeds', type=int, default=3, help='seed indices 0..n-1 per set')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True); (ROOT / 'logs').mkdir(exist_ok=True)
    tasks = [(s, k) for s in parse_range(a.sets) for k in range(a.seeds) if not run_path(s, k).exists()]
    tasks.sort(key=lambda x: -param_set(x[0])[0])  # hottest (most expensive) first, for load balance
    print(f'{len(tasks)} runs to do, {a.workers} workers', flush=True)
    t0 = time.time(); done = 0
    with Pool(a.workers) as p:
        for s, k, lab in p.imap_unordered(run_one, tasks):
            done += 1
            if lab:
                print(f'[{done}/{len(tasks)} {time.time()-t0:.0f}s] set{s} seed{k} Tt0={lab["Tt0"]:.3g} th0={lab["theta0"]:.3g} '
                      f'mu_k={lab["mu_k"]:.3g} f={100*lab["f3000"]:.2f}% Tr={lab["Tr3000"]:.2e} wall={lab["wall_s"]:.0f}s', flush=True)
    print(f'finished in {time.time()-t0:.0f}s', flush=True)
