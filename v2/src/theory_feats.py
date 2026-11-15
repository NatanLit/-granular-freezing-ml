"""v2: two-temperature theory trajectory from t=0 for every parameter set (needs only the parameters, no DSMC).
Used as extra input features ("theory prior"): log10 T_t, T_r of the theory on the same output grid, Maxwell-tail f.
Its cost (ODE wall time, measured) must be added to the prediction cost when these features are used.
Usage: python v2/src/theory_feats.py --sets 0:2407 [--workers 14]   -> v2/data/theory_t0.npz"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_dataset as g  # noqa: E402
import data  # noqa: E402


def job(s):
    Tt0, th0, mk = g.param_set(s)
    M = g.Model(mu_k=mk, **g.FIXED); grid = g.touts()
    t0 = time.perf_counter()
    t, y = M.cool(Tt0, th0 * Tt0, grid[-1], teval=grid)
    w = time.perf_counter() - t0
    assert len(t) == len(grid), (s, len(t))
    return s, np.log10(np.maximum(y[0], 1e-300)), np.log10(np.maximum(y[1], 1e-300)), w


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2)); a = ap.parse_args()
    sets = list(g.parse_range(a.sets)); t0 = time.time()
    with Pool(a.workers) as p:
        res = sorted(p.map(job, sets, chunksize=4))
    out = data.OUT / 'data' / 'theory_t0.npz'
    np.savez(out, set_id=np.array([r[0] for r in res]), lTt=np.stack([r[1] for r in res]), lTr=np.stack([r[2] for r in res]),
             wall=np.array([r[3] for r in res]), grid=g.touts())
    print(f'{len(res)} sets in {time.time()-t0:.0f}s, ODE wall median {np.median([r[3] for r in res]):.2f}s -> {out}', flush=True)
