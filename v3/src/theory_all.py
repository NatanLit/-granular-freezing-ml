"""v3: fast two-temperature theory (fast_theory.FastModel, same physics) from t=0 for parameter sets, on the dataset
output grid. Stores log10 T_t, T_r curves and the measured ODE wall time per set (this cost is added to predictions).
Usage: python v3/src/theory_all.py --sets 0:2807 [--workers 1]  -> v3/data/theory_fast.npz
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'v2' / 'src'))
import fast_theory as ft  # noqa: E402
import gen_dataset as g  # noqa: E402

OUT = ROOT / 'v3' / 'data' / 'theory_fast.npz'


def job(s):
    Tt0, th0, mk = g.param_set(s)
    lTt, lTr, w = ft.cool(Tt0, th0, mk, g.touts(), g.FIXED)
    assert np.isfinite(lTt).all() and np.isfinite(lTr).all(), s
    return s, lTt, lTr, w


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', required=True); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=str(OUT)); a = ap.parse_args()
    sets = list(g.parse_range(a.sets)); t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as p:
            res = sorted(p.map(job, sets, chunksize=8))
    else:
        res = [job(s) for s in sets]
    np.savez(a.out, set_id=np.array([r[0] for r in res]), lTt=np.stack([r[1] for r in res]), lTr=np.stack([r[2] for r in res]),
             wall=np.array([r[3] for r in res]), grid=g.touts())
    print(f'{len(res)} sets in {time.time()-t0:.0f}s, ODE wall median {np.median([r[3] for r in res]):.3f}s -> {a.out}', flush=True)
