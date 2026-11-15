"""Two-temperature (Gaussian) theory baseline, theory.Model.cool:
  BT0: integrate from (Tt0, theta0*Tt0) at t=0 to t=3000            (one ODE per parameter set)
  BTr: restart from the DSMC fragment state (Tt, Tr)(t_obs) to 3000  (one ODE per run and t_obs)
f_theory: Maxwellian tail  P(sigma|w|/2 > vS) with <w_i^2> = Tr/I  (chi distribution, 3 dof).
Usage: python src/theory_baseline.py [--runs test|all] [--workers 14]   -> results/theory.csv"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.stats import chi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from gen_dataset import FIXED, TMAX  # noqa: E402
from theory import Model  # noqa: E402

I = FIXED['q'] / 4


def f_maxwell(Tr):
    """Fraction with |w| > 2 vS / sigma for isotropic Gaussian w with variance Tr/I per component."""
    return chi(3).sf(2 * FIXED['vS'] / np.sqrt(np.maximum(Tr, 1e-300) / I))


def cool_to(mu_k, Tt, Tr, duration):
    M = Model(mu_k=mu_k, **FIXED)
    t0 = time.perf_counter()
    t, y = M.cool(Tt, Tr, duration)
    return float(y[1, -1]), float(y[0, -1]), time.perf_counter() - t0


def job(args):
    key, mu_k, Tt, Tr, dur = args
    return key, cool_to(mu_k, Tt, Tr, dur)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='test', choices=['test', 'all'])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    meta, R = data.load(); grid = data.tgrid(R); sp = data.make_split(meta)
    sel = meta.set_id.isin(sp['test_sets']).values if a.runs == 'test' else np.ones(len(meta), bool)
    jobs = []
    for s, g in meta[sel].groupby('set_id'):
        r = g.iloc[0]; jobs.append((('t0', int(s)), r.mu_k, r.Tt0, r.theta0 * r.Tt0, TMAX))
    for ri in np.where(sel)[0]:
        for to in data.TOBS:
            i = data.idx_at(grid, to); t, Tt, Tr = R[ri, i, 0], R[ri, i, 1], R[ri, i, 2]
            jobs.append((('restart', int(ri), to), meta.mu_k.iloc[ri], Tt, Tr, TMAX - t))
    print(f'{len(jobs)} ODE solves', flush=True)
    res = {}
    t0 = time.time()
    with Pool(a.workers) as p:
        for n, (key, val) in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            res[key] = val
            if n % 1000 == 0:
                print(f'{n}/{len(jobs)} {time.time()-t0:.0f}s', flush=True)
    rows = []
    for ri in np.where(sel)[0]:
        Tr0, _, w0 = res[('t0', int(meta.set_id.iloc[ri]))]
        row = dict(set_id=int(meta.set_id.iloc[ri]), seed_idx=int(meta.seed_idx.iloc[ri]), Tr_BT0=Tr0, f_BT0=f_maxwell(Tr0), wall_BT0=w0)
        for to in data.TOBS:
            Trr, _, wr = res[('restart', int(ri), to)]
            row.update({f'Tr_BTr@{to:g}': Trr, f'f_BTr@{to:g}': f_maxwell(Trr), f'wall_BTr@{to:g}': wr})
        rows.append(row)
    out = data.OUT / 'results' / 'theory.csv'; out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'wrote {out} ({len(rows)} runs) in {time.time()-t0:.0f}s', flush=True)
