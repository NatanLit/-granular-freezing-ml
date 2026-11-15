"""v2: fair timing of full-N runs vs small-N fragments (reviewer point: they were timed in different jobs under load).
For random train sets, each worker runs, back to back in ONE process: full N=20000 run to t=3000, then N=5000 and N=2000
fragments to t=30 (same output grid, extra logging on). Few workers (light load). Also records steps*N (hardware-free cost).
Wall time of the two-temperature ODE from t=0 is timed too (theory-feature cost).
Usage: python v2/src/bench_speed.py [--n-sets 40 --workers 4]   -> v2/results/bench_speed.csv"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_dataset as g  # noqa: E402
import gen_fragments as gf  # noqa: E402
import data  # noqa: E402

TOBS = (0.1, 0.3, 1., 3., 10., 30.)


def job(s):
    Tt0, th0, mk = g.param_set(s); M = g.Model(mu_k=mk, **g.FIXED); grid = g.touts(); rows = []
    for N, tmax, tout in ((20000, g.TMAX, grid), (5000, gf.T_FRAG, gf.frag_touts()), (2000, gf.T_FRAG, gf.frag_touts())):
        out = g.dsmc(M, Tt0, th0 * Tt0, tmax, N=N, seed=999_000 + s, touts=tout, extra=True)
        for to in TOBS:
            i = data.idx_at(tout, to)
            rows.append(dict(set_id=s, N=N, t_obs=to, wall=out[i, 6], steps=out[i, 5], full_wall=out[-1, 6] if N == 20000 else np.nan,
                             full_steps=out[-1, 5] if N == 20000 else np.nan))
    t0 = time.perf_counter(); M.cool(Tt0, th0 * Tt0, grid[-1], teval=grid); ode = time.perf_counter() - t0
    for r in rows:
        r['ode_wall'] = ode
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n-sets', type=int, default=40); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    sets = np.random.default_rng(7).choice(np.arange(7, 2007), a.n_sets, replace=False).tolist()
    t0 = time.time()
    with Pool(a.workers) as p:
        rows = sum(p.map(job, sets, chunksize=1), [])
    df = pd.DataFrame(rows)
    full = df[df.N == 20000].groupby('set_id')[['full_wall', 'full_steps']].first()
    df = df.join(full, on='set_id', rsuffix='_s')
    df['speedup'] = df.full_wall_s / df.wall
    df['speedup_stepsN'] = df.full_steps_s * 20000 / (df.steps * df.N)
    df.to_csv(data.OUT / 'results' / 'bench_speed.csv', index=False)
    agg = df.groupby(['N', 't_obs']).apply(lambda d: pd.Series(dict(median_ratio=d.speedup.median(), total_ratio=d.full_wall_s.sum() / d.wall.sum(),
                                                                     stepsN_median=d.speedup_stepsN.median())), include_groups=False)
    print(f'{len(sets)} sets in {time.time()-t0:.0f}s; ODE median {df.ode_wall.median():.2f}s; full run median {full.full_wall.median():.1f}s')
    print(agg.round(2).to_string())
