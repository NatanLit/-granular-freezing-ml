"""v2 item 2: cheap early fragments with fewer particles (N = 5000, 2000), only up to t = 30.
Same parameter sets and seed indices as the full N=20000 runs; targets (f, T_r at t=3000) come from those full runs.
The fragment is an independent realization (seed = 1000*set + 500 + k), as it would be in real use: one runs ONLY
the small fragment and predicts the full-N outcome. Same output grid (touts <= 30) and logged observables as gen_dataset.
One file per run: <run-dir>/N{N}/set{ID:04d}_seed{k}.npz, existing files are skipped.

Usage: python v2/src/gen_fragments.py --sets 0:2007 --seeds 5 --N 5000,2000 --run-dir v2/data/runs_frag
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_dataset as g  # noqa: E402

T_FRAG = 30.


def frag_touts():
    t = g.touts()
    return t[t <= T_FRAG * (1 + 1e-9)]


def path_of(run_dir, N, s, k):
    return Path(run_dir) / f'N{N}' / f'set{s:04d}_seed{k}.npz'


def run_one(task):
    run_dir, N, s, k = task
    p = path_of(run_dir, N, s, k)
    if p.exists():
        return None
    Tt0, th0, mk = g.param_set(s)
    M = g.Model(mu_k=mk, **g.FIXED)
    seed = 1000 * s + 500 + k
    t0 = time.perf_counter()
    out = g.dsmc(M, Tt0, th0 * Tt0, T_FRAG, N=N, seed=seed, touts=frag_touts(), extra=True)
    lab = dict(set_id=s, seed_idx=k, seed=seed, N=N, Tt0=Tt0, theta0=th0, mu_k=mk, wall_s=time.perf_counter() - t0)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp.npz')
    np.savez(tmp, out=out, cols=np.array(g.COLS), meta=json.dumps(lab)); os.replace(tmp, p)
    return lab


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', required=True); ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--N', default='5000,2000'); ap.add_argument('--run-dir', required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    tasks = [(a.run_dir, int(N), s, k) for N in a.N.split(',') for s in g.parse_range(a.sets) for k in range(a.seeds)
             if not path_of(a.run_dir, int(N), s, k).exists()]
    tasks.sort(key=lambda x: -g.param_set(x[2])[0] * x[1])
    print(f'{len(tasks)} fragments to do, {a.workers} workers', flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for n, lab in enumerate(pool.imap_unordered(run_one, tasks, chunksize=4), 1):
            if lab and (n % 200 == 0 or n == len(tasks)):
                print(f'[{n}/{len(tasks)} {time.time()-t0:.0f}s] last: set{lab["set_id"]} N={lab["N"]} wall={lab["wall_s"]:.2f}s', flush=True)
    print(f'finished in {time.time()-t0:.0f}s', flush=True)
