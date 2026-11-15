"""Reproduce Table 3 regimes with the original dsmc_snap from run_freeze.py (file left untouched).
Usage: python src/run_regime.py --run A [--run B ...] | --all   [--workers 7]
Writes data/table3/<run>.npz and logs/table3_<run>.log; skips runs whose npz exists."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import ast, sys, time, json, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # project root; v2 lives inside it
SUB = ROOT / 'physica_a.submission'
sys.path.insert(0, str(SUB))
from theory import Model  # noqa: E402


def load_dsmc_snap():
    """Compile only the dsmc_snap function from run_freeze.py (module itself runs all regimes on import)."""
    tree = ast.parse((SUB / 'run_freeze.py').read_text(encoding='utf-8'))
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.FunctionDef) and n.name == 'dsmc_snap')]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SUB / 'run_freeze.py'), 'exec'), ns)
    return ns['dsmc_snap']


# label: (Tt0, theta0, mu_k, mu_s, vS, N, seed)  -- identical to run_freeze.runs
RUNS = {
    'A': (100., 0.1, 0.01, 0.12, 1.0, 20000, 0),
    'A2': (100., 0.1, 0.01, 0.12, 1.0, 40000, 3),
    'A3': (100., 0.1, 0.01, 0.12, 1.0, 20000, 7),
    'B': (100., 1.0, 0.01, 0.12, 1.0, 20000, 0),
    'C': (100., 0.01, 0.01, 0.12, 1.0, 20000, 0),
    'D': (1e4, 0.1, 0.01, 0.12, 1.0, 20000, 0),
    'E': (1., 0.1, 0.01, 0.12, 1.0, 20000, 0),
    'F': (100., 0.1, 0.003, 0.12, 1.0, 20000, 0),
    'G': (100., 0.1, 0.03, 0.12, 1.0, 20000, 0),
}


def run_one(lab):
    out_f = ROOT / 'data' / 'table3' / f'{lab}.npz'
    if out_f.exists():
        return lab, 'skipped'
    log = open(ROOT / 'logs' / f'table3_{lab}.log', 'w', buffering=1)
    Tt0, th0, mk, ms, vS, N, seed = RUNS[lab]
    log.write(f'start {lab}: Tt0={Tt0} th0={th0} mu_k={mk} N={N} seed={seed}\n')
    dsmc_snap = load_dsmc_snap()
    M = Model(e=0.98, b0=0.0, q=0.4, mu_k=mk, mu_s=ms, vS=vS, p=2)
    t0 = time.time()
    out, w, v, snaps = dsmc_snap(M, Tt0, th0 * Tt0, 3000., N=N, seed=seed, snap_at_Tt=[10., 1., 0.1])
    wall = time.time() - t0
    # post-processing copied from run_freeze.py (I = q m sigma^2/4 = 0.1)
    I = 0.1; E = 0.5 * I * (w ** 2).sum(1); Es = np.sort(E)[::-1]; c = np.cumsum(Es) / E.sum()
    n99 = int(np.searchsorted(c, 0.99) + 1); wn = np.linalg.norm(w, axis=1); nthr = int((0.5 * wn > vS).sum())
    frozen = set(np.argsort(-E)[:n99])
    ident = {}
    for Ts, (ts, ws, vs) in snaps.items():
        above = set(np.where(0.5 * np.linalg.norm(ws, axis=1) > vS)[0])
        ident[Ts] = (ts, len(above), len(above & frozen) / max(len(frozen), 1), len(above & frozen) / max(len(above), 1))
    kurt = float((w[:, 0] ** 4).mean() / (w[:, 0] ** 2).mean() ** 2)
    summ = dict(run=lab, N=N, seed=seed, f=nthr / N, nthr=nthr, n99=n99, Tr3000=float(out[-1, 2]), Tt3000=float(out[-1, 1]),
                K=kurt, tracked01=ident.get(0.1, (None, None, None, None))[2], wall_s=wall,
                ident={str(k): v for k, v in ident.items()})
    out_f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_f, out=out, w=w, summary=json.dumps(summ))
    log.write(json.dumps({k: v for k, v in summ.items() if k != 'ident'}) + '\n')
    log.write(f'done {lab} in {wall:.0f}s\n'); log.close()
    return lab, f'f={100*nthr/N:.2f}% n99={n99} Tr={out[-1,2]:.2e} K={kurt:.0f} [{wall:.0f}s]'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', choices=list(RUNS))
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    labs = list(RUNS) if a.all else (a.run or [])
    (ROOT / 'logs').mkdir(exist_ok=True)
    with Pool(min(a.workers, len(labs))) as p:
        for lab, msg in p.imap_unordered(run_one, labs):
            print(lab, msg, flush=True)
