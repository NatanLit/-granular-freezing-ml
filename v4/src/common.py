"""v4 shared data/feature code (copy of v3 common.py with new data paths). Reuses v2 modules (read-only).
 - train/val = all sets used so far: v1 runs 0..2006, spent tests 2007..2406 (v2), 2407..2806 (v3), 2807..3206 (v3b)
   + new training sets 3607..5606 (v4/data/runs_ext)  -> 5207 sets;
 - final test = new Sobol sets 3207..3606 (v4/data/runs_test5), loaded ONLY by eval_test5.py, once;
 - fast theory curves for all sets (v3/data/theory_fast*.npz, v4/data/theory_fast_v4.npz).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys
from pathlib import Path
import glob, json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; V2 = ROOT / 'v2'; V3 = ROOT / 'v3'; OUT = ROOT / 'v4'
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(V2 / 'src'))
import data  # noqa: E402  (v2 data module: load, features, observables, idx_at, tgrid, group_folds)
from models import metrics  # noqa: E402
from theory_baseline import f_maxwell  # noqa: E402

RES = OUT / 'results'; FIGS = OUT / 'figs'
TRAIN_DIRS = [(ROOT / 'data' / 'runs', V2 / 'data' / 'dataset_cache.npz'),
              (V2 / 'data' / 'runs_test2', V2 / 'data' / 'test2_cache.npz'),
              (V3 / 'data' / 'runs_test3', V3 / 'data' / 'test3_cache.npz'),
              (V3 / 'data' / 'runs_test4', V3 / 'data' / 'test4_cache.npz')]
EXT_DIR = (OUT / 'data' / 'runs_ext', OUT / 'data' / 'ext_cache.npz'); EXT_SETS = range(3607, 5607)
FRAG_DIRS = [V2 / 'data' / 'runs_frag', V2 / 'data' / 'runs_test2_frag']
TEST5_DIR, TEST5_SETS = OUT / 'data' / 'runs_test5', range(3207, 3607)
THEORY_FILES = [V3 / 'data' / 'theory_fast.npz', V3 / 'data' / 'theory_fast_test4.npz', OUT / 'data' / 'theory_fast_v4.npz']
NOTEST = 'test5 must not be loaded here'


def load_exact(run_dir, cache):
    """Same as v2 data.load, but the cache keeps meta at full float precision. v2 caches meta with DataFrame.to_json,
    which rounds to 10 decimal places: T_r(3000) ~ 1e-7 then changes by up to ~1e-4 dex, and a run loaded from files
    differs from the same run loaded from the cache. v4 uses its own caches (v4/data/exact/); v2/v3 caches are unchanged."""
    run_dir = Path(run_dir); cache = OUT / 'data' / 'exact' / Path(cache).name
    files = sorted(p for p in glob.glob(str(run_dir / 'set*_seed*.npz')) if not p.endswith('.tmp.npz'))
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if int(z['n']) == len(files):
            return pd.DataFrame(json.loads(str(z['meta']))), z['R']
    metas, outs = [], []
    for p in files:
        z = np.load(p); metas.append(json.loads(str(z['meta']))); outs.append(z['out'])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, n=len(files), meta=json.dumps(metas), R=np.stack(outs))
    return pd.DataFrame(metas), np.stack(outs)


def _sort(meta, R):
    o = np.lexsort((meta.seed_idx.values, meta.set_id.values))
    return meta.iloc[o].reset_index(drop=True), R[o]


def trainval(ext=True):
    """meta, R, f, y, groups for the train/val sets, sorted by (set, seed). ext=False: without the new v4 sets
    (3207 sets, used while the extension is still being generated)."""
    ms, Rs = [], []
    dirs = TRAIN_DIRS + ([EXT_DIR] if ext else [])
    for d, c in dirs:
        m, R = load_exact(d, c); ms.append(m); Rs.append(R)
    meta = pd.concat(ms, ignore_index=True); R = np.concatenate(Rs)
    meta, R = _sort(meta, R)
    assert not set(meta.set_id) & set(TEST5_SETS), NOTEST
    assert not meta.duplicated(['set_id', 'seed_idx']).any()
    if ext:
        assert set(EXT_SETS) <= set(meta.set_id) and (meta.groupby('set_id').size() == 5).all(), 'extension incomplete'
    f, y = data.targets(meta)
    return meta, R, f, y, meta.set_id.values


def test5():
    m, R = load_exact(TEST5_DIR, OUT / 'data' / 'test5_cache.npz')
    m, R = _sort(m, R)
    assert set(m.set_id) <= set(TEST5_SETS)
    f, y = data.targets(m)
    return m, R, f, y, m.set_id.values


def frag(meta, N, dirs, cache_tag):
    """Small-N fragments aligned row by row with meta (same set_id, seed_idx)."""
    ms, Rs = [], []
    for j, d in enumerate(dirs):
        m, R = load_exact(Path(d) / f'N{N}', f'{cache_tag}_N{N}_{j}.npz'); ms.append(m); Rs.append(R)
    fm = pd.concat(ms, ignore_index=True); FR = np.concatenate(Rs)
    key = dict(zip(zip(fm.set_id, fm.seed_idx), range(len(fm))))
    idx = np.array([key[(s, k)] for s, k in zip(meta.set_id, meta.seed_idx)])
    fm, FR = fm.iloc[idx].reset_index(drop=True), FR[idx]
    assert (fm.set_id.values == meta.set_id.values).all() and (fm.N == N).all()
    return fm, FR


# ---------------------------------------------------------------- theory
def theory(meta):
    """fast-theory log10 T_t, T_r curves on the output grid and ODE wall time, rows aligned with meta."""
    zs = [np.load(p) for p in THEORY_FILES if p.exists()]
    sid = np.concatenate([z['set_id'] for z in zs]); assert len(set(sid.tolist())) == len(sid)
    lTt, lTr, wall = (np.concatenate([z[k] for z in zs]) for k in ('lTt', 'lTr', 'wall'))
    row = dict(zip(sid.tolist(), range(len(sid))))
    ix = np.array([row[s] for s in meta.set_id.values])
    return lTt[ix], lTr[ix], wall[ix]


TH_T = (1., 10., 30., 100., 300., 1000., 3000.)   # theory curve sample times (theory needs no DSMC, any t allowed)


def theory_rich(Tt, Tr):
    """Columns from the whole theory curve (parameters only): log T_t, log T_r and Maxwell-tail f at TH_T,
    min over t of log(T_r/T_t) and the log-time where the theory T_r falls below vS-scale (f_maxwell < 1e-3)."""
    from gen_dataset import touts
    g = touts(); cols = []
    for t in TH_T:
        i = data.idx_at(g, t); cols += [Tt[:, i], Tr[:, i], f_maxwell(10 ** Tr[:, i])]
    fm = f_maxwell(10 ** Tr)
    below = fm < 1e-3; first = np.where(below.any(1), below.argmax(1), len(g) - 1)
    cols += [(Tr - Tt).min(1), np.log10(g[first] + 1e-2)]
    return np.column_stack(cols)


def theory_v2(Tt, Tr):
    """v2 parameter-only theory columns (same as v2 exp.theory_cols(..., with_fragment=False))."""
    return np.column_stack([Tt[:, -1], Tr[:, -1], f_maxwell(10 ** Tr[:, -1])])


def theory_frag(Tt, Tr, R, t_obs):
    """DSMC fragment minus theory at t_obs (as in v2)."""
    i = data.idx_at(data.tgrid(R), t_obs)
    return np.column_stack([Tt[:, i], Tr[:, i], np.log10(R[:, i, 1]) - Tt[:, i], np.log10(R[:, i, 2]) - Tr[:, i]])


def params(meta):
    return np.column_stack([np.log10(meta.Tt0.values), np.log10(meta.theta0.values), np.log10(meta.mu_k.values)])


def folds(groups, n_repeats=3):
    return list(data.group_folds(groups, 5, n_repeats, seed=0))
