"""v3 shared data/feature code. Reuses v2 modules (read-only) and adds:
 - train/val = all 2407 sets used so far (v1 runs 0..2006 + v2 fresh test 2007..2406, which is now spent);
 - final test = new Sobol sets 2407..2806 (v3/data/runs_test3), loaded ONLY by eval_test3.py, once;
 - fast theory (v3/data/theory_fast.npz) and richer theory features from the whole theory curve.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; V2 = ROOT / 'v2'; OUT = ROOT / 'v3'
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(V2 / 'src'))
import data  # noqa: E402  (v2 data module: load, features, observables, idx_at, tgrid, group_folds)
from models import metrics  # noqa: E402
from theory_baseline import f_maxwell  # noqa: E402

RES = OUT / 'results'; FIGS = OUT / 'figs'
TRAIN_DIRS = [(ROOT / 'data' / 'runs', V2 / 'data' / 'dataset_cache.npz'),
              (V2 / 'data' / 'runs_test2', V2 / 'data' / 'test2_cache.npz')]
FRAG_DIRS = [V2 / 'data' / 'runs_frag', V2 / 'data' / 'runs_test2_frag']
TEST3_DIR, TEST3_FRAG = OUT / 'data' / 'runs_test3', OUT / 'data' / 'runs_test3_frag'
TEST3_SETS = range(2407, 2807)
THEORY = OUT / 'data' / 'theory_fast.npz'
THEORY4 = OUT / 'data' / 'theory_fast_test4.npz'             # sets 2807..3206 (test 4)
TEST4_DIR, TEST4_SETS = OUT / 'data' / 'runs_test4', range(2807, 3207)
NOTEST = 'test3 must not be loaded here'


def _sort(meta, R):
    o = np.lexsort((meta.seed_idx.values, meta.set_id.values))
    return meta.iloc[o].reset_index(drop=True), R[o]


def trainval():
    """meta, R, f, y, groups for all 2407 train/val sets (12035 runs), sorted by (set, seed)."""
    ms, Rs = [], []
    for d, c in TRAIN_DIRS:
        m, R = data.load(run_dir=d, cache=c); ms.append(m); Rs.append(R)
    meta = pd.concat(ms, ignore_index=True); R = np.concatenate(Rs)
    meta, R = _sort(meta, R)
    assert meta.set_id.max() < min(TEST3_SETS), NOTEST
    assert not meta.duplicated(['set_id', 'seed_idx']).any()
    f, y = data.targets(meta)
    return meta, R, f, y, meta.set_id.values


def test3():
    m, R = data.load(run_dir=TEST3_DIR, cache=OUT / 'data' / 'test3_cache.npz')
    m, R = _sort(m, R)
    assert set(m.set_id) <= set(TEST3_SETS)
    f, y = data.targets(m)
    return m, R, f, y, m.set_id.values


def test4():
    m, R = data.load(run_dir=TEST4_DIR, cache=OUT / 'data' / 'test4_cache.npz')
    m, R = _sort(m, R)
    assert set(m.set_id) <= set(TEST4_SETS)
    f, y = data.targets(m)
    return m, R, f, y, m.set_id.values


def frag(meta, N, dirs, cache_tag):
    """Small-N fragments aligned row by row with meta (same set_id, seed_idx)."""
    ms, Rs = [], []
    for j, d in enumerate(dirs):
        m, R = data.load(run_dir=Path(d) / f'N{N}', cache=OUT / 'data' / f'{cache_tag}_N{N}_{j}.npz'); ms.append(m); Rs.append(R)
    fm = pd.concat(ms, ignore_index=True); FR = np.concatenate(Rs)
    key = dict(zip(zip(fm.set_id, fm.seed_idx), range(len(fm))))
    idx = np.array([key[(s, k)] for s, k in zip(meta.set_id, meta.seed_idx)])
    fm, FR = fm.iloc[idx].reset_index(drop=True), FR[idx]
    assert (fm.set_id.values == meta.set_id.values).all() and (fm.N == N).all()
    return fm, FR


# ---------------------------------------------------------------- theory
def theory(meta):
    """fast-theory log10 T_t, T_r curves on the output grid and ODE wall time, rows aligned with meta."""
    zs = [np.load(p) for p in (THEORY, THEORY4) if p.exists()]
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
