"""Dataset loading, features (no future data), and group splits by parameter set.

Observables per output time: T_t, T_r, f = frac(sigma|w|/2 > vS), K = <w_x^4>/<w_x^2>^2.
Feature sets for a fragment observed up to t_obs:
  params : log10 Tt0, log10 theta0, log10 mu_k
  last_T : log10 T_t, log10 T_r at t_obs                     (only the two temperatures)
  last   : log10 T_t, log10 T_r, f, log10 K at t_obs         (same 4 observables as history)
  hist   : the same 4 observables on a fixed time grid <= t_obs + log-slopes at t_obs
Targets: f3000 (fraction), y_Tr = log10 T_r(3000).
"""
import io, os, json, glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # project root; v2 lives inside it
RUN_DIR = Path(os.environ.get('GG_RUN_DIR', ROOT / 'data' / 'runs'))
OUT = Path(os.environ.get('GG_OUT', ROOT / 'v2'))  # outputs root (data cache, split, results, models, figs)
CACHE = OUT / 'data' / 'dataset_cache.npz'
SPLIT = OUT / 'data' / 'split.json'
TOBS = (1., 3., 10., 30.)
HIST_GRID = (0.03, 0.1, 0.3, 1., 3., 10., 30.)  # history sample times (only those <= t_obs are used)
OBS = ('lTt', 'lTr', 'f', 'lK')
TABLE3_SETS = tuple(range(7))
TEST_FRAC, SPLIT_SEED = 0.2, 12345


TEST2_DIR = OUT / 'data' / 'runs_test2'          # v2: fresh final test (new Sobol sets 2007..2406)
FRAG_DIR = OUT / 'data' / 'runs_frag'            # v2: small-N fragments of the train sets, N{N}/set*_seed*.npz
TEST2_FRAG_DIR = OUT / 'data' / 'runs_test2_frag'


def load(rebuild=False, run_dir=None, cache=None):
    """Returns meta (DataFrame, one row per run) and R (n_runs, n_times, 7) with columns t,Tt,Tr,f,K,nstep,wall.
    Default: the training runs (RUN_DIR). v2: run_dir/cache select another directory (fresh test, small-N fragments)."""
    run_dir = Path(run_dir) if run_dir else RUN_DIR
    CACHE = Path(cache) if cache else globals()['CACHE']
    files = sorted(p for p in glob.glob(str(run_dir / 'set*_seed*.npz')) if not p.endswith('.tmp.npz'))
    if CACHE.exists() and not rebuild:
        z = np.load(CACHE, allow_pickle=False)
        if int(z['n']) == len(files):
            return pd.read_json(io.StringIO(str(z["meta"]))), z["R"]
    metas, outs = [], []
    for p in files:
        z = np.load(p)
        metas.append(json.loads(str(z['meta']))); outs.append(z['out'])
    meta = pd.DataFrame(metas)
    R = np.stack(outs)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, n=len(files), meta=meta.to_json(), R=R)
    return meta, R


def tgrid(R):
    """Nominal output grid (touts) — identical for all runs; actual t is the first step time >= tout."""
    from gen_dataset import touts  # noqa: E402
    g = touts()[:R.shape[1]]  # v2: small-N fragments store the prefix t <= 30 of the same grid
    assert g.size == R.shape[1]
    return g


def idx_at(grid, t):
    """Index of the last output time <= t (no future data)."""
    return int(np.searchsorted(grid, t * (1 + 1e-9), side='right') - 1)


def observables(R):
    """(n_runs, n_times, 4) array of lTt, lTr, f, lK."""
    return np.stack([np.log10(R[:, :, 1]), np.log10(R[:, :, 2]), R[:, :, 3], np.log10(R[:, :, 4])], axis=-1)


def features(meta, R, t_obs, kind):
    """Feature matrix and names for one fragment length. kind in params,last_T,last,hist (+ '+params')."""
    grid = tgrid(R); O = observables(R)
    base, plus = (kind.split('+') + [None])[:2]
    i = idx_at(grid, t_obs)
    assert grid[i] <= t_obs * (1 + 1e-9)
    cols, names = [], []
    if base == 'params' or plus == 'params':
        cols += [np.log10(meta.Tt0.values), np.log10(meta.theta0.values), np.log10(meta.mu_k.values)]
        names += ['lTt0', 'lth0', 'lmuk']
    if base == 'last_T':
        cols += [O[:, i, 0], O[:, i, 1]]; names += [f'lTt@{t_obs:g}', f'lTr@{t_obs:g}']
    elif base == 'last':
        cols += [O[:, i, k] for k in range(4)]; names += [f'{o}@{t_obs:g}' for o in OBS]
    elif base == 'hist':
        idxs = [idx_at(grid, tg) for tg in HIST_GRID if tg <= t_obs * (1 + 1e-9)]
        if idxs[-1] != i:
            idxs.append(i)
        for j in [0] + idxs:  # include t=0 state
            cols += [O[:, j, k] for k in range(4)]; names += [f'{o}@{grid[j]:.3g}' for o in OBS]
        j0 = max(idx_at(grid, t_obs / 3), 1)  # log-slopes over the last factor 3 in time
        dlt = np.log10(R[:, i, 0] / R[:, j0, 0])
        for k, o in enumerate(OBS):
            cols.append((O[:, i, k] - O[:, j0, k]) / dlt); names.append(f'd{o}/dlogt')
    elif base != 'params':
        raise ValueError(kind)
    X = np.column_stack(cols)
    return X, names


def targets(meta):
    return meta.f3000.values, np.log10(meta.Tr3000.values)


def make_split(meta, force=False):
    """v2: SPLIT (v2/data/split.json) is written once by hand: all 2007 old sets = train/val, test = fresh sets in
    TEST2_DIR. If it exists it is just read. Old v1 rule below kept for reference: untouched final test: random 20% of parameter sets + Table 3 sets. Grouped by set_id."""
    if SPLIT.exists() and not force:
        return json.loads(SPLIT.read_text())
    sets = np.array(sorted(meta.set_id.unique()))
    rng = np.random.default_rng(SPLIT_SEED)
    t3 = [s for s in TABLE3_SETS if s in sets]
    pool = np.array([s for s in sets if s not in TABLE3_SETS])
    test = set(rng.choice(pool, int(round(TEST_FRAC * len(sets))) - len(t3), replace=False).tolist()) | set(t3)
    sp = dict(test_sets=sorted(int(s) for s in test), trainval_sets=sorted(int(s) for s in sets if s not in test),
              seed=SPLIT_SEED, note='grouped by set_id; Table 3 sets forced into test')
    SPLIT.write_text(json.dumps(sp))
    return sp


def group_folds(groups, n_folds=5, n_repeats=3, seed=0):
    """Repeated shuffled GroupKFold: yields (repeat, fold, train_idx, val_idx)."""
    ug = np.unique(groups)
    for r in range(n_repeats):
        perm = np.random.default_rng(seed + r).permutation(ug)
        for k, chunk in enumerate(np.array_split(perm, n_folds)):
            val = np.isin(groups, chunk)
            tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
            assert not set(groups[tr_idx]) & set(groups[va_idx])
            yield r, k, tr_idx, va_idx
