"""Feedback item "f < 1 %": is the T_r(3000) error for weak freezing DSMC finite-N seed noise or a model miss?
New Sobol sets 5607..7606 (never used anywhere). Physics as in TASK; only N changes (20000 vs 40000), for this check only.
  select : fast theory for the new sets -> v4 model -> pick sets with PREDICTED 0 < f <= 1 % (no DSMC labels used)
  gen    : DSMC, 5 seeds per picked set, at N=20000 and N=40000 (the same generator as all data, N patched)
  analyze: per N: seed-noise floor (prediction of a run by the mean of the other 4 seeds) and the v4 model error
Usage: python v4/src/nscan.py select [--n 150] | gen --N 40000 [--workers 13] | analyze"""
import os
import sys, json, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'v2' / 'src'))
OUTD = ROOT / 'v4' / 'data' / 'nscan'; PICK = ROOT / 'v4' / 'results' / 'nscan_sets.json'; NEW = (5607, 7607)
if os.environ.get('GG_NSCAN_N'):             # also runs in spawned pool workers: patch N and run dir of the v2 generator
    os.environ['GG_RUN_DIR'] = str(OUTD / f"N{os.environ['GG_NSCAN_N']}")
    import gen_dataset as gd  # noqa: E402
    gd.N_PART = int(os.environ['GG_NSCAN_N'])


def select(a):
    import subprocess
    import numpy as np
    import joblib
    sys.path.insert(0, str(HERE)); import common as C; from eval_test5 import V4
    th = OUTD / 'theory_nscan.npz'
    if not th.exists():
        OUTD.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(HERE / 'theory_all.py'), '--sets', f'{NEW[0]}:{NEW[1]}', '--workers', str(a.workers),
                        '--out', str(th)], check=True)
    z = np.load(th); import pandas as pd
    import gen_dataset as gd
    meta = pd.DataFrame([dict(set_id=int(s), Tt0=p[0], theta0=p[1], mu_k=p[2]) for s in z['set_id'] for p in [gd.param_set(int(s))]])
    out = V4(joblib.load(C.OUT / 'models' / 'v4_models.joblib')).predict(meta, z['lTt'], z['lTr'])
    k = np.where((out['f'] > 0.0005) & (out['f'] <= 0.01))[0]             # predicted weak freezing
    pick = sorted(np.random.default_rng(0).choice(z['set_id'][k], min(a.n, len(k)), replace=False).tolist())
    PICK.write_text(json.dumps(dict(sets=[int(s) for s in pick], rule='v4 predicted 0.05% < f <= 1%, random 150, rng 0',
                                    candidates=int(len(k)))), encoding='utf-8')
    print(f'{len(k)} candidates of {len(meta)}, picked {len(pick)} -> {PICK}')


def gen(a):
    from multiprocessing import Pool
    import time
    sets = json.loads(PICK.read_text())['sets']
    gd.RUN_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(s, k) for s in sets for k in range(5) if not gd.run_path(s, k).exists()]
    tasks.sort(key=lambda x: -gd.param_set(x[0])[0])
    print(f'N={gd.N_PART}: {len(tasks)} runs to do -> {gd.RUN_DIR}', flush=True); t0 = time.time(); done = 0
    with Pool(a.workers) as p:
        for s, k, lab in p.imap_unordered(gd.run_one, tasks):
            done += 1
            if lab and done % 25 == 0:
                print(f'[{done}/{len(tasks)} {time.time()-t0:.0f}s] f={100*lab["f3000"]:.3f}% wall={lab["wall_s"]:.0f}s', flush=True)
    print(f'finished in {time.time()-t0:.0f}s', flush=True)


def analyze(a):
    import numpy as np, pandas as pd, joblib
    sys.path.insert(0, str(HERE)); import common as C; from eval_test5 import V4
    sets = json.loads(PICK.read_text())['sets']; z = np.load(OUTD / 'theory_nscan.npz'); row = {int(s): i for i, s in enumerate(z['set_id'])}
    M = V4(joblib.load(C.OUT / 'models' / 'v4_models.joblib')); res = {}; rows = []
    for N in (20000, 40000):
        m, R = C.load_exact(OUTD / f'N{N}', f'nscan_N{N}.npz'); m, R = C._sort(m, R)
        assert (m.N == N).all() and set(m.set_id) == set(sets) and (m.groupby('set_id').size() == 5).all()
        ix = np.array([row[s] for s in m.set_id]); out = M.predict(m, z['lTt'][ix], z['lTr'][ix])
        y = np.log10(m.Tr3000.values); f = m.f3000.values; sid = m.set_id.values
        loo = (pd.Series(y).groupby(sid).transform('sum').values - y) / 4
        res[N] = pd.DataFrame(dict(set_id=sid, f=f, y=y, loo=loo, pred=out['y_stacked'], fpred=out['f'], wall=R[:, -1, 6]))
    a20, a40 = res[20000], res[40000]
    reg = pd.Series(a20.groupby('set_id').f.mean()); bins = [('0 < f <= 0.1 %', 0, 0.001), ('0.1 < f <= 1 %', 0.001, 0.01), ('all picked', -1, 2)]
    L = []
    for name, lo, hi in bins:
        S = reg.index[(reg > lo) & (reg <= hi)] if lo >= 0 else reg.index      # regime by the N=20000 set mean
        r = dict(regime=name, n_sets=len(S))
        for N, d in res.items():
            d = d[d.set_id.isin(S)]
            r[f'noise_N{N}'] = float(np.abs(d.y - d.loo).mean() / np.sqrt(1.25))    # / sqrt(1+1/4): the 4-seed mean is noisy too
            r[f'model_N{N}'] = float(np.abs(d.pred - d.y).mean())
            r[f'model_vs_setmean_N{N}'] = float(np.abs(d.pred - d.groupby('set_id').y.transform('mean')).mean())
            r[f'f_model_pp_N{N}'] = float(100 * np.abs(d.fpred - d.f).mean())
        m20 = a20[a20.set_id.isin(S)].groupby('set_id').y.mean(); m40 = a40[a40.set_id.isin(S)].groupby('set_id').y.mean()
        r['shift_mean_logTr_40k_minus_20k'] = float((m40 - m20).mean()); r['shift_se'] = float((m40 - m20).std() / np.sqrt(len(S)))
        r['f_mean_N20000'] = float(a20[a20.set_id.isin(S)].f.mean()); r['f_mean_N40000'] = float(a40[a40.set_id.isin(S)].f.mean())
        L.append(r)
    df = pd.DataFrame(L); df.to_csv(C.RES / 'nscan.csv', index=False)
    print(df.round(4).T.to_string()); print(f"DSMC wall median: N=20000 {a20.wall.median():.1f}s, N=40000 {a40.wall.median():.1f}s")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['select', 'gen', 'analyze'])
    ap.add_argument('--n', type=int, default=150); ap.add_argument('--workers', type=int, default=13); ap.add_argument('--N', type=int)
    a = ap.parse_args()
    if a.mode == 'gen':
        assert a.N and os.environ.get('GG_NSCAN_N') == str(a.N), 'run as: GG_NSCAN_N=<N> python v4/src/nscan.py gen --N <N>'
    {'select': select, 'gen': gen, 'analyze': analyze}[a.mode](a)
