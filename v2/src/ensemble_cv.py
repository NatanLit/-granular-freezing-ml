"""v2: CV-level comparison and ensembles from saved out-of-fold predictions (same 15 grouped splits).
Inputs: results/oof_gbr.npz, results/oof_theory.npz (exp.py), results/oof_gru/*.npz (gru.py cv).
Metric per repeat over all train/val runs (each repeat predicts every run once), then mean ± std over 3 repeats.
Ensemble = plain mean of the members (no weights fitted, so no extra selection on CV).
Output: results/cv_ensemble.csv"""
import sys, glob, re
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from models import metrics  # noqa: E402

RES = data.OUT / 'results'


def load():
    P = {}
    for fn in ('oof_gbr.npz', 'oof_theory.npz'):
        if (RES / fn).exists():
            z = np.load(RES / fn); f, y = z['f'], z['y']
            P.update({str(k): v for k, v in zip(z['keys'], z['P'])})
    G = {}
    for p in glob.glob(str(RES / 'oof_gru' / 'tobs*_r*_k*.npz')):
        to, r = re.search(r'tobs([\d.]+)_r(\d)_k\d', p).groups(); z = np.load(p)
        a = G.setdefault(float(to), np.full((3, 2, len(f)), np.nan)); a[int(r), 0, z['va']] = z['f']; a[int(r), 1, z['va']] = z['y']
    for to, a in G.items():
        P[f'{to:g}|gru'] = a
    return P, f, y


def score(A, f, y):
    ms = [metrics(f, A[r, 0], y, A[r, 1]) for r in range(3) if np.isfinite(A[r]).all()]
    return {k: np.mean([m[k] for m in ms]) for k in ms[0]} | {k + '_std': np.std([m[k] for m in ms]) for k in ('f_mae_pp', 'Tr_mae_dex')} | dict(n_rep=len(ms))


if __name__ == '__main__':
    P, f, y = load(); rows = []
    for k, A in P.items():
        rows.append(dict(name=k, **score(A, f, y)))
    for to in (0.1, 0.3, 1., 3., 10., 30.):
        t = f'{to:g}'
        combos = {'gru+gbr_hist_v2': [f'{t}|gru', f'{t}|hist+params|v2'],
                  'gru+gbr_hist_v1': [f'{t}|gru', f'{t}|hist+params|v1'],
                  'gru+gbr_hist_th': [f'{t}|gru', f'{t}|hist+params+th'],
                  'gru+gbr_hist_th+mlp': [f'{t}|gru', f'{t}|hist+params+th', 'params|mlp']}
        for name, mem in combos.items():
            if all(m in P for m in mem):
                rows.append(dict(name=f'{t}|ens:{name}', **score(np.mean([P[m] for m in mem], 0), f, y)))
    if 'params|mlp' in P and 'params+th|gbr|setmean' in P:
        rows.append(dict(name='params|ens:mlp+gbr_th_setmean', **score(np.mean([P['params|mlp'], P['params+th|gbr|setmean']], 0), f, y)))
    df = pd.DataFrame(rows).sort_values('name'); df.to_csv(RES / 'cv_ensemble.csv', index=False)
    print(df[['name', 'f_mae_pp', 'f_mae_pp_std', 'Tr_mae_dex', 'Tr_mae_dex_std', 'Tr_within2', 'n_rep']].round(3).to_string(index=False))
