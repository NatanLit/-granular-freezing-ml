"""TASK optional item: forecast the whole curves T_t(t), T_r(t), t = 1..3000, without DSMC.
Model: for each output time t_j (every 3rd grid point with t >= 0.9, 23 times) and each quantity (log10 T_t, log10 T_r),
boosting predicts the CORRECTION to the fast two-temperature theory: target = log10 DSMC(t_j) - log10 theory(t_j).
Inputs = the v4 inputs (params + rich theory features). Settings fixed in advance (v4 T_r boosting settings), no tuning.
  cv   : 5 grouped folds on the 5207 train/val sets -> results/curves_cv.csv
  test : fit on all train/val, evaluate on test 5 (secondary check: test 5 was opened before for f and T_r(3000),
         never for curves; nothing is tuned on it) -> results/curves_test5.csv, models/v4_curves.joblib, figs/curves_v4.png
Usage: python v4/src/curves_v4.py cv|test [--workers 13]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, exp4  # noqa: E402
from eval_test5 import X_nodsmc  # noqa: E402

HP = {**exp4.DEF, **exp4.CFG['Tr_hp']}; LOSS = exp4.CFG['Tr_loss']
KEY_T = (1, 3, 10, 30, 100, 300, 1000, 3000)
Q = (('Tt', 1), ('Tr', 2))


def grid_idx(R):
    g = C.data.tgrid(R); idx = [i for i in range(len(g)) if g[i] >= 0.9][::3]
    if len(g) - 1 not in idx:
        idx.append(len(g) - 1)
    return np.array(idx), g


def targets(R, Tt, Tr, idx):
    th = {'Tt': Tt[:, idx], 'Tr': Tr[:, idx]}
    return {q: np.log10(R[:, idx, c]) - th[q] for q, c in Q}, th


def fit_one(X, y, s=0):
    return HistGradientBoostingRegressor(loss=LOSS, random_state=s, **HP).fit(X, y)


def table(pred, true, th, g, idx, tag):
    rows = []
    for q in pred:
        for j, i in enumerate(idx):
            rows.append(dict(set=tag, quantity=q, t=float(g[i]), ml_mae_dex=float(np.abs(pred[q][:, j] - true[q][:, j]).mean()),
                             theory_mae_dex=float(np.abs(th[q][:, j] - true[q][:, j]).mean()),
                             ml_within2=float((np.abs(pred[q][:, j] - true[q][:, j]) < np.log10(2)).mean())))
    return pd.DataFrame(rows)


def show(df):
    key = df[df.t.apply(lambda t: any(abs(np.log10(t / k)) < 0.03 for k in KEY_T))]
    print(key.pivot_table(index='t', columns='quantity', values=['theory_mae_dex', 'ml_mae_dex']).round(3).to_string())
    print('mean over all times:', df.groupby('quantity')[['theory_mae_dex', 'ml_mae_dex', 'ml_within2']].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['cv', 'test']); ap.add_argument('--workers', type=int, default=13)
    a = ap.parse_args(); t0 = time.time()
    meta, R, f, y, groups = C.trainval(); Tt, Tr, _ = C.theory(meta); X = X_nodsmc(meta, Tt, Tr)
    idx, g = grid_idx(R); D, th = targets(R, Tt, Tr, idx)
    true = {q: D[q] + th[q] for q in D}
    if a.mode == 'cv':
        fo = [x for x in C.folds(groups, 1)]
        jobs = [(q, j, k, tr, te) for q in D for j in range(len(idx)) for (r, k, tr, te) in fo]
        res = Parallel(n_jobs=a.workers)(delayed(lambda q, j, k, tr, te: (q, j, te, fit_one(X[tr], D[q][tr, j], k).predict(X[te])))(*jb) for jb in jobs)
        pred = {q: np.full_like(D[q], np.nan) for q in D}
        for q, j, te, p in res:
            pred[q][te, j] = th[q][te, j] + p
        df = table(pred, true, th, g, idx, 'cv'); df.to_csv(C.RES / 'curves_cv.csv', index=False)
    else:
        jobs = [(q, j) for q in D for j in range(len(idx))]
        models = Parallel(n_jobs=a.workers)(delayed(fit_one)(X, D[q][:, j]) for q, j in jobs)
        bundle = dict(models={jb: m for jb, m in zip(jobs, models)}, idx=idx, t=g[idx], inputs='same as v4 (X_nodsmc)',
                      target='log10 DSMC - log10 fast theory, per output time')
        (C.OUT / 'models').mkdir(exist_ok=True); joblib.dump(bundle, C.OUT / 'models' / 'v4_curves.joblib')
        tm, TR, *_ = C.test5(); Ttt, Trt, _ = C.theory(tm); Xt = X_nodsmc(tm, Ttt, Trt)
        Dt, tht = targets(TR, Ttt, Trt, idx); truet = {q: Dt[q] + tht[q] for q in Dt}
        pred = {q: np.column_stack([tht[q][:, j] + bundle['models'][(q, j)].predict(Xt) for j in range(len(idx))]) for q in Dt}
        df = table(pred, truet, tht, g, idx, 'test5'); df.to_csv(C.RES / 'curves_test5.csv', index=False)
        np.savez(C.RES / 'curves_test5_pred.npz', set_id=tm.set_id.values, seed_idx=tm.seed_idx.values, t=g[idx],
                 **{f'pred_{q}': pred[q] for q in pred}, **{f'true_{q}': truet[q] for q in pred}, **{f'theory_{q}': tht[q] for q in pred},
                 f_true=tm.f3000.values)
    show(df); print(f'done in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
