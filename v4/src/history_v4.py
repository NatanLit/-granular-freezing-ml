"""TASK hypothesis on the v4 data: does the HISTORY of the observed DSMC start (and the shape of the spin distribution)
predict f(3000), T_r(3000) better than the current state / the two current temperatures?
The hypothesis is about the information in the observations, not about the v4 model (which uses no DSMC), so it is
tested with the v1 protocol on the larger v4 data: the same boosting for every input set, grouped CV 5 folds x 3 repeats,
5207 train/val sets (test 5 not used). Observables in the DSMC start: T_t, T_r, f(t), K(t) (same quantities for
"last state" and "history", as TASK requires).
  part 1 (TASK, as in v1): params | last T_t,T_r | last 4 observables | history of 4 observables, each +/- params
  part 2 (v4 context): params + theory (= v4 inputs) | + last 4 observables | + history: does the DSMC start still add
         anything once the theory is known?
Fragment lengths t_obs = 1 and 10. Paired comparison history vs last state over the same 15 splits.
Usage: python v4/src/history_v4.py [--workers 13] [--smoke]  -> results/cv_history.csv, figs/history_v4.png"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, exp4  # noqa: E402
from common import metrics, data  # noqa: E402

TOBS = (1., 10.)
KINDS1 = ['params', 'last_T', 'last_T+params', 'last', 'last+params', 'hist', 'hist+params']
KINDS2 = ['params+theory', 'last+params+theory', 'hist+params+theory']


def build(meta, R, Tt, Tr, kind, t_obs):
    if kind.endswith('+theory'):
        X, _ = data.features(meta, R, t_obs, kind[:-7]) if kind != 'params+theory' else (C.params(meta), None)
        cols = [X, C.theory_rich(Tt, Tr)]
        if kind != 'params+theory':
            cols.append(C.theory_frag(Tt, Tr, R, t_obs))       # DSMC start minus theory at t_obs (as in v2/v3)
        return np.column_stack(cols)
    return data.features(meta, R, t_obs, kind)[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=13); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    meta, R, f, y, groups = C.trainval()
    if a.smoke:
        keep = np.isin(groups, np.unique(groups)[::15]); meta, R, f, y, groups = meta[keep].reset_index(drop=True), R[keep], f[keep], y[keep], groups[keep]
    Tt, Tr, _ = C.theory(meta); fo = C.folds(groups, 1 if a.smoke else 3)
    specs = [(k, t) for t in TOBS for k in KINDS1 + KINDS2 if not (k in ('params', 'params+theory') and t != TOBS[0])]
    Xs = {(k, t): build(meta, R, Tt, Tr, k, t) for k, t in specs}

    def job(k, t, r, fk, tr, te):
        pf, py = exp4.gbr_pair(Xs[(k, t)], f, y, tr, te, 100 * r + fk)
        return dict(kind=k, t_obs=t, repeat=r, fold=fk, **metrics(f[te], pf, y[te], py))

    t0 = time.time()
    rows = Parallel(n_jobs=a.workers)(delayed(job)(k, t, r, fk, tr, te) for k, t in specs for r, fk, tr, te in fo)
    df = pd.DataFrame(rows)
    for k in ('params', 'params+theory'):                     # no DSMC: the same at every t_obs, copy for the tables
        d = df[df.kind == k].copy(); d['t_obs'] = TOBS[1]; df = pd.concat([df, d], ignore_index=True)
    df.to_csv(C.RES / ('cv_history_smoke.csv' if a.smoke else 'cv_history.csv'), index=False)
    print(f'{len(rows)} fits in {time.time()-t0:.0f}s')
    print(df.groupby(['t_obs', 'kind'], sort=False)[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std']).round(3).to_string())
    for t in TOBS:                                            # paired: history vs last state on the same splits
        for a_, b_ in (('hist', 'last'), ('hist+params', 'last+params'), ('hist+params+theory', 'last+params+theory'),
                       ('last+params+theory', 'params+theory'), ('hist+params+theory', 'params+theory')):
            A = df[(df.kind == a_) & (df.t_obs == t)].sort_values(['repeat', 'fold']); B = df[(df.kind == b_) & (df.t_obs == t)].sort_values(['repeat', 'fold'])
            dfp = A.f_mae_pp.values - B.f_mae_pp.values; dTr = A.Tr_mae_dex.values - B.Tr_mae_dex.values
            print(f't_obs={t:g} {a_:20s} vs {b_:20s}: f {dfp.mean():+.3f} pp (better in {(dfp < 0).sum()}/{len(dfp)}), '
                  f'T_r {dTr.mean():+.4f} dex (better in {(dTr < 0).sum()}/{len(dTr)})')


if __name__ == '__main__':
    main()
