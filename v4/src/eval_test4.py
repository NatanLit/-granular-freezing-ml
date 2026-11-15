"""v3b: physics expert where it is valid. Evaluated ONCE on test 4 (new Sobol sets 2807..3206, 400 x 5 = 2000 runs),
because test 3 was already opened before this idea was tried. Claims: v3/docs/PREREG_v3b.md (written before test 4 is opened).

Models (all trained on the 2407 train/val sets; settings from CV, exp3.py base/gate):
  ml       : ens_nodsmc = mean of boosting (params + rich theory) and GRU over the theory curve, seeds 0,1,2  (as on test 3)
  gate P   : classifier P(f(3000) > 0 | params + rich theory), boosting, seed 0
  hard     : theory log T_r where P < 0.1 (most frequent nested-CV cut), else ml
  stacked  : second-level boosting on (ml, theory, P, ml - theory, params) -> log T_r, trained on the CV out-of-fold
             predictions of repeat 0 (no train row ever sees its own target through the first level)
f is the ml prediction in all variants. Saves the shipped bundle v3/models/v3_models.joblib.

Usage: python v3/src/eval_test4.py [--dry-run] [--workers 13]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse, platform
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn, torch
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import metrics  # noqa: E402
import exp3, gru3  # noqa: E402
from eval_test3 import boot_ci, REGIMES  # noqa: E402

SEEDS = (0, 1, 2); CUT = 0.1
STACK_HP = dict(loss='absolute_error', learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, max_iter=300, early_stopping=False)


def X_nodsmc(meta, Tt, Tr):
    return np.column_stack([C.params(meta), C.theory_rich(Tt, Tr)])


def stack_X(ml_y, y_th, p, X):
    return np.column_stack([ml_y, y_th, p, ml_y - y_th, X[:, :3]])


def fit_gbr(X, f, y, s):
    mf = HistGradientBoostingRegressor(random_state=s, **{**exp3.DEF, **exp3.CFG['f_hp']}).fit(X, f)
    my = HistGradientBoostingRegressor(loss=exp3.CFG['Tr_loss'], random_state=s, **{**exp3.DEF, **exp3.CFG['Tr_hp']}).fit(X, y)
    return mf, my


def fit_gru(S, X, f, y, groups, s):
    return gru3.GRU(s).fit(S, X, f, y, groups)


class V3:
    """Shipped no-DSMC predictor. Input: params (T_t0, theta0, mu_k) and the fast-theory curves on the dataset grid."""
    def __init__(self, b):
        self.b = b

    def predict(self, meta, Tt, Tr):
        X = X_nodsmc(meta, Tt, Tr); S = gru3.theory_seq(Tt, Tr); th = C.theory_v2(Tt, Tr)
        gb = [(np.clip(mf.predict(X), 0, 1), my.predict(X)) for mf, my in self.b['gbr']]
        gr = [m.predict(S, X) for m in self.b['gru']]
        f_ml = (np.mean([g[0] for g in gb], 0) + np.mean([g[0] for g in gr], 0)) / 2
        y_ml = (np.mean([g[1] for g in gb], 0) + np.mean([g[1] for g in gr], 0)) / 2
        p = self.b['gate'].predict_proba(X)[:, 1]
        y_st = self.b['stack'].predict(stack_X(y_ml, th[:, 1], p, X))
        return dict(f=f_ml, y_ml=y_ml, y_hard=np.where(p < self.b['cut'], th[:, 1], y_ml), y_stacked=y_st, p_freeze=p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=13); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    meta, R, f, y, groups = C.trainval()
    Tt, Tr, _ = C.theory(meta); X = X_nodsmc(meta, Tt, Tr); th = C.theory_v2(Tt, Tr)
    # second-level training data: CV out-of-fold predictions (repeat 0) of the SAME first-level models
    ob = np.load(C.RES / 'oof_base.npz'); og = np.load(C.RES / 'oof_gate.npz')
    assert (ob['f'] == f).all() and (ob['y'] == y).all()
    ml_oof, p_oof = ob['ens_nodsmc__r0'], og['p_r0']
    if a.dry_run:      # stand-in test = last 400 train/val sets; everything refit without them (stacker on their complement)
        fake = groups >= 2007; OUTD = C.RES / 'dryrun'; tag = 'dryrun4_'
        tm, Ttt, Trt, ft, yt, tw = meta[fake].reset_index(drop=True), Tt[fake], Tr[fake], f[fake], y[fake], R[fake][:, -1, 6]
        keep = ~fake
        meta, R, f, y, groups, Tt, Tr, X, th = meta[keep].reset_index(drop=True), R[keep], f[keep], y[keep], groups[keep], Tt[keep], Tr[keep], X[keep], th[keep]
        ml_oof, p_oof = ml_oof[:, keep], p_oof[keep]
    else:
        tm, TR, ft, yt, tg = C.test4(); OUTD = C.RES; tag = 'test4_'
        assert len(tm) == 2000 and not set(tg) & set(groups)
        Ttt, Trt, _ = C.theory(tm); tw = TR[:, -1, 6]
    OUTD.mkdir(parents=True, exist_ok=True)
    _, _, ode_t = C.theory(tm)
    t0 = time.time()
    S = gru3.theory_seq(Tt, Tr)
    gb = Parallel(n_jobs=a.workers)(delayed(fit_gbr)(X, f, y, s) for s in SEEDS)
    gr = Parallel(n_jobs=a.workers)(delayed(fit_gru)(S, X, f, y, groups, s) for s in SEEDS)
    gate = HistGradientBoostingClassifier(random_state=0, **exp3.DEF).fit(X, f > 0)
    stack = HistGradientBoostingRegressor(random_state=0, **STACK_HP).fit(stack_X(ml_oof[1], th[:, 1], p_oof, X), y)
    bundle = dict(gbr=gb, gru=gr, gate=gate, stack=stack, cut=CUT,
                  trained_on=f'{len(np.unique(groups))} parameter sets, {len(meta)} runs',
                  targets='f(3000) in [0,1]; log10 T_r(3000) (value at t=3000, not a limit)',
                  inputs='log10 T_t0, theta0, mu_k + fast two-temperature theory curves (v3/src/fast_theory.py)',
                  fixed=dict(e=0.98, b0=0, q=0.4, mu_s=0.12, vS=1, p=2, N=20000),
                  versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, torch=torch.__version__))
    print(f'fits in {time.time()-t0:.0f}s', flush=True)
    V = V3(bundle)
    t1 = time.perf_counter(); out = V.predict(tm, Ttt, Trt); inf = (time.perf_counter() - t1) / len(tm)
    cost = ode_t + inf
    rows, preds = [], []
    tth = C.theory_v2(Ttt, Trt)
    for name, pf, py in (('ml (ens_nodsmc)', out['f'], out['y_ml']), ('hard gate', out['f'], out['y_hard']),
                         ('stacked', out['f'], out['y_stacked']), ('theory', tth[:, 2], tth[:, 1])):
        m = metrics(ft, pf, yt, py)
        r = dict(model=name, **m, speedup_med=float(np.median(tw / cost)), speedup_total=float(tw.sum() / cost.sum()), infer_ms=inf * 1e3)
        for rn, lo, hi in REGIMES:
            k = (ft >= lo) & (ft <= hi); r[f'Tr_{rn}'] = float(np.abs(py[k] - yt[k]).mean()); r[f'n_{rn}'] = int(k.sum())
        rows.append(r); print(f'{name:16s} f {m["f_mae_pp"]:.3f} pp  T_r {m["Tr_mae_dex"]:.3f} dex  x2 {m["Tr_within2"]:.0%}', flush=True)
        preds.append(pd.DataFrame(dict(model=name, set_id=tm.set_id.values, seed_idx=tm.seed_idx.values, f_true=ft, f_pred=pf, y_true=yt, y_pred=py)))
    df = pd.DataFrame(rows); Pp = pd.concat(preds, ignore_index=True)
    df = df.merge(boot_ci(Pp, 'ml (ens_nodsmc)'), on='model')
    df.to_csv(OUTD / f'{tag}metrics.csv', index=False); Pp.to_csv(OUTD / f'{tag}predictions.csv', index=False)
    print(df[['model', 'Tr_mae_dex', 'Tr_ci_lo', 'Tr_ci_hi', 'dTr_vs_ref', 'dTr_lo', 'dTr_hi', 'speedup_med']].round(4).to_string(index=False))
    if not a.dry_run:
        (C.OUT / 'models').mkdir(exist_ok=True); joblib.dump(bundle, C.OUT / 'models' / 'v3_models.joblib')
        np.savez(C.OUT / 'models' / 'v3_test4_reference.npz', set_id=tm.set_id.values, seed_idx=tm.seed_idx.values,
                 **{k: v for k, v in out.items()})
        print('saved v3/models/v3_models.joblib', flush=True)


if __name__ == '__main__':
    main()
