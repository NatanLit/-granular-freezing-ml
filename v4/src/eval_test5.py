"""v4 final evaluation on test 5 (new Sobol sets 3207..3606, 400 x 5 = 2000 runs), run ONCE. Claims: v4/docs/PREREG_v4.md.
v4 = the v3 final recipe (boosting + GRU over the theory curve, gate P(f>0), stacking for log T_r) retrained on all
5207 train/val sets with the CV-tuned settings (results/best_v4.json). The shipped v3 model is evaluated on the SAME
test, so the v4-vs-v3 comparison is paired (same runs, bootstrap over parameter sets).

Usage: python v4/src/eval_test5.py [--dry-run] [--workers 12]
  --dry-run: stand-in test = 400 random extension sets (3607..), trained on the rest; v3 comparison skipped (code check only)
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
import exp4, gru3  # noqa: E402

SEEDS = (0, 1, 2)
STACK_HP = dict(loss='absolute_error', learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, max_iter=300, early_stopping=False)
REGIMES = [('f = 0', 0, 0), ('0 < f <= 1%', 1e-12, 0.01), ('1% < f <= 10%', 0.01 + 1e-12, 0.1), ('f > 10%', 0.1 + 1e-12, 1.)]


def X_nodsmc(meta, Tt, Tr):
    return np.column_stack([C.params(meta), C.theory_rich(Tt, Tr)])


def stack_X(ml_y, y_th, p, X):
    return np.column_stack([ml_y, y_th, p, ml_y - y_th, X[:, :3]])


def fit_gbr(X, f, y, s):
    B = exp4.BEST
    mf = HistGradientBoostingRegressor(random_state=s, **{**exp4.DEF, **exp4.CFG['f_hp'], **B['f_hp']}).fit(X, f)
    my = HistGradientBoostingRegressor(loss=exp4.CFG['Tr_loss'], random_state=s, **{**exp4.DEF, **exp4.CFG['Tr_hp'], **B['Tr_hp']}).fit(X, y)
    return mf, my


def fit_gru(S, X, f, y, groups, s):
    return gru3.GRU(s, **exp4.BEST['gru_hp']).fit(S, X, f, y, groups)


class V4:
    """Shipped no-DSMC predictor: params (T_t0, theta0, mu_k) + fast-theory curves on the dataset grid -> f, log10 T_r(3000)."""
    def __init__(self, b):
        self.b = b

    def predict(self, meta, Tt, Tr):
        X = X_nodsmc(meta, Tt, Tr); S = gru3.theory_seq(Tt, Tr, every=self.b['every']); th = C.theory_v2(Tt, Tr)
        gb = [(np.clip(mf.predict(X), 0, 1), my.predict(X)) for mf, my in self.b['gbr']]
        gr = [m.predict(S, X) for m in self.b['gru']]
        f_ml = (np.mean([g[0] for g in gb], 0) + np.mean([g[0] for g in gr], 0)) / 2
        y_ml = (np.mean([g[1] for g in gb], 0) + np.mean([g[1] for g in gr], 0)) / 2
        p = self.b['gate'].predict_proba(X)[:, 1]
        return dict(f=f_ml, y_ml=y_ml, y_stacked=self.b['stack'].predict(stack_X(y_ml, th[:, 1], p, X)), p_freeze=p)


def boot_ci(P, ref, n=2000, seed=0):
    rng = np.random.default_rng(seed); sets = np.sort(P.set_id.unique()); piv = {}
    for key, g in P.groupby('model', sort=False):
        g = g.sort_values(['set_id', 'seed_idx'])
        assert (g.groupby('set_id').size() == 5).all() and len(g) == 5 * len(sets), 'bootstrap assumes 5 seeds per set'
        piv[key] = (np.abs(g.f_pred.values - g.f_true.values).reshape(len(sets), -1).mean(1) * 100,
                    np.abs(g.y_pred.values - g.y_true.values).reshape(len(sets), -1).mean(1))
    B = rng.integers(0, len(sets), (n, len(sets))); rf, ry = piv[ref]; out = []
    for key, (ef, ey) in piv.items():
        out.append(dict(model=key, f_ci_lo=np.quantile(ef[B].mean(1), .025), f_ci_hi=np.quantile(ef[B].mean(1), .975),
                        Tr_ci_lo=np.quantile(ey[B].mean(1), .025), Tr_ci_hi=np.quantile(ey[B].mean(1), .975),
                        df_vs_ref=(ef - rf).mean(), df_lo=np.quantile((ef - rf)[B].mean(1), .025), df_hi=np.quantile((ef - rf)[B].mean(1), .975),
                        dTr_vs_ref=(ey - ry).mean(), dTr_lo=np.quantile((ey - ry)[B].mean(1), .025), dTr_hi=np.quantile((ey - ry)[B].mean(1), .975)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=12); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    meta, R, f, y, groups = C.trainval()
    Tt, Tr, _ = C.theory(meta); X = X_nodsmc(meta, Tt, Tr); th = C.theory_v2(Tt, Tr)
    oc = np.load(C.RES / 'oof_core.npz')                      # CV OOF (repeat 0) of the same recipe -> stacker training data
    assert (oc['f'] == f).all() and (oc['y'] == y).all()
    ml_oof_y, p_oof = (oc['gbr__r0'][1] + oc['gru__r0'][1]) / 2, oc['p_r0']
    if a.dry_run:
        ext = np.unique(groups[groups >= min(C.EXT_SETS)]); fake = np.isin(groups, np.random.default_rng(0).choice(ext, 400, replace=False))
        OUTD = C.RES / 'dryrun'; tag = 'dryrun5_'
        tm, Ttt, Trt, ft, yt, tw, ode_t = meta[fake].reset_index(drop=True), Tt[fake], Tr[fake], f[fake], y[fake], R[fake][:, -1, 6], C.theory(meta[fake])[2]
        keep = ~fake
        meta, f, y, groups, Tt, Tr, X, th = meta[keep].reset_index(drop=True), f[keep], y[keep], groups[keep], Tt[keep], Tr[keep], X[keep], th[keep]
        ml_oof_y, p_oof = ml_oof_y[keep], p_oof[keep]
    else:
        tm, TR, ft, yt, tg = C.test5(); OUTD = C.RES; tag = 'test5_'
        assert len(tm) == 2000 and not set(tg) & set(groups)
        Ttt, Trt, ode_t = C.theory(tm); tw = TR[:, -1, 6]
    OUTD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S = gru3.theory_seq(Tt, Tr, every=exp4.BEST['every'])
    jobs = [('gru', s) for s in SEEDS] + [('gbr', s) for s in SEEDS]
    res = Parallel(n_jobs=a.workers)(delayed(fit_gru if k == 'gru' else fit_gbr)(*((S, X, f, y, groups, s) if k == 'gru' else (X, f, y, s)))
                                     for k, s in jobs)
    gate = HistGradientBoostingClassifier(random_state=0, **exp4.DEF).fit(X, f > 0)
    stack = HistGradientBoostingRegressor(random_state=0, **STACK_HP).fit(stack_X(ml_oof_y, th[:, 1], p_oof, X), y)
    bundle = dict(gru=res[:3], gbr=res[3:], gate=gate, stack=stack, every=exp4.BEST['every'], settings=exp4.BEST,
                  trained_on=f'{len(np.unique(groups))} parameter sets, {len(meta)} runs',
                  targets='f(3000) in [0,1]; log10 T_r(3000) (value at t=3000, not a limit)',
                  inputs='log10 T_t0, theta0, mu_k + fast two-temperature theory curves (v3/src/fast_theory.py)',
                  fixed=dict(e=0.98, b0=0, q=0.4, mu_s=0.12, vS=1, p=2, N=20000),
                  versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, torch=torch.__version__))
    print(f'fits in {time.time()-t0:.0f}s', flush=True)
    V = V4(bundle)
    t1 = time.perf_counter(); out = V.predict(tm, Ttt, Trt); inf = (time.perf_counter() - t1) / len(tm)
    cost = ode_t + inf
    tth = C.theory_v2(Ttt, Trt)
    cands = [('v4 final (stacked)', out['f'], out['y_stacked']), ('v4 ML (ens)', out['f'], out['y_ml']), ('theory', tth[:, 2], tth[:, 1])]
    if not a.dry_run:     # the shipped v3 model on the same test (paired comparison)
        sys.path.insert(0, str(C.V3 / 'src'))
        import importlib.util
        spec = importlib.util.spec_from_file_location('v3eval', C.V3 / 'src' / 'eval_test4.py')
        v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
        o3 = v3.V3(joblib.load(C.V3 / 'models' / 'v3_models.joblib')).predict(tm, Ttt, Trt)
        cands += [('v3 final (stacked)', o3['f'], o3['y_stacked']), ('v3 ML (ens)', o3['f'], o3['y_ml'])]
    rows, preds = [], []
    for name, pf, py in cands:
        m = metrics(ft, pf, yt, py)
        # NOTE (review): cost uses the v4 inference time for every row; per-model speedups are in report_v4.py / test5_metrics.md
        r = dict(model=name, **m, speedup_med=float(np.median(tw / cost)), speedup_total=float(tw.sum() / cost.sum()), infer_ms=inf * 1e3)
        for rn, lo, hi in REGIMES:
            k = (ft >= lo) & (ft <= hi); r[f'Tr_{rn}'] = float(np.abs(py[k] - yt[k]).mean()); r[f'f_{rn}'] = float(100 * np.abs(pf[k] - ft[k]).mean()); r[f'n_{rn}'] = int(k.sum())
        rows.append(r); print(f'{name:20s} f {m["f_mae_pp"]:.3f} pp  T_r {m["Tr_mae_dex"]:.3f} dex  x2 {m["Tr_within2"]:.0%}', flush=True)
        preds.append(pd.DataFrame(dict(model=name, set_id=tm.set_id.values, seed_idx=tm.seed_idx.values, f_true=ft, f_pred=pf, y_true=yt, y_pred=py)))
    df = pd.DataFrame(rows); Pp = pd.concat(preds, ignore_index=True)
    ref = 'v3 final (stacked)' if not a.dry_run else 'v4 ML (ens)'
    df = df.merge(boot_ci(Pp, ref), on='model')
    df.to_csv(OUTD / f'{tag}metrics.csv', index=False); Pp.to_csv(OUTD / f'{tag}predictions.csv', index=False)
    print(f'differences to {ref} (95% CI):')
    print(df[['model', 'f_mae_pp', 'df_vs_ref', 'df_lo', 'df_hi', 'Tr_mae_dex', 'dTr_vs_ref', 'dTr_lo', 'dTr_hi', 'speedup_med']].round(4).to_string(index=False))
    if not a.dry_run:
        (C.OUT / 'models').mkdir(exist_ok=True); joblib.dump(bundle, C.OUT / 'models' / 'v4_models.joblib')
        np.savez(C.OUT / 'models' / 'v4_test5_reference.npz', set_id=tm.set_id.values, seed_idx=tm.seed_idx.values, **out)
        print('saved v4/models/v4_models.joblib', flush=True)


if __name__ == '__main__':
    main()
