"""Borderline-regime flag (variant chosen by the team): warn when the gate probability P(f(3000) > 0) is between 0.1 and 0.9.
There, whether particles freeze is random in the DSMC itself (same parameters, different seeds, different outcome),
so a single-number T_r(3000) forecast is unreliable. Thresholds fixed in advance (0.1 / 0.9), not tuned.
Checks the flag on CV (out-of-fold gate + stacked predictions, results/oof_core.npz) and on test 5 (saved predictions).
"Borderline set" = a parameter set where some seeds froze (f > 0) and some did not (f = 0).
Usage: python v4/src/borderline_v4.py  -> results/borderline.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from eval_test5 import STACK_HP, stack_X, X_nodsmc  # noqa: E402

LO, HI = 0.1, 0.9
LOG2 = np.log10(2)


def stats(name, sid, f, err, p):
    d = pd.DataFrame(dict(sid=sid, f=f, err=err, p=p))
    g = d.groupby('sid').f
    d['mixed'] = g.transform('max').gt(0) & g.transform('min').eq(0)
    fl = (d.p > LO) & (d.p < HI)
    return dict(data=name, runs=len(d), flagged=int(fl.sum()), flagged_share=float(fl.mean()),
                borderline_runs=int(d.mixed.sum()), borderline_caught=float((fl & d.mixed).sum() / d.mixed.sum()),
                flagged_that_are_borderline=float((fl & d.mixed).sum() / fl.sum()),
                Tr_mae_flagged=float(d.err[fl].mean()), Tr_mae_not_flagged=float(d.err[~fl].mean()),
                within2_flagged=float((d.err[fl] < LOG2).mean()), within2_not_flagged=float((d.err[~fl] < LOG2).mean()))


def main():
    rows = []
    # CV: out-of-fold gate probability and stacked T_r (stacker refit per fold on OOF base predictions, as in exp4 core)
    meta, R, f, y, g = C.trainval(); Tt, Tr, _ = C.theory(meta); X = X_nodsmc(meta, Tt, Tr); th = C.theory_v2(Tt, Tr)[:, 1]
    oc = np.load(C.RES / 'oof_core.npz'); assert (oc['groups'] == g).all()
    ml = (oc['gbr__r0'][1] + oc['gru__r0'][1]) / 2; p = oc['p_r0']; st = np.full(len(y), np.nan)
    for r, k, tr, te in C.folds(g, 1):
        m = HistGradientBoostingRegressor(random_state=k, **STACK_HP).fit(stack_X(ml[tr], th[tr], p[tr], X[tr]), y[tr])
        st[te] = m.predict(stack_X(ml[te], th[te], p[te], X[te]))
    assert not np.isnan(st).any()
    rows.append(stats('CV (5207 sets)', g, f, np.abs(st - y), p))
    # test 5: saved predictions of the shipped model
    z = np.load(C.OUT / 'models' / 'v4_test5_reference.npz')
    P = pd.read_csv(C.RES / 'test5_predictions.csv'); d = P[P.model == 'v4 final (stacked)'].sort_values(['set_id', 'seed_idx'])
    assert (d.set_id.values == z['set_id']).all() and (d.seed_idx.values == z['seed_idx']).all()
    rows.append(stats('test 5 (400 sets)', d.set_id.values, d.f_true.values, np.abs(d.y_pred.values - d.y_true.values), z['p_freeze']))
    df = pd.DataFrame(rows); df.to_csv(C.RES / 'borderline.csv', index=False)
    print(df.round(3).T.to_string())


if __name__ == '__main__':
    main()
