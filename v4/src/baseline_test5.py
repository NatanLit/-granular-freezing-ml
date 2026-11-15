"""Post-hoc SECONDARY comparison (asked by the expert review, after test 5 was opened; not a preregistered claim):
does the theory curve matter? Boosting on the 3 parameters only (log T_t0, theta0, mu_k; v4 tuned settings, 3 seeds),
trained on the same 5207 train/val sets, evaluated on test 5 once. v4 is not changed by this.
Usage: python v4/src/baseline_test5.py  -> results/test5_baseline.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, exp4  # noqa: E402
from common import metrics  # noqa: E402
meta, R, f, y, g = C.trainval(); tm, TR, ft, yt, tg = C.test5(); B = exp4.BEST
X, Xt = C.params(meta), C.params(tm); pf, py = [], []
for s in (0, 1, 2):
    pf.append(np.clip(HistGradientBoostingRegressor(random_state=s, **{**exp4.DEF, **exp4.CFG['f_hp'], **B['f_hp']}).fit(X, f).predict(Xt), 0, 1))
    py.append(HistGradientBoostingRegressor(loss=exp4.CFG['Tr_loss'], random_state=s, **{**exp4.DEF, **exp4.CFG['Tr_hp'], **B['Tr_hp']}).fit(X, y).predict(Xt))
pf, py = np.mean(pf, 0), np.mean(py, 0)
P = pd.read_csv(C.RES / 'test5_predictions.csv'); v4 = P[P.model == 'v4 final (stacked)'].sort_values(['set_id', 'seed_idx'])
assert (v4.set_id.values == tm.set_id.values).all() and (v4.seed_idx.values == tm.seed_idx.values).all()
rng = np.random.default_rng(0); sets = tm.set_id.values; us = np.unique(sets); B_ = rng.integers(0, len(us), (2000, len(us)))
def per_set(e): return pd.Series(e).groupby(sets).mean().reindex(us).values
rows = []
for name, a, b in (('params-only boosting', pf, py), ('v4 final (stacked)', v4.f_pred.values, v4.y_pred.values)):
    m = metrics(ft, a, yt, b); ef = per_set(np.abs(a - ft) * 100); ey = per_set(np.abs(b - yt))
    rows.append(dict(model=name, **m, f_ci_lo=np.quantile(ef[B_].mean(1), .025), f_ci_hi=np.quantile(ef[B_].mean(1), .975),
                     Tr_ci_lo=np.quantile(ey[B_].mean(1), .025), Tr_ci_hi=np.quantile(ey[B_].mean(1), .975)))
    for rn, lo, hi in (('f = 0', 0, 0), ('0 < f <= 1%', 1e-12, .01), ('f > 1%', .01 + 1e-12, 1)):
        k = (ft >= lo) & (ft <= hi); rows[-1][f'Tr_{rn}'] = float(np.abs(b - yt)[k].mean())
df = pd.DataFrame(rows); df.to_csv(C.RES / 'test5_baseline.csv', index=False)
print(df[['model', 'f_mae_pp', 'f_ci_lo', 'f_ci_hi', 'Tr_mae_dex', 'Tr_ci_lo', 'Tr_ci_hi', 'Tr_within2', 'Tr_f = 0', 'Tr_0 < f <= 1%', 'Tr_f > 1%']].round(3).to_string(index=False))
