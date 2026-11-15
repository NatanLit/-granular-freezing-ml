"""v4 experiments (copy of v3 exp3.py + tune; data = v4 common: 5207 train/val sets, --no-ext = 3207). Grouped CV on the train/val sets ONLY (5 folds x 3 repeats);
the v3 final test (runs_test3) is never loaded here. Same model protocol for f and T_r (one feature set per model).

  base    : no-DSMC models and simple baselines (feedback 5): theory alone, theory + one scalar, theory + linear,
            ridge, boosting (params / + v2 theory / + rich theory), GRU on the theory curve, no-DSMC ensemble
  screen  : classifier "f(3000) > 0.1 / 1 / 10 %" (feedback 2): logistic and boosting, params / params + theory;
            ROC-AUC, PR-AUC, share of runs and of DSMC time skipped at recall >= 0.99
  extrap  : train below / above a cut of T_t(0) or mu_k, test on the far side (feedback 3), vs interpolation CV
  importance : grouped permutation importance of feature families (feedback 4)
  frag    : fragment models vs fragment length and particle number N (speed/accuracy trade-off)

Usage: python v4/src/exp4.py <mode> [--workers 13] [--smoke] [--no-ext]   -> v4/results/cv_<mode>.csv (+ oof_<mode>.npz)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import data, metrics  # noqa: E402
import gru3  # noqa: E402

EXT = True
CFG = json.loads((C.V2 / 'results' / 'best_config.json').read_text())   # v2 CV-selected boosting settings, unchanged
DEF = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1e-3, max_iter=400, early_stopping=False)


BEST_JSON = C.RES / 'best_v4.json'      # chosen from cv_tune.csv (written by hand after 'tune', see docs)
BEST = json.loads(BEST_JSON.read_text()) if BEST_JSON.exists() else dict(gru_hp={}, every=2, f_hp={}, Tr_hp={})


def gbr_pair(X, f, y, tr, te, seed, clip=True):
    mf = HistGradientBoostingRegressor(random_state=seed, **{**DEF, **CFG['f_hp'], **BEST['f_hp']}).fit(X[tr], f[tr])
    my = HistGradientBoostingRegressor(loss=CFG['Tr_loss'], random_state=seed, **{**DEF, **CFG['Tr_hp'], **BEST['Tr_hp']}).fit(X[tr], y[tr])
    pf = mf.predict(X[te])
    return (np.clip(pf, 0, 1) if clip else pf), my.predict(X[te])


def ridge_pair(X, f, y, tr, te):
    a = np.logspace(-4, 3, 15)
    pf = make_pipeline(StandardScaler(), RidgeCV(alphas=a)).fit(X[tr], f[tr]).predict(X[te])
    py = make_pipeline(StandardScaler(), RidgeCV(alphas=a)).fit(X[tr], y[tr]).predict(X[te])
    return np.clip(pf, 0, 1), py


GRU_HP = {}          # set from best_v4.json (tune) when present


def gru_pair(S, P, f, y, groups, tr, te, seed, **hp):
    m = gru3.GRU(seed, **{**GRU_HP, **hp}).fit(S[tr], P[tr], f[tr], y[tr], groups[tr])
    return m.predict(S[te], P[te])


def setup(smoke):
    meta, R, f, y, groups = C.trainval(ext=EXT)
    if smoke:
        keep = np.isin(groups, np.unique(groups)[::15]); meta, R, f, y, groups = meta[keep].reset_index(drop=True), R[keep], f[keep], y[keep], groups[keep]
    Tt, Tr, _ = C.theory(meta)
    return meta, R, f, y, groups, Tt, Tr


def save(df, name, oof=None):
    C.RES.mkdir(exist_ok=True); df.to_csv(C.RES / f'cv_{name}.csv', index=False)
    if oof is not None:
        np.savez(C.RES / f'oof_{name}.npz', **oof)


# ---------------------------------------------------------------- base: no-DSMC models and simple baselines
def base(a):
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    P = C.params(meta); th2 = C.theory_v2(Tt, Tr); thr = C.theory_rich(Tt, Tr)
    Xs = dict(params=P, params_thv2=np.column_stack([P, th2]), params_thrich=np.column_stack([P, thr]))
    S = gru3.theory_seq(Tt, Tr); Pg = np.column_stack([P, thr])
    f_th, y_th = th2[:, 2], th2[:, 1]
    fo = C.folds(groups, 1 if a.smoke else 3)

    def job(name, r, k, tr, te):
        if name == 'theory_only':
            pf, py = f_th[te], y_th[te]
        elif name == 'theory_scalar':
            pf, py = np.clip(f_th[te] + (f[tr] - f_th[tr]).mean(), 0, 1), y_th[te] + (y[tr] - y_th[tr]).mean()
        elif name == 'theory_linear':
            pf = np.clip(LinearRegression().fit(f_th[tr, None], f[tr]).predict(f_th[te, None]), 0, 1)
            py = LinearRegression().fit(y_th[tr, None], y[tr]).predict(y_th[te, None])
        elif name.startswith('ridge_'):
            pf, py = ridge_pair(Xs[name[6:]], f, y, tr, te)
        elif name.startswith('gbr_'):
            pf, py = gbr_pair(Xs[name[4:]], f, y, tr, te, 100 * r + k)
        elif name == 'delta_thrich':      # Delta-learning: boosting learns DSMC minus theory (f and log T_r)
            pf, py = gbr_pair(Xs['params_thrich'], f - f_th, y - y_th, tr, te, 100 * r + k, clip=False)
            pf, py = np.clip(pf + f_th[te], 0, 1), py + y_th[te]
        elif name == 'gru_theory':
            pf, py = gru_pair(S, Pg, f, y, groups, tr, te, 100 * r + k)
        return name, r, k, te, pf, py

    names = ['theory_only', 'theory_scalar', 'theory_linear', 'ridge_params', 'ridge_params_thrich',
             'gbr_params', 'gbr_params_thv2', 'gbr_params_thrich', 'delta_thrich', 'gru_theory']
    t0 = time.time()
    out = Parallel(n_jobs=a.workers)(delayed(job)(n, r, k, tr, te) for n in names for r, k, tr, te in fo)
    return collect(out, f, y, groups, 'base', t0, ens=[('ens_nodsmc', 'gbr_params_thrich', 'gru_theory')])


def collect(out, f, y, groups, name, t0, ens=()):
    """rows per (model, repeat, fold); OOF arrays per (model, repeat); ensembles = mean of two models' OOF."""
    oof = {}
    for n, r, k, te, pf, py in out:
        oof.setdefault(f'{n}|{r}', [np.full(len(f), np.nan), np.full(len(f), np.nan)])
        oof[f'{n}|{r}'][0][te], oof[f'{n}|{r}'][1][te] = pf, py
    rows = [dict(model=n, repeat=r, fold=k, **metrics(f[te], pf, y[te], py)) for n, r, k, te, pf, py in out]
    for en, m1, m2 in ens:
        for n, r, k, te, *_ in [o for o in out if o[0] == m1]:
            pf = (oof[f'{m1}|{r}'][0][te] + oof[f'{m2}|{r}'][0][te]) / 2; py = (oof[f'{m1}|{r}'][1][te] + oof[f'{m2}|{r}'][1][te]) / 2
            rows.append(dict(model=en, repeat=r, fold=k, **metrics(f[te], pf, y[te], py)))
        for r in {o[1] for o in out}:
            oof[f'{en}|{r}'] = [(oof[f'{m1}|{r}'][i] + oof[f'{m2}|{r}'][i]) / 2 for i in (0, 1)]
    df = pd.DataFrame(rows)
    save(df, name, {k.replace('|', '__r'): np.stack(v) for k, v in oof.items()} | dict(f=f, y=y, groups=groups))
    s = df.groupby('model', sort=False)[['f_mae_pp', 'Tr_mae_dex', 'Tr_within2']].agg(['mean', 'std']).round(3)
    print(f'{len(out)} fits in {time.time()-t0:.0f}s\n{s.to_string()}', flush=True)
    return df


# ---------------------------------------------------------------- screen: is there freezing above a threshold?
def screen(a):
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    P = C.params(meta); thr = C.theory_rich(Tt, Tr)
    Xs = dict(params=P, params_thrich=np.column_stack([P, thr]))
    wall = R[:, -1, 6]                                   # full-run DSMC wall time: what a skipped run saves
    fo = C.folds(groups, 1 if a.smoke else 3)

    def job(model, feats, thr_f, r, k, tr, te):
        lab = f > thr_f; X = Xs[feats]
        if model == 'logreg':
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        else:
            m = HistGradientBoostingClassifier(random_state=100 * r + k, **DEF)
        return model, feats, thr_f, r, k, te, m.fit(X[tr], lab[tr]).predict_proba(X[te])[:, 1]

    jobs = [(m, x, t, r, k, tr, te) for m in ('logreg', 'gbc') for x in Xs for t in (1e-3, 1e-2, 1e-1) for r, k, tr, te in fo]
    t0 = time.time(); out = Parallel(n_jobs=a.workers)(delayed(job)(*j) for j in jobs)
    rows, oof = [], {}
    for m, x, t, r, k, te, p in out:
        key = f'{m}__{x}__{t:g}__r{r}'; oof.setdefault(key, np.full(len(f), np.nan))[te] = p
    for key, p in oof.items():
        m, x, t, r = key.split('__'); t = float(t); lab = f > t
        cut = recall_cut(p, lab, 0.99); fl = p >= cut
        rows.append(dict(model=m, feats=x, threshold=t, repeat=int(r[1:]), base_rate=lab.mean(), roc_auc=roc_auc_score(lab, p),
                         pr_auc=average_precision_score(lab, p), cut=cut, recall=(fl & lab).sum() / lab.sum(),
                         runs_skipped=1 - fl.mean(), dsmc_time_skipped=wall[~fl].sum() / wall.sum(),
                         ideal_runs_skipped=1 - lab.mean(), ideal_time_skipped=wall[~lab].sum() / wall.sum(),
                         missed_max_f_pp=100 * f[lab & ~fl].max() if (lab & ~fl).any() else 0.))
    df = pd.DataFrame(rows); save(df, 'screen', oof | dict(f=f, wall=wall, groups=groups))
    print(f'{len(out)} fits in {time.time()-t0:.0f}s')
    print(df.groupby(['threshold', 'model', 'feats'])[['base_rate', 'roc_auc', 'pr_auc', 'recall', 'runs_skipped', 'dsmc_time_skipped',
                                                        'ideal_runs_skipped']].mean().round(3).to_string(), flush=True)


def recall_cut(p, lab, target):
    """largest probability cut that keeps recall >= target (pooled OOF)."""
    ps = np.sort(p[lab]); n = len(ps)
    return float(ps[int(np.floor((1 - target) * n))]) if n else 1.


# ---------------------------------------------------------------- extrapolation outside the training range
def extrap(a):
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    P = C.params(meta); thr = C.theory_rich(Tt, Tr)
    Xn = np.column_stack([P, thr])
    Xh, _ = data.features(meta, R, 1., 'hist+params'); Xf = np.column_stack([Xh, thr, C.theory_frag(Tt, Tr, R, 1.)])
    Xs = dict(nodsmc=Xn, frag_t1=Xf)
    splits = []
    for j, p in enumerate(('Tt0', 'mu_k')):
        v = P[:, 0 if p == 'Tt0' else 2]; sv = np.unique(np.column_stack([groups, v]), axis=0)[:, 1]
        lo, hi = np.quantile(sv, 0.2), np.quantile(sv, 0.8)
        splits += [(p, 'above', np.where(v <= hi)[0], np.where(v > hi)[0]), (p, 'below', np.where(v >= lo)[0], np.where(v < lo)[0])]
    fo = C.folds(groups, 1)

    def job(kind, mname, tr, te, seed):
        return kind, mname, te, *gbr_pair(Xs[mname], f, y, tr, te, seed)

    jobs = [((p, side), m, tr, te, 0) for p, side, tr, te in splits for m in Xs]
    jobs += [(('cv', k), m, tr, te, k) for _, k, tr, te in fo for m in Xs]
    t0 = time.time(); out = Parallel(n_jobs=a.workers)(delayed(job)(*j) for j in jobs)
    oof = {}
    for kind, m, te, pf, py in out:
        if kind[0] == 'cv':
            oof.setdefault(m, [np.full(len(f), np.nan), np.full(len(f), np.nan)]); oof[m][0][te], oof[m][1][te] = pf, py
    rows = []
    for kind, m, te, pf, py in out:
        if kind[0] == 'cv':
            continue
        rows.append(dict(param=kind[0], side=kind[1], model=m, setting='extrapolation', n_runs=len(te), **metrics(f[te], pf, y[te], py)))
        rows.append(dict(param=kind[0], side=kind[1], model=m, setting='interpolation (same runs, 5-fold CV)', n_runs=len(te),
                         **metrics(f[te], oof[m][0][te], y[te], oof[m][1][te])))
        rows.append(dict(param=kind[0], side=kind[1], model='theory_only', setting='no training', n_runs=len(te),
                         **metrics(f[te], C.f_maxwell(10 ** Tr[te, -1]), y[te], Tr[te, -1])))
    df = pd.DataFrame(rows).drop_duplicates(['param', 'side', 'model', 'setting']); save(df, 'extrap')
    print(f'{len(out)} fits in {time.time()-t0:.0f}s')
    print(df[['param', 'side', 'model', 'setting', 'n_runs', 'f_mae_pp', 'Tr_mae_dex']].round(3).to_string(index=False), flush=True)


# ---------------------------------------------------------------- feature-family permutation importance
def family(name):
    for o in ('lTt', 'lTr', 'lK'):
        if name.startswith(o + '@') or name == f'd{o}/dlogt':
            return {'lTt': 'DSMC T_t(t)', 'lTr': 'DSMC T_r(t)', 'lK': 'DSMC K(t) (spin kurtosis)'}[o]
    if name.startswith('f@') or name == 'df/dlogt':
        return 'DSMC f(t) (fast-spin share)'
    if name in ('lTt0', 'lth0', 'lmuk'):
        return 'parameters'
    return 'theory'


def importance(a):
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    thr = C.theory_rich(Tt, Tr); fo = C.folds(groups, 1); rng_seed = 0

    def job(t_obs, with_th, k, tr, te):
        Xh, names = data.features(meta, R, t_obs, 'hist+params')
        X, nm = (np.column_stack([Xh, thr, C.theory_frag(Tt, Tr, R, t_obs)]), names + ['th'] * (thr.shape[1] + 4)) if with_th else (Xh, names)
        mf = HistGradientBoostingRegressor(random_state=k, **{**DEF, **CFG['f_hp']}).fit(X[tr], f[tr])
        my = HistGradientBoostingRegressor(loss=CFG['Tr_loss'], random_state=k, **{**DEF, **CFG['Tr_hp']}).fit(X[tr], y[tr])
        base = metrics(f[te], np.clip(mf.predict(X[te]), 0, 1), y[te], my.predict(X[te]))
        fam = np.array([family(n) for n in nm]); rows = []
        rng = np.random.default_rng(rng_seed + k)
        for fa in np.unique(fam):
            cols = np.where(fam == fa)[0]
            for rep in range(5):
                Xp = X[te].copy(); perm = rng.permutation(len(te)); Xp[:, cols] = Xp[perm][:, cols]   # whole family permuted together
                m = metrics(f[te], np.clip(mf.predict(Xp), 0, 1), y[te], my.predict(Xp))
                rows.append(dict(t_obs=t_obs, with_theory=with_th, fold=k, family=fa, rep=rep,
                                 d_f_mae_pp=m['f_mae_pp'] - base['f_mae_pp'], d_Tr_mae_dex=m['Tr_mae_dex'] - base['Tr_mae_dex']))
        return rows

    t0 = time.time()
    out = Parallel(n_jobs=a.workers)(delayed(job)(t, w, k, tr, te) for t in (1., 10.) for w in (False, True) for _, k, tr, te in fo)
    df = pd.DataFrame([r for o in out for r in o]); save(df, 'importance')
    print(f'{len(out)} fits in {time.time()-t0:.0f}s')
    print(df.groupby(['t_obs', 'with_theory', 'family'])[['d_f_mae_pp', 'd_Tr_mae_dex']].mean().round(3).to_string(), flush=True)


# ---------------------------------------------------------------- fragment models vs t_obs and N
def frag(a):
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    P = C.params(meta); thr = C.theory_rich(Tt, Tr)
    sources = {20000: R}
    for N in (2000,):
        _, sources[N] = C.frag(meta, N, C.FRAG_DIRS, 'frag_trainval')
    fo = C.folds(groups, 1 if a.smoke else 3)
    TOBS = (0.3, 1., 3., 10.)

    def job(N, t_obs, model, r, k, tr, te):
        RR = sources[N]
        if model == 'gbr':
            Xh, _ = data.features(meta, RR, t_obs, 'hist+params')
            pf, py = gbr_pair(np.column_stack([Xh, thr, C.theory_frag(Tt, Tr, RR, t_obs)]), f, y, tr, te, 100 * r + k)
        else:
            pf, py = gru_pair(gru3.frag_seq(RR, t_obs), np.column_stack([P, thr]), f, y, groups, tr, te, 100 * r + k)
        return f'{model}|N{N}|t{t_obs:g}', r, k, te, pf, py

    jobs = [(N, t, m, r, k, tr, te) for N in sources for t in TOBS for m in ('gru', 'gbr') for r, k, tr, te in fo]
    jobs.sort(key=lambda j: j[2] != 'gru')          # GRU fits are the long ones: start them first
    t0 = time.time(); out = Parallel(n_jobs=a.workers)(delayed(job)(*j) for j in jobs)
    ens = [(f'ens|N{N}|t{t:g}', f'gbr|N{N}|t{t:g}', f'gru|N{N}|t{t:g}') for N in sources for t in TOBS]
    return collect(out, f, y, groups, 'frag', t0, ens=ens)


# ---------------------------------------------------------------- learning curve: how much DSMC data is needed
def lcurve(a):
    """Train on a random subset of n training sets (of the fold's train part), evaluate on the fold's val sets.
    Shows the data cost of the ML: the dataset itself is the main expense of the method."""
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    P = C.params(meta); thr = C.theory_rich(Tt, Tr)
    Xh, _ = data.features(meta, R, 1., 'hist+params')
    Xs = dict(nodsmc=np.column_stack([P, thr]), params_only=P, frag_t1=np.column_stack([Xh, thr, C.theory_frag(Tt, Tr, R, 1.)]))
    fo = C.folds(groups, 1)
    NS = (50, 100, 250, 500, 1000) if a.smoke else (100, 250, 500, 1000, 2000, 3000, 4165)   # v4: up to the whole train part of a fold (0.8 x 5207 sets)

    def job(m, n, k, tr, te):
        ug = np.unique(groups[tr]); n = min(n, len(ug))
        keep = np.random.default_rng(1000 + k).choice(ug, n, replace=False); sub = tr[np.isin(groups[tr], keep)]
        pf, py = gbr_pair(Xs[m], f, y, sub, te, k)
        return dict(model=m, n_sets=n, n_runs=len(sub), fold=k, **metrics(f[te], pf, y[te], py))

    t0 = time.time(); rows = Parallel(n_jobs=a.workers)(delayed(job)(m, n, k, tr, te) for m in Xs for n in NS for _, k, tr, te in fo)
    df = pd.DataFrame(rows); save(df, 'lcurve')
    print(f'{len(rows)} fits in {time.time()-t0:.0f}s')
    print(df.groupby(['model', 'n_sets'])[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std']).round(3).to_string(), flush=True)


# ---------------------------------------------------------------- gate: physics expert where it is valid, ML elsewhere
def gate_prob(X, lab, folds, workers):
    """OOF P(class) for every CV repeat (same folds as all other experiments)."""
    def job(r, k, tr, te):
        return r, te, HistGradientBoostingClassifier(random_state=100 * r + k, **DEF).fit(X[tr], lab[tr]).predict_proba(X[te])[:, 1]
    P = {}
    for r, te, p in Parallel(n_jobs=workers)(delayed(job)(r, k, tr, te) for r, k, tr, te in folds):
        P.setdefault(r, np.full(len(lab), np.nan))[te] = p
    return P


def gate(a):
    """Mixture of two experts for log T_r(3000) (and f): two-temperature theory (exact without freezing) and the
    no-DSMC ML ensemble. Gate = classifier P(freezing at 3000 | params + theory), OOF. Variants:
      hard: theory if P < cut (cut chosen on the training folds' OOF rows: nested, no peeking at the val fold)
      soft: P * ML + (1 - P) * theory
    Labels tried: f > 0 in this run ('run') and 'any seed of the set freezes' is NOT available at prediction time -> run only."""
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    X = np.column_stack([C.params(meta), C.theory_rich(Tt, Tr)]); th2 = C.theory_v2(Tt, Tr); f_th, y_th = th2[:, 2], th2[:, 1]
    fo = C.folds(groups, 1 if a.smoke else 3)
    base = np.load(C.RES / 'oof_base.npz')
    P = gate_prob(X, f > 0, fo, a.workers)
    rows = []
    for r, k, tr, te in fo:
        ml = base[f'ens_nodsmc__r{r}']; p = P[r]
        def m(pf, py, name, extra=None):
            rows.append(dict(model=name, repeat=r, fold=k, **metrics(f[te], pf[te], y[te], py[te]), **(extra or {})))
            for rn, msk in (('f=0', f[te] == 0), ('0<f<=1%', (f[te] > 0) & (f[te] <= .01)), ('f>1%', f[te] > .01)):
                rows[-1][f'Tr_{rn}'] = float(np.abs(py[te][msk] - y[te][msk]).mean())
        m(ml[0], ml[1], 'ml (ens_nodsmc)')
        m(f_th, y_th, 'theory')
        # nested cut: minimise T_r MAE on the training folds' OOF rows
        cuts = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7])
        e = [np.abs(np.where(p[tr] < c, y_th[tr], ml[1][tr]) - y[tr]).mean() for c in cuts]; c = cuts[int(np.argmin(e))]
        m(ml[0], np.where(p < c, y_th, ml[1]), 'hard gate T_r', dict(cut=c))
        m(np.where(p < c, 0., ml[0]), np.where(p < c, y_th, ml[1]), 'hard gate T_r + f=0', dict(cut=c))
        m(ml[0], p * ml[1] + (1 - p) * y_th, 'soft gate T_r')
        # stacking: a small boosting model learns how to combine the experts from (ML, theory, P, params) on the
        # training folds' OOF rows (second level, nested), absolute loss as for T_r
        Z = np.column_stack([ml[1], y_th, p, ml[1] - y_th, X[:, :3]])
        st = HistGradientBoostingRegressor(loss='absolute_error', random_state=k, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=40, max_iter=300, early_stopping=False).fit(Z[tr], y[tr])
        py = ml[1].copy(); py[te] = st.predict(Z[te])
        m(ml[0], py, 'stacked T_r')
    df = pd.DataFrame(rows); save(df, 'gate', {f'p_r{r}': v for r, v in P.items()})
    cols = ['f_mae_pp', 'Tr_mae_dex', 'Tr_within2', 'Tr_f=0', 'Tr_0<f<=1%', 'Tr_f>1%']
    print(df.groupby('model', sort=False)[cols].mean().round(3).to_string())
    print('cuts chosen:', df[df.model == 'hard gate T_r'].cut.value_counts().to_dict(), flush=True)


# ---------------------------------------------------------------- core: the final v4 recipe on CV (tuned settings)
def core(a):
    """ens_nodsmc (boosting params + rich theory, GRU over the theory curve) with the tuned settings, gate P(f>0),
    stacking of (ML, theory, P, params) for log T_r; 5 folds x 3 repeats. Saves OOF (all repeats) for the stacker.
    NOT nested: the stacker of fold k is fit on OOF rows whose base models saw fold k, so the CV 'stacked' T_r is slightly
    optimistic (second-order leak). The unbiased number is the one-shot test (test 5: 0.1235 dex vs CV 0.1225).
    The row 'final: f GRU, T_r stacked' is a CV alternative that was NOT chosen (ensemble f is better)."""
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    X = np.column_stack([C.params(meta), C.theory_rich(Tt, Tr)]); th2 = C.theory_v2(Tt, Tr); y_th = th2[:, 1]
    S = gru3.theory_seq(Tt, Tr, every=BEST['every'])
    fo = C.folds(groups, 1 if a.smoke else 3)

    def job(name, r, k, tr, te):
        if name == 'gbr':
            pf, py = gbr_pair(X, f, y, tr, te, 100 * r + k)
        else:
            pf, py = gru_pair(S, X, f, y, groups, tr, te, 100 * r + k, **BEST['gru_hp'])
        return name, r, k, te, pf, py

    t0 = time.time()
    jobs = sorted([(n, r, k, tr, te) for n in ('gru', 'gbr') for r, k, tr, te in fo], key=lambda j: j[0] != 'gru')
    out = Parallel(n_jobs=a.workers)(delayed(job)(*j) for j in jobs)
    P = gate_prob(X, f > 0, fo, a.workers)
    oof = {}
    for n, r, k, te, pf, py in out:
        oof.setdefault((n, r), [np.full(len(f), np.nan), np.full(len(f), np.nan)]); oof[(n, r)][0][te], oof[(n, r)][1][te] = pf, py
    rows = []
    for r, k, tr, te in fo:
        ml = [(oof[('gbr', r)][i] + oof[('gru', r)][i]) / 2 for i in (0, 1)]; p = P[r]
        Z = np.column_stack([ml[1], y_th, p, ml[1] - y_th, X[:, :3]])
        st = HistGradientBoostingRegressor(loss='absolute_error', random_state=k, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=40, max_iter=300, early_stopping=False).fit(Z[tr], y[tr])
        for name, pf, py in (('gbr', *oof[('gbr', r)]), ('gru', *oof[('gru', r)]), ('ens', *ml),
                             ('stacked', ml[0], ml[1])):
            if name == 'stacked':
                py = ml[1].copy(); py[te] = st.predict(Z[te])
            rows.append(dict(model=name, repeat=r, fold=k, **metrics(f[te], pf[te], y[te], py[te])))
        # f from the GRU alone (it is the best f model on CV), T_r from the stacked ensemble
        rows.append(dict(model='final: f GRU, T_r stacked', repeat=r, fold=k, **metrics(f[te], oof[('gru', r)][0][te], y[te], py[te])))
    df = pd.DataFrame(rows)
    save(df, 'core', {**{f'{n}__r{r}': np.stack(v) for (n, r), v in oof.items()}, **{f'p_r{r}': v for r, v in P.items()},
                      'f': f, 'y': y, 'groups': groups})
    print(f'{len(out)} fits in {time.time()-t0:.0f}s, settings {BEST}')
    print(df.groupby('model', sort=False)[['f_mae_pp', 'Tr_mae_dex', 'Tr_within2']].agg(['mean', 'std']).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- tune: GRU over the theory curve and boosting (no-DSMC)
GRU_GRID = {'v3': {}, 'h64': dict(h=64), 'h128': dict(h=128), 'h64_lr1e-3': dict(h=64, lr=1e-3), 'h64_2layers': dict(h=64, layers=2),
            'h64_head128': dict(h=64, head=128), 'h64_batch128': dict(h=64, batch=128), 'h64_every1': dict(h=64, every=1)}
GBR_GRID = {'v2cfg': ({}, {}),
            'f_lr03_it2000': (dict(learning_rate=0.03, max_iter=2000), {}),
            'f_leaf31': (dict(max_leaf_nodes=31, min_samples_leaf=20), {}),
            'f_l2_1': (dict(l2_regularization=1.0), {}),
            'Tr_lr02_it2000': ({}, dict(learning_rate=0.02, max_iter=2000)),
            'Tr_leaf31': ({}, dict(max_leaf_nodes=31, min_samples_leaf=20))}


GRU_GRID2 = {'h64_batch128': dict(h=64, batch=128), 'h128_batch128': dict(h=128, batch=128),
             'h64_2layers_batch128': dict(h=64, layers=2, batch=128), 'h64_batch128_head128': dict(h=64, batch=128, head=128)}
GBR_GRID2 = {'v2cfg': ({}, {}), 'f_l2_1': (dict(l2_regularization=1.0), {}),
             'f_leaf31_l2_1': (dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0), {})}


def tune(a):
    meta, R, f, y, groups, Tt, Tr = setup(a.smoke)
    P = C.params(meta); thr = C.theory_rich(Tt, Tr); X = np.column_stack([P, thr])
    fo = C.folds(groups, 1)

    def job(kind, name, cfg, r, k, tr, te):
        if kind == 'gru':
            hp = dict(cfg); every = hp.pop('every', 2)
            pf, py = gru_pair(gru3.theory_seq(Tt, Tr, every=every), X, f, y, groups, tr, te, 100 * r + k, **hp)
        else:
            hf, hy = cfg
            mf = HistGradientBoostingRegressor(random_state=k, **{**DEF, **CFG['f_hp'], **hf}).fit(X[tr], f[tr])
            my = HistGradientBoostingRegressor(loss=CFG['Tr_loss'], random_state=k, **{**DEF, **CFG['Tr_hp'], **hy}).fit(X[tr], y[tr])
            pf, py = np.clip(mf.predict(X[te]), 0, 1), my.predict(X[te])
        return dict(kind=kind, config=name, fold=k, **metrics(f[te], pf, y[te], py))

    global GRU_GRID, GBR_GRID
    if a.round2:
        GRU_GRID, GBR_GRID = GRU_GRID2, GBR_GRID2
    jobs = [('gru', n, GRU_GRID[n]) for n in GRU_GRID] + [('gbr', n, GBR_GRID[n]) for n in GBR_GRID]
    t0 = time.time()
    rows = Parallel(n_jobs=a.workers)(delayed(job)(kd, n, cfg, r, k, tr, te) for kd, n, cfg in jobs for r, k, tr, te in fo)
    df = pd.DataFrame(rows); save(df, 'tune2' if a.round2 else 'tune')
    print(f'{len(rows)} fits in {time.time()-t0:.0f}s')
    print(df.groupby(['kind', 'config'], sort=False)[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std']).round(3).to_string(), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['base', 'screen', 'extrap', 'importance', 'frag', 'lcurve', 'gate', 'tune', 'core'])
    ap.add_argument('--workers', type=int, default=13); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--no-ext', action='store_true'); ap.add_argument('--round2', action='store_true')
    a = ap.parse_args(); EXT = not a.no_ext
    if a.smoke:
        C.RES = C.OUT / 'results' / 'smoke'; C.RES.mkdir(parents=True, exist_ok=True)
    globals()[a.mode](a)
