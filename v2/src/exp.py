"""v2 experiments, grouped CV on the train/val sets ONLY (fresh test in data/runs_test2 is never loaded here).
Same folds as v1 (data.group_folds, 5 folds x 3 repeats) over all 2007 v1 sets.

  tune   : gradient-boosting hyper-parameters + f model variants (squared / absolute loss / hurdle), hist+params, t_obs 1 and 10
  tobs   : error vs fragment length incl. shorter fragments t_obs = 0.1, 0.3 (best config from 'tune')
  budget : stop the fragment at a fixed budget of DSMC steps instead of a fixed time
  smalln : fragment simulated with N = 5000 / 2000 particles (targets from the full N=20000 runs)
  screen : params-only classifier "freezing f(3000) > threshold" for a cheap first pass over a parameter scan
Usage: python v2/src/exp.py <name> [--workers 14]   -> v2/results/cv_<name>.csv
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from models import metrics  # noqa: E402

RES = data.OUT / 'results'
BEST_JSON = RES / 'best_config.json'
DEFAULT = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1e-3, max_iter=400,
               early_stopping=False)  # sklearn 'auto' would switch it on for > 10000 rows (final fits), not in CV folds


# ---------------------------------------------------------------- models
def gbr(seed, loss='squared_error', **hp):
    return HistGradientBoostingRegressor(loss=loss, random_state=seed, **{**DEFAULT, **hp})


class FModel:
    """f(3000) in [0,1]. variant: 'sq' (v1), 'abs' (absolute loss = targets the MAE we report),
    'hurdle' (classifier f>0, regressor on f>0 runs, predict 0 when P(f>0) < 0.5)."""
    def __init__(self, variant, seed=0, **hp):
        self.v, self.seed, self.hp = variant, seed, hp

    def fit(self, X, f):
        if self.v == 'hurdle':
            pos = f > 0
            self.c = HistGradientBoostingClassifier(random_state=self.seed, **{**DEFAULT, **self.hp}).fit(X, pos)
            self.r = gbr(self.seed, 'absolute_error', **self.hp).fit(X[pos], f[pos])
        else:
            self.r = gbr(self.seed, 'squared_error' if self.v == 'sq' else 'absolute_error', **self.hp).fit(X, f)
        return self

    def predict(self, X):
        p = self.r.predict(X)
        if self.v == 'hurdle':
            p = np.where(self.c.predict_proba(X)[:, 1] >= 0.5, p, 0.)
        return np.clip(p, 0., 1.)


def best_config():
    if BEST_JSON.exists():
        return json.loads(BEST_JSON.read_text())
    return dict(f_variant='sq', f_hp={}, Tr_loss='squared_error', Tr_hp={})


def fit_eval(X, f, y, tr, va, cfg, seed):
    pf = FModel(cfg['f_variant'], seed, **cfg['f_hp']).fit(X[tr], f[tr]).predict(X[va])
    py = gbr(seed, cfg['Tr_loss'], **cfg['Tr_hp']).fit(X[tr], y[tr]).predict(X[va])
    return metrics(f[va], pf, y[va], py)


# ---------------------------------------------------------------- data
def train_data():
    meta, R = data.load(); sp = data.make_split(meta)
    assert set(meta.set_id) <= set(sp['trainval_sets']) and not set(meta.set_id) & set(sp['test_sets'])
    f, y = data.targets(meta)
    return meta, R, f, y, meta.set_id.values


def budget_features(meta, R, B):
    """Fragment stopped at the last output time where the cumulative DSMC step count <= B (per run).
    Features: params, t=0 state, state at stop, state at ~t_stop/3, log-slopes, log10 t_stop. No data after the stop."""
    O = data.observables(R); n = len(R)
    ok = R[:, :, 5] <= B; ok[:, 0] = True
    i = np.maximum(ok.cumprod(1).sum(1) - 1, 1)               # last index (prefix) within budget, >= first output
    ts = R[np.arange(n), i, 0]
    j = np.array([max(data.idx_at(data.tgrid(R), t / 3), 1) for t in ts]); j = np.minimum(j, i - 1); j = np.maximum(j, 0)
    rr = np.arange(n)
    P = np.column_stack([np.log10(meta.Tt0.values), np.log10(meta.theta0.values), np.log10(meta.mu_k.values)])
    dl = np.log10(np.maximum(ts, 1e-12) / np.maximum(R[rr, j, 0], 1e-3))[:, None]
    X = np.column_stack([P, O[:, 0], O[rr, i], O[rr, j], (O[rr, i] - O[rr, j]) / np.maximum(dl, 1e-3), np.log10(ts)])
    return X, i


def frag_data(meta, N):
    """Small-N fragments aligned row by row with the full-run meta (same set_id, seed_idx)."""
    fm, FR = data.load(run_dir=data.FRAG_DIR / f'N{N}', cache=data.OUT / 'data' / f'frag_cache_N{N}.npz')
    key = dict(zip(zip(fm.set_id, fm.seed_idx), range(len(fm))))
    idx = np.array([key[(s, k)] for s, k in zip(meta.set_id, meta.seed_idx)])
    fm, FR = fm.iloc[idx].reset_index(drop=True), FR[idx]
    assert (fm.set_id.values == meta.set_id.values).all() and (fm.N == N).all()
    return fm, FR


def theory_features(meta, R, t_obs, with_fragment=True):
    """Two-temperature theory from t=0 (parameters only, v2/data/theory_t0.npz): log T_t, T_r at t_obs and 3000,
    Maxwell-tail f of the theory T_r(3000); with a fragment also DSMC minus theory at t_obs (log T_t, log T_r)."""
    z = np.load(data.OUT / 'data' / 'theory_t0.npz'); row = dict(zip(z['set_id'].tolist(), range(len(z['set_id']))))
    ix = np.array([row[s] for s in meta.set_id.values])
    return theory_cols(z['lTt'][ix], z['lTr'][ix], R, t_obs, with_fragment), z['wall'][ix]


def theory_cols(Tt, Tr, R, t_obs, with_fragment=True):
    """Theory-feature columns from theory log10 T_t, T_r on the output grid (rows = runs). Shared by training and demo."""
    from theory_baseline import f_maxwell
    cols = [Tt[:, -1], Tr[:, -1], f_maxwell(10 ** Tr[:, -1])]
    if with_fragment:
        i = data.idx_at(data.tgrid(R), t_obs)
        cols += [Tt[:, i], Tr[:, i], np.log10(R[:, i, 1]) - Tt[:, i], np.log10(R[:, i, 2]) - Tr[:, i]]
    return np.column_stack(cols)


def set_mean(v, groups):
    return pd.Series(v).groupby(groups).transform('mean').values


# ---------------------------------------------------------------- experiments
def run(jobs, workers, name):
    t0 = time.time()
    rows = Parallel(n_jobs=workers)(delayed(lambda info, *a: {**info, **fit_eval(*a)})(info, *a) for info, a in jobs)
    df = pd.DataFrame(rows); RES.mkdir(exist_ok=True); df.to_csv(RES / f'cv_{name}.csv', index=False)
    print(f'{len(jobs)} fits in {time.time()-t0:.0f}s -> results/cv_{name}.csv', flush=True)
    return df


def summary(df, by):
    s = df.groupby(by)[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std']).round(3)
    print(s.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('name', choices=['tune', 'tobs', 'budget', 'smalln', 'screen', 'oof', 'theory'])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2)); a = ap.parse_args()
    meta, R, f, y, groups = train_data()
    folds = list(data.group_folds(groups, 5, 3))
    print(f'train/val {len(meta)} runs, {len(np.unique(groups))} sets', flush=True)
    jobs = []

    if a.name == 'tune':
        # stage 1 (1 repeat x 5 folds): grid; f variants and T_r losses share the same feature matrix
        grid = [dict(learning_rate=lr, max_leaf_nodes=ml, min_samples_leaf=ms, max_iter=it)
                for lr, ml, ms, it in itertools.product((0.03, 0.06), (15, 31, 63), (10, 40), (400, 1000))]
        for to in (1., 10.):
            X, _ = data.features(meta, R, to, 'hist+params')
            for g, (fv, tl) in itertools.product(range(len(grid)), [('sq', 'squared_error'), ('abs', 'absolute_error'), ('hurdle', 'squared_error')]):
                cfg = dict(f_variant=fv, f_hp=grid[g], Tr_loss=tl, Tr_hp=grid[g])
                for r, k, tr, va in folds[:5]:
                    jobs.append((dict(t_obs=to, f_variant=fv, Tr_loss=tl, hp=g, **grid[g], repeat=r, fold=k), (X, f, y, tr, va, cfg, k)))
        df = run(jobs, a.workers, 'tune')
        m = df.groupby(['t_obs', 'f_variant', 'hp']).f_mae_pp.mean().unstack('t_obs')
        t = df.groupby(['t_obs', 'Tr_loss', 'hp']).Tr_mae_dex.mean().unstack('t_obs')
        # choose by the mean over the two fragment lengths of the error relative to the v1 default (hp with default values)
        fb = (m / m.min()).mean(1).idxmin(); tb = (t / t.min()).mean(1).idxmin()
        best = dict(f_variant=fb[0], f_hp=grid[fb[1]], Tr_loss=tb[0], Tr_hp=grid[tb[1]],
                    cv_f_mae_pp=m.loc[fb].round(3).to_dict(), cv_Tr_mae_dex=t.loc[tb].round(3).to_dict(), note='selected on CV (1 repeat x 5 folds), train/val only')
        print('f   top-5:\n', m.loc[(m / m.min()).mean(1).sort_values().index[:5]].round(3).to_string())
        print('Tr  top-5:\n', t.loc[(t / t.min()).mean(1).sort_values().index[:5]].round(3).to_string())
        BEST_JSON.write_text(json.dumps(best, indent=1, default=float)); print('best:', best)
        return

    cfg = best_config(); v1 = dict(f_variant='sq', f_hp={}, Tr_loss='squared_error', Tr_hp={})
    print('config:', cfg, flush=True)
    if a.name == 'tobs':
        for to in (0.1, 0.3, 1., 3., 10., 30.):
            for kind in ('last+params', 'hist+params'):
                X, _ = data.features(meta, R, to, kind)
                for cname, c in (('v1', v1), ('v2', cfg)):
                    for r, k, tr, va in folds:
                        jobs.append((dict(t_obs=to, kind=kind, config=cname, repeat=r, fold=k), (X, f, y, tr, va, c, 100 * r + k)))
        summary(run(jobs, a.workers, 'tobs'), ['t_obs', 'kind', 'config'])
    elif a.name == 'budget':
        grid = data.tgrid(R); rows_cost = []
        for to in (0.3, 1., 3., 10.):
            i = data.idx_at(grid, to)
            B = float(np.median(R[:, i, 5]))       # same median DSMC cost as the fixed-time fragment t_obs
            X, ib = budget_features(meta, R, B)
            sp_b = R[:, -1, 6] / R[np.arange(len(R)), ib, 6]; sp_t = R[:, -1, 6] / R[:, i, 6]
            rows_cost.append(dict(t_obs_equiv=to, budget_steps=B, speedup_med_budget=np.median(sp_b), speedup_med_time=np.median(sp_t),
                                  t_stop_q10=np.quantile(R[np.arange(len(R)), ib, 0], .1), t_stop_q90=np.quantile(R[np.arange(len(R)), ib, 0], .9)))
            for r, k, tr, va in folds:
                jobs.append((dict(t_obs_equiv=to, budget_steps=B, repeat=r, fold=k), (X, f, y, tr, va, cfg, 100 * r + k)))
        c = pd.DataFrame(rows_cost); c.to_csv(RES / 'budget_cost.csv', index=False); print(c.round(3).to_string())
        summary(run(jobs, a.workers, 'budget'), ['t_obs_equiv'])
    elif a.name == 'smalln':
        cost = []
        for N in (5000, 2000):
            fm, FR = frag_data(meta, N); g = data.tgrid(FR)
            for to in (1., 3., 10., 30.):
                i = data.idx_at(g, to)
                cost.append(dict(N=N, t_obs=to, speedup_med=float(np.median(meta.wall_s.values / FR[:, i, 6])),
                                 frag_wall_med_s=float(np.median(FR[:, i, 6]))))
                for kind in ('last+params', 'hist+params'):
                    X, _ = data.features(fm, FR, to, kind)
                    for r, k, tr, va in folds:
                        jobs.append((dict(N=N, t_obs=to, kind=kind, repeat=r, fold=k), (X, f, y, tr, va, cfg, 100 * r + k)))
        c = pd.DataFrame(cost); c.to_csv(RES / 'smalln_cost.csv', index=False); print(c.round(2).to_string())
        summary(run(jobs, a.workers, 'smalln'), ['N', 't_obs', 'kind'])
    elif a.name == 'oof':
        # out-of-fold predictions (same 15 splits as GRU CV) for CV-level ensembles: v2/results/oof_gbr.npz
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        def job(key, X, c, r, k, tr, va):
            if c == 'mlp':   # params only, fit on per-set means (seed noise averaged), smooth interpolation in 3-D
                d = pd.DataFrame(X[tr]).assign(f=f[tr], y=y[tr], s=groups[tr]).groupby('s').mean()
                Xs = d.drop(columns=['f', 'y']).values
                mk = lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=3000, learning_rate_init=3e-3,
                                                                          alpha=1e-5, random_state=100 * r + k))
                pf = np.clip(mk().fit(Xs, d.f.values).predict(X[va]), 0, 1); py = mk().fit(Xs, d.y.values).predict(X[va])
            else:
                pf = FModel(c['f_variant'], 100 * r + k, **c['f_hp']).fit(X[tr], f[tr]).predict(X[va])
                py = gbr(100 * r + k, c['Tr_loss'], **c['Tr_hp']).fit(X[tr], y[tr]).predict(X[va])
            return key, r, va, pf, py
        Xp, _ = data.features(meta, R, 1., 'params')
        for c in ('mlp', 'v1', 'v2'):
            cc = c if c == 'mlp' else (v1 if c == 'v1' else cfg)
            for r, k, tr, va in folds:
                jobs.append(delayed(job)(f'params|{c}', Xp, cc, r, k, tr, va))
        for to in (0.1, 0.3, 1., 3., 10., 30.):
            for kind in ('last+params', 'hist+params'):
                X, _ = data.features(meta, R, to, kind)
                for c, cc in (('v1', v1), ('v2', cfg)):
                    for r, k, tr, va in folds:
                        jobs.append(delayed(job)(f'{to:g}|{kind}|{c}', X, cc, r, k, tr, va))
        t0 = time.time(); out = Parallel(n_jobs=a.workers)(jobs); O = {}
        for key, r, va, pf, py in out:
            O.setdefault(key, np.full((3, 2, len(f)), np.nan)); O[key][r, 0, va] = pf; O[key][r, 1, va] = py
        np.savez(RES / 'oof_gbr.npz', keys=np.array(list(O)), P=np.stack(list(O.values())), f=f, y=y, set_id=groups)
        print(f'{len(jobs)} fits in {time.time()-t0:.0f}s -> results/oof_gbr.npz', flush=True)
    elif a.name == 'theory':
        # theory-prior features and set-mean targets; out-of-fold predictions saved for CV ensembles
        fm_ = set_mean(f, groups); ym_ = set_mean(y, groups)
        def job(key, X, tgt_mean, r, k, tr, va):
            ff, yy = (fm_, ym_) if tgt_mean else (f, y)
            pf = FModel(cfg['f_variant'], 100 * r + k, **cfg['f_hp']).fit(X[tr], ff[tr]).predict(X[va])
            py = gbr(100 * r + k, cfg['Tr_loss'], **cfg['Tr_hp']).fit(X[tr], yy[tr]).predict(X[va])
            return key, r, va, pf, py
        Xp, _ = data.features(meta, R, 1., 'params'); Th0, _ = theory_features(meta, R, 1., False)
        variants = {'params|gbr': (Xp, False), 'params|gbr|setmean': (Xp, True),
                    'params+th|gbr': (np.column_stack([Xp, Th0]), False), 'params+th|gbr|setmean': (np.column_stack([Xp, Th0]), True)}
        for to in (1., 3., 10., 30.):
            X, _ = data.features(meta, R, to, 'hist+params'); Th, _ = theory_features(meta, R, to)
            variants[f'{to:g}|hist+params+th'] = (np.column_stack([X, Th]), False)
        for N in (5000, 2000):
            fm, FR = frag_data(meta, N)
            for to in (10., 30.):
                X, _ = data.features(fm, FR, to, 'hist+params'); Th, _ = theory_features(fm, FR, to)
                variants[f'N{N}|{to:g}|hist+params'] = (X, False)
                variants[f'N{N}|{to:g}|hist+params|setmean'] = (X, True)
                variants[f'N{N}|{to:g}|hist+params+th|setmean'] = (np.column_stack([X, Th]), True)
                variants[f'N{N}|{to:g}|hist+params+th'] = (np.column_stack([X, Th]), False)
        jobs = [delayed(job)(key, X, m, r, k, tr, va) for key, (X, m) in variants.items() for r, k, tr, va in folds]
        t0 = time.time(); out = Parallel(n_jobs=a.workers)(jobs); O = {}
        for key, r, va, pf, py in out:
            O.setdefault(key, np.full((3, 2, len(f)), np.nan)); O[key][r, 0, va] = pf; O[key][r, 1, va] = py
        np.savez(RES / 'oof_theory.npz', keys=np.array(list(O)), P=np.stack(list(O.values())), f=f, y=y, set_id=groups)
        rows = []
        for key, P in O.items():
            for r in range(3):
                m = metrics(f, P[r, 0], y, P[r, 1]); rows.append(dict(variant=key, repeat=r, **m))
        df = pd.DataFrame(rows); df.to_csv(RES / 'cv_theory.csv', index=False)
        print(f'{len(jobs)} fits in {time.time()-t0:.0f}s', flush=True)
        print(df.groupby('variant', sort=False)[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std']).round(3).to_string(), flush=True)
    elif a.name == 'screen':
        X, _ = data.features(meta, R, 1., 'params')
        rows = []
        for thr in (0., 1e-3, 1e-2):
            lab = f > thr
            def job(r, k, tr, va, thr=thr, lab=lab):
                p = HistGradientBoostingClassifier(random_state=100 * r + k, **DEFAULT).fit(X[tr], lab[tr]).predict_proba(X[va])[:, 1]
                return [dict(threshold=thr, repeat=r, fold=k, cut=c, recall=float((p[lab[va]] >= c).mean()),
                             frac_flagged=float((p >= c).mean()), base_rate=float(lab[va].mean())) for c in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)]
            for res in Parallel(n_jobs=a.workers)(delayed(job)(r, k, tr, va) for r, k, tr, va in folds):
                rows += res
        df = pd.DataFrame(rows); df.to_csv(RES / 'cv_screen.csv', index=False)
        print(df.groupby(['threshold', 'cut'])[['recall', 'frac_flagged', 'base_rate']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
