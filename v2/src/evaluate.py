"""Final evaluation on the untouched test sets (run once, after model selection by CV).
- Selection: for each target, best (kind, model) at --tobs-main by CV mean (results/cv_metrics.csv).
- Test metrics for every (t_obs, kind, model): fit on all train/val runs; gbr averaged over 3 model seeds.
- Theory baselines on test from results/theory.csv.
- Speedup per test run: full DSMC wall / (DSMC wall to t_obs + inference), and the same in DSMC steps.
Outputs: results/metrics.csv, results/metrics.md, results/test_predictions.csv, results/speedup.csv, models/best.joblib"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse, platform
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from models import make_model, KINDS, MODELS, metrics  # noqa: E402

RES = data.OUT / 'results'
SEEDS = (0, 1, 2)


def fit_predict(kind, model, to, meta, R, tr, te, f, y, seeds):
    X, names = data.features(meta, R, to, kind)
    P = {'f': [], 'Tr': []}; fitted = {}
    for s in (seeds if model == 'gbr' else seeds[:1]):
        for tgt, Y in (('f', f), ('Tr', y)):
            m = make_model(model, tgt, s).fit(X[tr], Y[tr])
            t0 = time.perf_counter(); P[tgt].append(m.predict(X[te])); dt = (time.perf_counter() - t0) / len(te)
            fitted[(tgt, s)] = (m, dt)
    return {k: np.array(v) for k, v in P.items()}, fitted, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tobs-main', type=float, default=10.)
    a = ap.parse_args()
    meta, R = data.load(); sp = data.make_split(meta)
    f, y = data.targets(meta)
    tr = np.where(meta.set_id.isin(sp['trainval_sets']))[0]; te = np.where(meta.set_id.isin(sp['test_sets']))[0]
    assert not set(meta.set_id.iloc[tr]) & set(meta.set_id.iloc[te])
    print(f'train/val {len(tr)} runs, test {len(te)} runs ({len(sp["test_sets"])} sets)', flush=True)
    cv = pd.read_csv(RES / 'cv_metrics.csv').groupby(['t_obs', 'kind', 'model']).mean(numeric_only=True).reset_index()
    best = {}
    for tgt, col in (('f', 'f_mae_pp'), ('Tr', 'Tr_mae_dex')):
        c = cv[cv.t_obs == a.tobs_main].sort_values(col).iloc[0]; best[tgt] = (c.kind, c.model)
    print('selected by CV at t_obs=%g:' % a.tobs_main, best, flush=True)

    rows, preds, bundle_parts = [], {}, {}
    for to in data.TOBS:
        for kind in KINDS:
            for model in MODELS:
                P, fitted, names = fit_predict(kind, model, to, meta, R, tr, te, f, y, SEEDS)
                per_seed = [metrics(f[te], P['f'][i], y[te], P['Tr'][i]) for i in range(len(P['f']))]
                row = dict(t_obs=to, kind=kind, model=model, n_test=len(te))
                for k in per_seed[0]:
                    v = [d[k] for d in per_seed]; row[k] = np.mean(v); row[k + '_std'] = np.std(v)
                row['infer_s_per_run'] = np.mean([dt for (_, dt) in fitted.values()])
                rows.append(row)
                preds[(to, kind, model)] = (P['f'].mean(0), P['Tr'].mean(0))
                for tgt in ('f', 'Tr'):
                    if best[tgt] == (kind, model) and to == a.tobs_main:
                        bundle_parts[tgt] = (fitted[(tgt, 0)][0], names, kind)
        print(f't_obs={to:g} done', flush=True)
    # theory baselines
    th = pd.read_csv(RES / 'theory.csv').set_index(['set_id', 'seed_idx']).loc[list(zip(meta.set_id.values[te], meta.seed_idx.values[te]))]
    for to in data.TOBS:
        for name, fc, tc in (('theory_t0', 'f_BT0', 'Tr_BT0'), ('theory_restart', f'f_BTr@{to:g}', f'Tr_BTr@{to:g}')):
            m = metrics(f[te], th[fc].values, y[te], np.log10(np.maximum(th[tc].values, 1e-300)))
            rows.append(dict(t_obs=to, kind=name, model='ode', n_test=len(te), **m))
            preds[(to, name, 'ode')] = (th[fc].values, np.log10(np.maximum(th[tc].values, 1e-300)))
    df = pd.DataFrame(rows); df.to_csv(RES / 'metrics.csv', index=False)
    # predictions table (long format)
    P = []
    for (to, kind, model), (pf, py) in preds.items():
        P.append(pd.DataFrame(dict(run=te, set_id=meta.set_id.values[te], t_obs=to, kind=kind, model=model,
                                   f_true=f[te], f_pred=pf, y_true=y[te], y_pred=py)))
    pd.concat(P).to_csv(RES / 'test_predictions.csv', index=False)
    # speedup
    grid = data.tgrid(R); S = []
    inf = df[(df.kind == best['f'][0]) & (df.model == best['f'][1])].set_index('t_obs')['infer_s_per_run']
    for to in data.TOBS:
        i = data.idx_at(grid, to)
        wall_full, wall_frag = R[te, -1, 6], R[te, i, 6]; st_full, st_frag = R[te, -1, 5], R[te, i, 5]
        S.append(pd.DataFrame(dict(run=te, t_obs=to, wall_full=wall_full, wall_frag=wall_frag, infer=2 * inf.loc[to],
                                   speedup_wall=wall_full / (wall_frag + 2 * inf.loc[to]), speedup_steps=st_full / st_frag,
                                   theory_wall=th['wall_BT0'].values)))
    S = pd.concat(S); S.to_csv(RES / 'speedup.csv', index=False)
    # model bundle
    (data.OUT / 'models').mkdir(exist_ok=True)
    bundle = dict(t_obs=a.tobs_main, model_f=bundle_parts['f'][0], features_f=bundle_parts['f'][1], kind_f=bundle_parts['f'][2],
                  model_Tr=bundle_parts['Tr'][0], features_Tr=bundle_parts['Tr'][1], kind_Tr=bundle_parts['Tr'][2],
                  target_Tr='log10 T_r(3000)', fixed=dict(e=0.98, b0=0, q=0.4, mu_s=0.12, vS=1, p=2, N=20000),
                  trained_on_sets=len(sp['trainval_sets']), versions=dict(python=platform.python_version(), sklearn=sklearn.__version__))
    joblib.dump(bundle, data.OUT / 'models' / 'best.joblib')
    # markdown table
    md = ['| t_obs | features | model | f MAE [pp] | f RMSE [pp] | log10 T_r MAE [dex] | T_r within ×2 | median speedup (wall) |', '|---|---|---|---|---|---|---|---|']
    spd = S.groupby('t_obs').speedup_wall.median()
    for _, r in df.sort_values(['t_obs', 'f_mae_pp']).iterrows():
        md.append(f"| {r.t_obs:g} | {r.kind} | {r.model} | {r.f_mae_pp:.2f} | {r.f_rmse_pp:.2f} | {r.Tr_mae_dex:.3f} | "
                  f"{100*r.Tr_within2:.0f}% | {spd.loc[r.t_obs]:.1f}× |")
    (RES / 'metrics.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('wrote results/metrics.{csv,md}, test_predictions.csv, speedup.csv, models/best.joblib', flush=True)
    print(df[df.t_obs == a.tobs_main][['kind', 'model', 'f_mae_pp', 'Tr_mae_dex', 'Tr_within2']].round(3).to_string(index=False))
    print('median speedup (wall):', spd.round(2).to_dict(), ' (steps):', S.groupby('t_obs').speedup_steps.median().round(2).to_dict())


if __name__ == '__main__':
    main()
