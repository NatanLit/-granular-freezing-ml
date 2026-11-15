"""v2 final evaluation on the FRESH test (v2/data/runs_test2, new Sobol sets 2007..2406). Run ONCE, after all CV.
The list of models is fixed in advance (v2/docs/PREREG.md); every model/feature choice comes from CV files only.

Rows (all on the same 2000 test runs):
  v1_saved_gbr / v1_saved_gru : v1 models exactly as saved (../models; t_obs=10; trained on 1606 sets)  <- reference
  v1cfg_params / v1cfg_hist   : v1 boosting config retrained on all 2007 sets (effect of more data alone)
  params_th                   : NO DSMC: parameters + two-temperature theory features, boosting
  gru                         : GRU on the N=20000 fragment, 3 seeds averaged
  hist_th                     : boosting on hist+params + theory features
  ens                         : mean of gru and hist_th (no fitted weights)
  smallN{N}_th                : boosting on hist+params + theory, fragment with N=5000/2000 particles
  theory_restart              : two-temperature ODE restarted from the DSMC state at t_obs (no ML)
Cost per run (CPU seconds, one core): DSMC fragment wall + ODE wall (theory features) + inference; all walls were measured
under the same load (14 parallel workers). speedup = full N=20000 run wall / cost; median of per-run ratios and ratio of totals.
Uncertainty: paired bootstrap over the 400 test parameter sets (all 5 seeds of a set resampled together), 2000 resamples.
Outputs: v2/results/test2_metrics.csv, test2_predictions.csv, test2_screen.csv, test2_metrics.md
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
import joblib, torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, gru, exp  # noqa: E402
from models import metrics  # noqa: E402
from theory_baseline import cool_to, f_maxwell  # noqa: E402

RES = data.OUT / 'results'; V1 = data.ROOT
GRU_TOBS = (0.1, 0.3, 1., 3., 10., 30.)
TH_TOBS = (1., 3., 10., 30.)
SEEDS = (0, 1, 2)


def theory_job(a):
    mu_k, Tt, Tr, dur = a
    t0 = time.perf_counter(); Trf = cool_to(mu_k, Tt, Tr, dur)[0]
    return Trf, time.perf_counter() - t0


def fit_gbr(X, f, y, Xt, cfg, s):
    torch.set_num_threads(1)
    return (exp.FModel(cfg['f_variant'], s, **cfg['f_hp']).fit(X, f).predict(Xt),
            exp.gbr(s, cfg['Tr_loss'], **cfg['Tr_hp']).fit(X, y).predict(Xt))


def fit_gru(S, P, f, y, groups, St, Pt, s):
    torch.set_num_threads(1)
    return gru.GRUModel('scalar', s).fit(S, P, (f, y), groups).predict(St, Pt)


def boot_ci(df_pred, ref, n=2000, seed=0):
    """Paired bootstrap over parameter sets: MAE per model and difference to the reference model."""
    rng = np.random.default_rng(seed); out = []
    sets = np.sort(df_pred.set_id.unique())
    piv = {}
    for key, g in df_pred.groupby(['model', 't_obs'], sort=False):
        g = g.sort_values(['set_id', 'seed_idx'])
        assert (g.groupby('set_id').size() == 5).all() and len(g) == 5 * len(sets), 'bootstrap assumes 5 seeds per set'
        ef = np.abs(g.f_pred.values - g.f_true.values).reshape(len(sets), -1).mean(1) * 100
        ey = np.abs(g.y_pred.values - g.y_true.values).reshape(len(sets), -1).mean(1)
        piv[key] = (ef, ey)
    B = rng.integers(0, len(sets), (n, len(sets)))
    rf, ry = piv[ref]
    for key, (ef, ey) in piv.items():
        bf, by = ef[B].mean(1), ey[B].mean(1); df_, dy_ = (ef - rf)[B].mean(1), (ey - ry)[B].mean(1)
        out.append(dict(model=key[0], t_obs=key[1], f_ci_lo=np.quantile(bf, .025), f_ci_hi=np.quantile(bf, .975),
                        Tr_ci_lo=np.quantile(by, .025), Tr_ci_hi=np.quantile(by, .975),
                        df_vs_ref=(ef - rf).mean(), df_vs_ref_lo=np.quantile(df_, .025), df_vs_ref_hi=np.quantile(df_, .975),
                        dTr_vs_ref=(ey - ry).mean(), dTr_vs_ref_lo=np.quantile(dy_, .025), dTr_vs_ref_hi=np.quantile(dy_, .975)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--dry-run', action='store_true', help='use 400 TRAIN sets as a stand-in test (code check, no real test)')
    a = ap.parse_args()
    meta, R, f, y, groups = exp.train_data()
    if a.dry_run:
        fake = np.isin(meta.set_id, np.unique(meta.set_id)[-400:]); out_tag = 'dryrun_'; OUTD = RES / 'dryrun'; OUTD.mkdir(exist_ok=True)  # code-check outputs kept apart
        tm, TR = meta[fake].reset_index(drop=True), R[fake]; meta, R, f, y, groups = meta[~fake].reset_index(drop=True), R[~fake], f[~fake], y[~fake], groups[~fake]
        frag_test_dir = data.FRAG_DIR
    else:
        tm, TR = data.load(run_dir=data.TEST2_DIR, cache=data.OUT / 'data' / 'test2_cache.npz'); out_tag = 'test2_'; OUTD = RES
        assert len(tm) == 2000 and not set(tm.set_id) & set(meta.set_id)
        frag_test_dir = data.TEST2_FRAG_DIR
    ft, yt = data.targets(tm); grid = data.tgrid(TR); full_wall = TR[:, -1, 6]
    cfg = exp.best_config(); v1cfg = dict(f_variant='sq', f_hp={}, Tr_loss='squared_error', Tr_hp={})
    _, ode_wall = exp.theory_features(tm, TR, 1., False)
    rows, preds = [], []

    def add(name, to, pf, py, cost, extra=None):
        m = metrics(ft, pf, yt, py)
        sp_med = float(np.median(full_wall / cost)) if cost is not None else np.nan
        sp_tot = float(full_wall.sum() / cost.sum()) if cost is not None else np.nan
        rows.append(dict(model=name, t_obs=to, t_end=float(grid[data.idx_at(grid, to)]) if to else 0., speedup_med=sp_med, speedup_total=sp_tot,
                         cost_med_s=float(np.median(cost)) if cost is not None else np.nan, **m, **(extra or {})))
        preds.append(pd.DataFrame(dict(model=name, t_obs=to, set_id=tm.set_id.values, seed_idx=tm.seed_idx.values,
                                       f_true=ft, f_pred=pf, y_true=yt, y_pred=py)))
        print(f'{name:16s} t_obs={to:<4g} f {m["f_mae_pp"]:.3f} pp  Tr {m["Tr_mae_dex"]:.3f} dex  x2 {m["Tr_within2"]:.2f}  '
              f'speedup med {sp_med:.1f} tot {sp_tot:.1f}', flush=True)

    # ---- v1 saved models (t_obs = 10)
    b = joblib.load(V1 / 'models' / 'best.joblib'); to = b['t_obs']; i = data.idx_at(grid, to)
    Xf, _ = data.features(tm, TR, to, b['kind_f']); Xr, _ = data.features(tm, TR, to, b['kind_Tr'])
    t0 = time.perf_counter(); pf1, py1 = b['model_f'].predict(Xf), b['model_Tr'].predict(Xr)
    INF = (time.perf_counter() - t0) / len(tm)  # measured batched inference per run (2 boosting models); ms-scale, same for all ML rows
    add('v1_saved_gbr', to, pf1, py1, TR[:, i, 6] + INF)
    g = torch.load(V1 / 'models' / 'gru.pt', weights_only=False); gm = gru.GRUModel('scalar'); gm.net = gru.Net(2)
    gm.net.load_state_dict(g['state']); [setattr(gm, k, v) for k, v in g['norm'].items()]
    S, P, _ = gru.seq_inputs(tm, TR, g['t_obs']); pf, py = gm.predict(S, P)
    add('v1_saved_gru', g['t_obs'], pf, py, TR[:, i, 6] + INF)

    # ---- boosting jobs (3 seeds each, parallel)
    Xp, _ = data.features(meta, R, 1., 'params'); Xpt, _ = data.features(tm, TR, 1., 'params')
    Th0, _ = exp.theory_features(meta, R, 1., False); Th0t, _ = exp.theory_features(tm, TR, 1., False)
    spec = {('v1cfg_params', 0.): (Xp, Xpt, v1cfg, f, y, None), ('params_th', 0.): (np.column_stack([Xp, Th0]), np.column_stack([Xpt, Th0t]), cfg, f, y, None)}
    for to in GRU_TOBS:
        X, _ = data.features(meta, R, to, 'hist+params'); Xt, _ = data.features(tm, TR, to, 'hist+params')
        spec[('v1cfg_hist', to)] = (X, Xt, v1cfg, f, y, None)
        if to in TH_TOBS:
            Th, _ = exp.theory_features(meta, R, to); Tht, _ = exp.theory_features(tm, TR, to)
            spec[('hist_th', to)] = (np.column_stack([X, Th]), np.column_stack([Xt, Tht]), cfg, f, y, None)
    for N in (5000, 2000):
        fm, FR = exp.frag_data(meta, N)
        tfm, TFR = data.load(run_dir=frag_test_dir / f'N{N}', cache=data.OUT / 'data' / f'{out_tag}frag_cache_N{N}.npz')
        key = dict(zip(zip(tfm.set_id, tfm.seed_idx), range(len(tfm)))); ix = np.array([key[k] for k in zip(tm.set_id, tm.seed_idx)])
        tfm, TFR = tfm.iloc[ix].reset_index(drop=True), TFR[ix]
        for to in (10., 30.):
            X, _ = data.features(fm, FR, to, 'hist+params'); Xt, _ = data.features(tfm, TFR, to, 'hist+params')
            Th, _ = exp.theory_features(fm, FR, to); Tht, _ = exp.theory_features(tfm, TFR, to)
            spec[(f'smallN{N}_th', to)] = (np.column_stack([X, Th]), np.column_stack([Xt, Tht]), cfg, f, y, TFR[:, data.idx_at(data.tgrid(TFR), to), 6])
    keys = list(spec); t0 = time.time()
    res = Parallel(n_jobs=a.workers)(delayed(fit_gbr)(spec[k][0], spec[k][3], spec[k][4], spec[k][1], spec[k][2], s) for k in keys for s in SEEDS)
    print(f'{len(res)} boosting fits in {time.time()-t0:.0f}s', flush=True)
    G = {k: (np.mean([r[0] for r in res[j * 3:(j + 1) * 3]], 0), np.mean([r[1] for r in res[j * 3:(j + 1) * 3]], 0)) for j, k in enumerate(keys)}

    # ---- GRU jobs
    t0 = time.time(); gjobs = []
    for to in GRU_TOBS:
        S, P, _ = gru.seq_inputs(meta, R, to); St, Pt, _ = gru.seq_inputs(tm, TR, to)
        gjobs += [(to, s, delayed(fit_gru)(S, P, f, y, groups, St, Pt, s)) for s in SEEDS]
    gres = Parallel(n_jobs=a.workers)([j for _, _, j in gjobs])
    print(f'{len(gres)} GRU fits in {time.time()-t0:.0f}s', flush=True)
    GR = {to: (np.mean([r[0] for (t, _, _), r in zip(gjobs, gres) if t == to], 0), np.mean([r[1] for (t, _, _), r in zip(gjobs, gres) if t == to], 0)) for to in GRU_TOBS}

    # ---- rows
    add('v1cfg_params', 0., *G[('v1cfg_params', 0.)], None, dict(note='no DSMC'))
    add('params_th', 0., *G[('params_th', 0.)], ode_wall + INF, dict(note='no DSMC, theory ODE only'))
    for to in GRU_TOBS:
        frag = TR[:, data.idx_at(grid, to), 6]
        add('v1cfg_hist', to, *G[('v1cfg_hist', to)], frag + INF)
        add('gru', to, *GR[to], frag + INF)
        if to in TH_TOBS:
            add('hist_th', to, *G[('hist_th', to)], frag + ode_wall + INF)
            pe = (GR[to][0] + G[('hist_th', to)][0]) / 2, (GR[to][1] + G[('hist_th', to)][1]) / 2
            add('ens', to, *pe, frag + ode_wall + 2 * INF)
    for N in (5000, 2000):
        for to in (10., 30.):
            add(f'smallN{N}_th', to, *G[(f'smallN{N}_th', to)], spec[(f'smallN{N}_th', to)][5] + ode_wall + INF)

    # ---- theory restarted from the DSMC state at t_obs
    for to in (1., 10.):
        i = data.idx_at(grid, to)
        with Pool(a.workers) as pool:
            r = pool.map(theory_job, [(tm.mu_k.iloc[k], TR[k, i, 1], TR[k, i, 2], 3000. - TR[k, i, 0]) for k in range(len(tm))], chunksize=8)
        Tr = np.array([x[0] for x in r]); w = np.array([x[1] for x in r])
        add('theory_restart', to, f_maxwell(Tr), np.log10(np.maximum(Tr, 1e-300)), TR[:, i, 6] + w)

    # ---- screening classifier (params only). cut fixed from CV: largest cut whose mean CV recall >= 0.99
    from sklearn.ensemble import HistGradientBoostingClassifier
    cs = pd.read_csv(RES / 'cv_screen.csv')
    csm = cs.groupby(['threshold', 'cut']).agg(recall=('recall', 'mean'), recall_min=('recall', 'min'), flagged=('frac_flagged', 'mean')).reset_index()
    sc = []
    for thr in sorted(csm.threshold.unique()):
        ok = csm[(csm.threshold == thr) & (csm.recall >= 0.99)]
        row = ok.sort_values('cut').iloc[-1] if len(ok) else csm[csm.threshold == thr].sort_values('cut').iloc[0]
        p = HistGradientBoostingClassifier(random_state=0, **exp.DEFAULT).fit(Xp, f > thr).predict_proba(Xpt)[:, 1]
        lab = ft > thr; miss = lab & (p < row.cut)
        sc.append(dict(threshold=thr, cut=row.cut, cv_recall=row.recall, cv_recall_min_fold=row.recall_min, cv_flagged=row.flagged,
                       test_recall=float((p[lab] >= row.cut).mean()), test_flagged=float((p >= row.cut).mean()), test_base_rate=float(lab.mean()),
                       test_missed_max_f_pp=float(100 * ft[miss].max()) if miss.any() else 0.))
    sc = pd.DataFrame(sc); sc.to_csv(OUTD / f'{out_tag}screen.csv', index=False); print(sc.round(3).to_string(index=False))

    df = pd.DataFrame(rows); P = pd.concat(preds)
    ci = boot_ci(P, ('v1_saved_gbr', 10.)); df = df.merge(ci, on=['model', 't_obs'])
    df.to_csv(OUTD / f'{out_tag}metrics.csv', index=False); P.to_csv(OUTD / f'{out_tag}predictions.csv', index=False)
    md = ['| model | t_obs (actual end) | f MAE [pp] (95% CI) | log10 T_r(3000) MAE [dex] (95% CI) | T_r within ×2 | speedup median / total |',
          '|---|---|---|---|---|---|']
    for _, r in df.iterrows():
        sp = 'no DSMC, ms' if np.isnan(r.speedup_med) else f'{r.speedup_med:.1f}× / {r.speedup_total:.1f}×'
        md.append(f'| {r.model} | {r.t_obs:g} ({r.t_end:.3g}) | {r.f_mae_pp:.3f} ({r.f_ci_lo:.3f}–{r.f_ci_hi:.3f}) | '
                  f'{r.Tr_mae_dex:.3f} ({r.Tr_ci_lo:.3f}–{r.Tr_ci_hi:.3f}) | {100*r.Tr_within2:.0f}% | {sp} |')
    (OUTD / f'{out_tag}metrics.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'wrote {OUTD}/{out_tag}*', flush=True)


if __name__ == '__main__':
    main()
