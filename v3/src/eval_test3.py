"""v3 final evaluation on the fresh test (sets 2407..2806, 400 sets x 5 seeds = 2000 runs), run ONCE.
All models and settings are fixed before (v3/docs/PREREG_v3.md); every model evaluated here was run on CV first.
Final models are trained on all 2407 train/val sets, mean over model seeds 0, 1, 2.

Cost per run (CPU s, one core, all walls measured under the same ~13-process load): DSMC fragment wall (if any) +
theory ODE wall (fast theory, if used) + measured inference time. speedup = full N=20000 wall / cost (median, total).
Also: v2 shipped models on the same test (v2 cost with the ORIGINAL theory ODE, re-timed on the test sets),
paired bootstrap CIs over sets, errors by regime, conformal intervals from CV residuals (Mondrian by predicted f),
"trust or run DSMC" policy, screening classifiers with CV-fixed cuts, break-even point of the dataset cost.

Usage: python v3/src/eval_test3.py [--dry-run] [--workers 13]
  --dry-run: stand-in test = last 400 train/val sets, trained on the rest (code check; outputs in results/dryrun/)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import data, metrics  # noqa: E402
import exp3, gru3  # noqa: E402

SEEDS = (0, 1, 2)
NODSMC = ['theory_only', 'theory_linear', 'ridge_params_thrich', 'gbr_params', 'gbr_params_thrich', 'delta_thrich', 'gru_theory']
FRAG_N, FRAG_T = (2000, 20000), (0.3, 1., 3., 10.)
REGIMES = [('f = 0', 0, 0), ('0 < f <= 1%', 1e-12, 0.01), ('1% < f <= 10%', 0.01 + 1e-12, 0.1), ('f > 10%', 0.1 + 1e-12, 1.)]
PRED_BINS = [0., 1e-3, 1e-2, 1e-1, 1.01]           # Mondrian bins of the PREDICTED f for conformal intervals


# ---------------------------------------------------------------- fitting
def fit_predict(kind, X, Xt, f, y, groups, seed, S=None, St=None):
    if kind == 'gbr':
        return exp3.gbr_pair(np.vstack([X, Xt]), np.r_[f, np.zeros(len(Xt))], np.r_[y, np.zeros(len(Xt))],
                             np.arange(len(X)), np.arange(len(X), len(X) + len(Xt)), seed)
    if kind == 'delta':        # S, St = (theory f, theory log T_r) for train / test rows
        (fth, yth), (fth_t, yth_t) = S, St
        pf, py = exp3.gbr_pair(np.vstack([X, Xt]), np.r_[f - fth, np.zeros(len(Xt))], np.r_[y - yth, np.zeros(len(Xt))],
                               np.arange(len(X)), np.arange(len(X), len(X) + len(Xt)), seed, clip=False)
        return np.clip(pf + fth_t, 0, 1), py + yth_t
    if kind == 'ridge':
        return exp3.ridge_pair(np.vstack([X, Xt]), np.r_[f, np.zeros(len(Xt))], np.r_[y, np.zeros(len(Xt))],
                               np.arange(len(X)), np.arange(len(X), len(X) + len(Xt)))
    if kind == 'gru':
        m = gru3.GRU(seed).fit(S, X, f, y, groups)
        t0 = time.perf_counter(); out = m.predict(St, Xt); return (*out, (time.perf_counter() - t0) / len(Xt))
    raise ValueError(kind)


def inference_time(kind, X, Xt, f, y, groups):
    """measured per-run inference time of one fitted model (boosting / ridge), on the test rows."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=1000, max_leaf_nodes=63, early_stopping=False).fit(X, y)
    t0 = time.perf_counter(); m.predict(Xt); m.predict(Xt); return (time.perf_counter() - t0) / len(Xt)


def orig_ode(s):
    """v2 cost reference: ORIGINAL theory.py ODE (slow quad), timed on the test sets."""
    import gen_dataset as g
    Tt0, th0, mk = g.param_set(s); M = g.Model(mu_k=mk, **g.FIXED); grid = g.touts()
    t0 = time.perf_counter(); _, yv = M.cool(Tt0, th0 * Tt0, grid[-1], teval=grid); w = time.perf_counter() - t0
    return s, np.log10(np.maximum(yv[0], 1e-300)), np.log10(np.maximum(yv[1], 1e-300)), w


# ---------------------------------------------------------------- uncertainty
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


def conformal_widths(oof_f, oof_y, f, y, alpha=0.1):
    """Mondrian split-conformal half-widths per predicted-f bin from CV out-of-fold residuals (one CV repeat)."""
    b = np.digitize(oof_f, PRED_BINS) - 1; W = {}
    for j in range(len(PRED_BINS) - 1):
        m = b == j
        if m.sum() < 20:
            W[j] = (np.inf, np.inf); continue
        n = m.sum(); q = min(1., np.ceil((n + 1) * (1 - alpha)) / n)
        W[j] = (float(np.quantile(np.abs(oof_f[m] - f[m]), q)), float(np.quantile(np.abs(oof_y[m] - y[m]), q)))
    return W


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=13); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='with --dry-run: every 8th set, one seed, t_obs=1 only (fast code check)')
    a = ap.parse_args()
    global SEEDS, FRAG_T
    meta, R, f, y, groups = C.trainval()
    if a.smoke:
        assert a.dry_run
        SEEDS, FRAG_T = (0,), (1.,)
        ug = np.unique(groups); rng = np.random.default_rng(0)        # random subset (strided Sobol subsets are degenerate)
        keep = np.isin(groups, rng.choice(ug[ug < 2007], 250, replace=False)) | np.isin(groups, rng.choice(ug[ug >= 2007], 50, replace=False))
        meta, R, f, y, groups = meta[keep].reset_index(drop=True), R[keep], f[keep], y[keep], groups[keep]
    if a.dry_run:
        fake = groups >= 2007; OUTD = C.RES / 'dryrun'; tag = 'dryrun_'
        tm, TR, ft, yt, tg = meta[fake].reset_index(drop=True), R[fake], f[fake], y[fake], groups[fake]
        meta, R, f, y, groups = meta[~fake].reset_index(drop=True), R[~fake], f[~fake], y[~fake], groups[~fake]
        frag_dirs_test, frag_tag = C.FRAG_DIRS, 'frag_trainval'
    else:
        tm, TR, ft, yt, tg = C.test3(); OUTD = C.RES; tag = 'test3_'
        assert len(tm) == 2000 and not set(tg) & set(groups)
        frag_dirs_test, frag_tag = [C.TEST3_FRAG], 'frag_test3'
    OUTD.mkdir(parents=True, exist_ok=True)
    grid = data.tgrid(TR); full_wall = TR[:, -1, 6]
    Tt, Tr, _ = C.theory(meta); Ttt, Trt, ode_wall = C.theory(tm)
    P, Pt = C.params(meta), C.params(tm); thr, thrt = C.theory_rich(Tt, Tr), C.theory_rich(Ttt, Trt)
    th2, th2t = C.theory_v2(Tt, Tr), C.theory_v2(Ttt, Trt)
    rows, preds = [], []
    t_start = time.time()

    def add(name, pf, py, cost, kind, N=None, t_obs=None):
        m = metrics(ft, pf, yt, py)
        sp = dict(speedup_med=float(np.median(full_wall / cost)), speedup_total=float(full_wall.sum() / cost.sum()),
                  cost_med_s=float(np.median(cost))) if cost is not None else dict(speedup_med=np.nan, speedup_total=np.nan, cost_med_s=np.nan)
        rows.append(dict(model=name, kind=kind, N=N, t_obs=t_obs, **m, **sp))
        preds.append(pd.DataFrame(dict(model=name, set_id=tm.set_id.values, seed_idx=tm.seed_idx.values, f_true=ft, f_pred=pf, y_true=yt, y_pred=py)))
        print(f'{name:28s} f {m["f_mae_pp"]:.3f} pp  T_r {m["Tr_mae_dex"]:.3f} dex  x2 {m["Tr_within2"]:.0%}  '
              f'speedup {sp["speedup_med"]:.1f}x', flush=True)

    # ---- inference time (measured) for boosting-type models
    INF = inference_time('gbr', np.column_stack([P, thr]), np.column_stack([Pt, thrt]), f, y, groups)
    print(f'boosting inference {INF*1e3:.3f} ms/run (2 models)', flush=True)

    # ---- no-DSMC models
    Xn, Xnt = np.column_stack([P, thr]), np.column_stack([Pt, thrt])
    jobs = {'gbr_params': ('gbr', P, Pt, None, None), 'gbr_params_thrich': ('gbr', Xn, Xnt, None, None),
            'delta_thrich': ('delta', Xn, Xnt, (th2[:, 2], th2[:, 1]), (th2t[:, 2], th2t[:, 1])),
            'ridge_params_thrich': ('ridge', Xn, Xnt, None, None),
            'gru_theory': ('gru', Xn, Xnt, gru3.theory_seq(Tt, Tr), gru3.theory_seq(Ttt, Trt))}
    # ---- fragment models
    frags = {20000: TR}
    for N in FRAG_N:
        if N != 20000:
            _, frags[N] = C.frag(tm, N, frag_dirs_test, frag_tag)
    trfr = {20000: R}
    for N in FRAG_N:
        if N != 20000:
            _, trfr[N] = C.frag(meta, N, C.FRAG_DIRS, 'frag_trainval')
    for N in FRAG_N:
        for to in FRAG_T:
            Xh, _ = data.features(meta, trfr[N], to, 'hist+params'); Xht, _ = data.features(tm, frags[N], to, 'hist+params')
            jobs[f'gbr|N{N}|t{to:g}'] = ('gbr', np.column_stack([Xh, thr, C.theory_frag(Tt, Tr, trfr[N], to)]),
                                          np.column_stack([Xht, thrt, C.theory_frag(Ttt, Trt, frags[N], to)]), None, None)
            jobs[f'gru|N{N}|t{to:g}'] = ('gru', Xn, Xnt, gru3.frag_seq(trfr[N], to), gru3.frag_seq(frags[N], to))
    keys = [(k, s) for k in jobs for s in (SEEDS if jobs[k][0] != 'ridge' else (0,))]
    keys.sort(key=lambda ks: jobs[ks[0]][0] != 'gru')
    t0 = time.time()
    res = Parallel(n_jobs=a.workers)(delayed(fit_predict)(jobs[k][0], jobs[k][1], jobs[k][2], f, y, groups, s, jobs[k][3], jobs[k][4]) for k, s in keys)
    print(f'{len(res)} final fits in {time.time()-t0:.0f}s', flush=True)
    G, GINF = {}, {}
    for (k, s), r in zip(keys, res):
        G.setdefault(k, []).append(r[:2])
        if len(r) == 3:
            GINF.setdefault(k, []).append(r[2])
    G = {k: (np.mean([v[0] for v in L], 0), np.mean([v[1] for v in L], 0)) for k, L in G.items()}
    ginf = {k: float(np.sum(v) / len(v) * len(SEEDS)) for k, v in GINF.items()}     # 3-seed GRU mean: 3 forward passes

    # ---- rows: baselines and no-DSMC
    add('theory_only', th2t[:, 2], th2t[:, 1], ode_wall, 'no DSMC (theory)')
    from sklearn.linear_model import LinearRegression            # same as CV (exp3 base 'theory_linear')
    pl_f = np.clip(LinearRegression().fit(th2[:, 2:3], f).predict(th2t[:, 2:3]), 0, 1)
    pl_y = LinearRegression().fit(th2[:, 1:2], y).predict(th2t[:, 1:2])
    add('theory_linear', pl_f, pl_y, ode_wall, 'no DSMC (theory + 2 numbers)')
    add('ridge_params_thrich', *G['ridge_params_thrich'], ode_wall + INF, 'no DSMC')
    add('gbr_params', *G['gbr_params'], None, 'no DSMC, no theory')
    add('gbr_params_thrich', *G['gbr_params_thrich'], ode_wall + 3 * INF, 'no DSMC')
    add('delta_thrich', *G['delta_thrich'], ode_wall + 3 * INF, 'no DSMC')
    add('gru_theory', *G['gru_theory'], ode_wall + ginf['gru_theory'], 'no DSMC')
    pe = [(G['gbr_params_thrich'][i] + G['gru_theory'][i]) / 2 for i in (0, 1)]
    add('ens_nodsmc', *pe, ode_wall + 3 * INF + ginf['gru_theory'], 'no DSMC')
    for N in FRAG_N:
        for to in FRAG_T:
            fw = frags[N][:, data.idx_at(data.tgrid(frags[N]), to), 6]
            kb, kg = f'gbr|N{N}|t{to:g}', f'gru|N{N}|t{to:g}'
            add(kb, *G[kb], fw + ode_wall + 3 * INF, 'fragment', N, to)
            add(kg, *G[kg], fw + ode_wall + ginf[kg], 'fragment', N, to)
            add(f'ens|N{N}|t{to:g}', *[(G[kb][i] + G[kg][i]) / 2 for i in (0, 1)], fw + ode_wall + 3 * INF + ginf[kg], 'fragment', N, to)
            add(f'ens3|N{N}|t{to:g}', *[(G['gru_theory'][i] + G[kb][i] + G[kg][i]) / 3 for i in (0, 1)],      # theory-GRU + both fragment models
                fw + ode_wall + 3 * INF + ginf[kg] + ginf['gru_theory'], 'fragment', N, to)

    # ---- v2 shipped models on the same test (cost with the original theory ODE, re-timed here)
    sys.path.insert(0, str(C.V2 / 'src')); import final_models as FM
    with Pool(a.workers) as pool:
        oo = sorted(pool.map(orig_ode, sorted(set(tm.set_id.tolist()))))
    row = {s: i for i, (s, *_) in enumerate(oo)}; ix = np.array([row[s] for s in tm.set_id.values])
    oTt, oTr, owall = np.stack([o[1] for o in oo])[ix], np.stack([o[2] for o in oo])[ix], np.array([o[3] for o in oo])[ix]
    fast_vs_orig = float(max(np.abs(oTt - Ttt).max(), np.abs(oTr - Trt).max()))
    print(f'fast vs original theory on the test sets: max |diff| {fast_vs_orig:.1e} dex; original ODE median {np.median(owall):.2f}s, '
          f'fast {np.median(ode_wall):.3f}s', flush=True)
    V = FM.V2.load()
    add('v2_no_dsmc', *V.no_dsmc(tm, oTt, oTr), owall + INF, 'v2 shipped')
    add('v2_gru_t1', *V.gru_t1(tm, TR), TR[:, data.idx_at(grid, 1.), 6] + INF, 'v2 shipped', 20000, 1.)
    add('v2_ens_t10', *V.ens_t10(tm, TR, oTt, oTr), TR[:, data.idx_at(grid, 10.), 6] + owall + 2 * INF, 'v2 shipped', 20000, 10.)

    df = pd.DataFrame(rows); Pp = pd.concat(preds, ignore_index=True)
    ci = boot_ci(Pp, 'v2_no_dsmc'); df = df.merge(ci, on='model')
    df.to_csv(OUTD / f'{tag}metrics.csv', index=False); Pp.to_csv(OUTD / f'{tag}predictions.csv', index=False)

    # ---- errors by true regime
    reg = []
    for name in df.model:
        q = Pp[Pp.model == name]
        for rn, lo, hi in REGIMES:
            m = (q.f_true >= lo) & (q.f_true <= hi)
            if m.sum():
                reg.append(dict(model=name, regime=rn, n=int(m.sum()), f_mae_pp=float(100 * np.abs(q.f_pred[m] - q.f_true[m]).mean()),
                                Tr_mae_dex=float(np.abs(q.y_pred[m] - q.y_true[m]).mean()),
                                Tr_within2=float((np.abs(q.y_pred[m] - q.y_true[m]) < np.log10(2)).mean())))
    pd.DataFrame(reg).to_csv(OUTD / f'{tag}regimes.csv', index=False)

    # ---- conformal intervals + "trust the model or run DSMC" policy (widths from CV out-of-fold residuals)
    conf = []
    oofs = {} if a.dry_run else {**{k: v for k, v in np.load(C.RES / 'oof_base.npz').items()}, **{k: v for k, v in np.load(C.RES / 'oof_frag.npz').items()}}
    fo, yo = (None, None) if a.dry_run else (np.load(C.RES / 'oof_base.npz')['f'], np.load(C.RES / 'oof_base.npz')['y'])
    for name in df.model:
        key = name.replace('|', '__r') + '__r0'      # exp3.collect stored 'a|b' names as 'a__rb'
        if key not in oofs or a.dry_run:          # dry run: OOF contains the stand-in test rows, skip
            continue
        W = conformal_widths(oofs[key][0], oofs[key][1], fo, yo)
        q = Pp[Pp.model == name]; b = np.digitize(q.f_pred.values, PRED_BINS) - 1
        wf = np.array([W[j][0] for j in b]); wy = np.array([W[j][1] for j in b])
        cov_f = float((np.abs(q.f_pred.values - q.f_true.values) <= wf).mean()); cov_y = float((np.abs(q.y_pred.values - q.y_true.values) <= wy).mean())
        trust = wy <= np.log10(2)                 # T_r interval within a factor 2 -> use the model, else run full DSMC
        fe = np.where(trust, np.abs(q.f_pred.values - q.f_true.values), 0.); ye = np.where(trust, np.abs(q.y_pred.values - q.y_true.values), 0.)
        conf.append(dict(model=name, coverage_f_90=cov_f, coverage_Tr_90=cov_y, median_halfwidth_Tr_dex=float(np.median(wy)),
                         median_halfwidth_f_pp=float(100 * np.median(wf)), share_trusted=float(trust.mean()),
                         policy_f_mae_pp=float(100 * fe.mean()), policy_Tr_mae_dex=float(ye.mean()),
                         **{f'bin{j}_halfwidth_Tr': W[j][1] for j in W}, **{f'bin{j}_halfwidth_f_pp': 100 * W[j][0] for j in W}))
    if conf:
        pd.DataFrame(conf).to_csv(OUTD / f'{tag}conformal.csv', index=False)

    # ---- screening classifiers with cuts fixed on CV (recall >= 0.99 on pooled OOF, repeat 0)
    if not a.dry_run:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        cs = pd.read_csv(C.RES / 'cv_screen.csv'); sc = []
        for model in ('logreg', 'gbc'):
            for feats, X, Xt in (('params', P, Pt), ('params_thrich', Xn, Xnt)):
                for thr_f in (1e-3, 1e-2, 1e-1):
                    cut = float(cs[(cs.model == model) & (cs.feats == feats) & (np.isclose(cs.threshold, thr_f)) & (cs.repeat == 0)].cut.iloc[0])
                    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) if model == 'logreg'
                         else HistGradientBoostingClassifier(random_state=0, **exp3.DEF))
                    p = m.fit(X, f > thr_f).predict_proba(Xt)[:, 1]; lab = ft > thr_f; fl = p >= cut
                    from sklearn.metrics import roc_auc_score, average_precision_score
                    sc.append(dict(model=model, feats=feats, threshold=thr_f, cut=cut, base_rate=lab.mean(), roc_auc=roc_auc_score(lab, p),
                                   pr_auc=average_precision_score(lab, p), recall=(fl & lab).sum() / max(lab.sum(), 1), runs_skipped=1 - fl.mean(),
                                   dsmc_time_skipped=full_wall[~fl].sum() / full_wall.sum(), ideal_time_skipped=full_wall[~lab].sum() / full_wall.sum(),
                                   missed_max_f_pp=100 * ft[lab & ~fl].max() if (lab & ~fl).any() else 0.))
        pd.DataFrame(sc).to_csv(OUTD / f'{tag}screen.csv', index=False)

    # ---- break-even of the dataset cost
    data_cost = float(R[:, -1, 6].sum() + C.theory(meta)[2].sum() / 5)
    be = []
    for _, r in df.iterrows():
        if np.isnan(r.speedup_med):
            continue
        save = full_wall.mean() - full_wall.sum() / r.speedup_total / len(full_wall)
        be.append(dict(model=r.model, dataset_cpu_h=data_cost / 3600, saving_per_prediction_s=save, break_even_predictions=data_cost / save))
    pd.DataFrame(be).to_csv(OUTD / f'{tag}breakeven.csv', index=False)
    json.dump(dict(fast_vs_orig_theory_max_dex=fast_vs_orig, orig_ode_median_s=float(np.median(owall)), fast_ode_median_s=float(np.median(ode_wall)),
                   boosting_inference_ms=INF * 1e3, gru_inference_ms={k: v * 1e3 for k, v in ginf.items()}, n_test_runs=len(tm),
                   wall_total_s=time.time() - t_start), open(OUTD / f'{tag}info.json', 'w'), indent=1)
    print(f'done in {time.time()-t_start:.0f}s -> {OUTD}', flush=True)


if __name__ == '__main__':
    main()
