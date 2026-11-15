"""v3 figures from saved results only (no DSMC, no refits). Same palette / rcParams as v1, v2.
  figs/tradeoff_v3.png    : test 3, error vs median speedup (95 % bootstrap CI), no-DSMC vs fragment models vs v2 shipped
  figs/versions_v3.png    : v1 -> v2 -> v3 on fresh tests: f, T_r error and speedup
  figs/ladder_v3.png      : CV, from theory alone to theory + ML (feedback item 5: simple alternatives)
  figs/pred_vs_dsmc_v3.png: test 4, final model (stacked) vs DSMC
  figs/regimes_v3.png     : test 4, T_r error by regime: theory, ML, stacked
  figs/analyses_v3.png    : screening (test 3), learning curve, extrapolation, feature families (CV)
Usage: python v3/src/plots_v3.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.ticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as Cm  # noqa: E402
sys.path.insert(0, str(Cm.ROOT / 'src'))
from plots import C  # noqa: E402  (palette + rcParams of v1/v2 figures)

RES, FIGS = Cm.RES, Cm.FIGS; FIGS.mkdir(exist_ok=True)
LOG2 = np.log10(2)


def tradeoff():
    m = pd.read_csv(RES / 'test3_metrics.csv')
    fam = [('ens3|N20000|t', C['hist'], 'D', 'fragment N=20000: theory-GRU + GRU + boosting'),
           ('ens3|N2000|t', C['last_T'], '^', 'fragment N=2000: same ensemble'),
           ('gru|N20000|t', C['extra'], 's', 'fragment N=20000: GRU only')]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for j, (col, lo, hi, lab) in enumerate((('f_mae_pp', 'f_ci_lo', 'f_ci_hi', 'f(3000) MAE [pp]'),
                                             ('Tr_mae_dex', 'Tr_ci_lo', 'Tr_ci_hi', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        a = ax[j]
        for pre, c, mk, name in fam:
            q = m[m.model.str.startswith(pre)].sort_values('speedup_med')
            a.errorbar(q.speedup_med, q[col], yerr=[q[col] - q[lo], q[hi] - q[col]], c=c, marker=mk, ms=6, lw=1.6, capsize=2, label=name)
            for _, r in q.iterrows():
                a.annotate(f'{r.t_obs:g}', (r.speedup_med, r[col]), textcoords='offset points', xytext=(4, 3), fontsize=7, color='0.35')
        for name, c, mk, lab2 in (('ens_nodsmc', C['theory'], '*', 'no DSMC: theory + ML (v3)'),
                                  ('v2_no_dsmc', '0.15', 'o', 'v2 no DSMC (original theory ODE)'),
                                  ('v2_ens_t10', '0.15', 'X', 'v2 ensemble, fragment t≤10')):
            r = m[m.model == name].iloc[0]
            a.errorbar([r.speedup_med], [r[col]], yerr=[[r[col] - r[lo]], [r[hi] - r[col]]], c=c, marker=mk, ms=11 if mk == '*' else 8,
                       capsize=2, ls='none', label=lab2, mfc=c if name != 'v2_no_dsmc' else 'white')
        a.set_xscale('log'); a.set_xlabel('median speedup vs full DSMC (all costs included)'); a.set_ylabel(lab)
        a.set_xticks([2, 5, 10, 20, 50, 100, 200]); a.set_xticklabels(['2×', '5×', '10×', '20×', '50×', '100×', '200×'])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.suptitle('test 3: 400 unseen parameter sets × 5 seeds; numbers at points = fragment length $t_{obs}$; bars = 95% CI', fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97)); fig.savefig(FIGS / 'tradeoff_v3.png'); plt.close(fig)


def versions():
    t2 = pd.read_csv(Cm.V2 / 'results' / 'test2_metrics.csv'); t3 = pd.read_csv(RES / 'test3_metrics.csv'); t4 = pd.read_csv(RES / 'test4_metrics.csv')
    v1 = t2[(t2.model == 'v1_saved_gbr') & (t2.t_obs == 10)].iloc[0]
    rows = [('v1\nfragment\nt≤10\n(test 2)', v1.f_mae_pp, v1.Tr_mae_dex, v1.speedup_med, '0.15'),
            ('v2 best\nfragment\nt≤10\n(test 3)', *t3.set_index('model').loc['v2_ens_t10', ['f_mae_pp', 'Tr_mae_dex', 'speedup_med']], C['hist']),
            ('v2\nno DSMC\n\n(test 3)', *t3.set_index('model').loc['v2_no_dsmc', ['f_mae_pp', 'Tr_mae_dex', 'speedup_med']], C['params']),
            ('v3\nno DSMC\n\n(test 3)', *t3.set_index('model').loc['ens_nodsmc', ['f_mae_pp', 'Tr_mae_dex', 'speedup_med']], C['theory']),
            ('v3 final\nno DSMC\n+ gate\n(test 4)', *t4.set_index('model').loc['stacked', ['f_mae_pp', 'Tr_mae_dex', 'speedup_med']], C['extra'])]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8)); x = np.arange(len(rows))
    for j, (lab, fmt, log) in enumerate((('f(3000) MAE [pp]', '{:.3f}', False), (r'$\log_{10}T_r(3000)$ MAE [dex]', '{:.3f}', False),
                                         ('median speedup vs full DSMC', '{:.0f}×', True))):
        v = [r[1 + j] for r in rows]
        ax[j].bar(x, v, color=[r[4] for r in rows], width=0.62, edgecolor='white')
        for xi, vi in zip(x, v):
            ax[j].text(xi, vi * (1.08 if log else 1) + (0 if log else max(v) * 0.02), fmt.format(vi), ha='center', fontsize=8)
        ax[j].set_xticks(x); ax[j].set_xticklabels([r[0] for r in rows], fontsize=7); ax[j].set_ylabel(lab)
        if log:
            ax[j].set_yscale('log'); ax[j].set_ylim(1, 600)
    fig.suptitle('best model of each version on a fresh test it never saw (different tests, same parameter distribution)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'versions_v3.png'); plt.close(fig)


def ladder():
    d = pd.read_csv(RES / 'cv_base.csv').groupby('model', sort=False)[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std'])
    order = [('theory_only', 'theory\nalone'), ('theory_scalar', 'theory\n+ 1 num.'), ('theory_linear', 'theory\n+ 2 num.'),
             ('ridge_params_thrich', 'linear\nparams\n+ theory'), ('gbr_params', 'boosting\nparams\nonly'),
             ('gbr_params_thrich', 'boosting\nparams\n+ theory'), ('gru_theory', 'GRU over\ntheory\ncurve'), ('ens_nodsmc', 'ensemble\n(v3)')]
    cols = [C['theory']] * 3 + [C['last']] + [C['params']] + [C['hist']] * 2 + [C['extra']]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); x = np.arange(len(order))
    for j, (col, lab) in enumerate((('f_mae_pp', 'f(3000) MAE [pp]'), ('Tr_mae_dex', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        v = [d.loc[k, (col, 'mean')] for k, _ in order]; s = [d.loc[k, (col, 'std')] for k, _ in order]
        ax[j].bar(x, v, yerr=s, color=cols, width=0.62, capsize=2, edgecolor='white'); ax[j].set_yscale('log')
        ax[j].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')); ax[j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for xi, vi in zip(x, v):
            ax[j].text(xi, vi * 1.15, f'{vi:.2f}' if vi >= 1 else f'{vi:.3f}', ha='center', fontsize=7)
        ax[j].set_xticks(x); ax[j].set_xticklabels([o[1] for o in order], fontsize=7); ax[j].set_ylabel(lab + ' (log scale)')
    fig.suptitle('grouped CV (2407 sets, 5 folds × 3 repeats), no DSMC in any model: simple corrections of the theory fail, ML on top of it works', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'ladder_v3.png'); plt.close(fig)


def pred_vs_dsmc():
    P = pd.read_csv(RES / 'test4_predictions.csv'); q = P[P.model == 'stacked']
    m = pd.read_csv(RES / 'test4_metrics.csv').set_index('model').loc['stacked']
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    ft, fp = 100 * np.maximum(q.f_true, 1e-5), 100 * np.maximum(q.f_pred, 1e-5)
    ax[0].loglog(ft, fp, '.', c=C['extra'], ms=3, alpha=0.5); ax[0].plot([1e-3, 100], [1e-3, 100], c='0.3', lw=0.8)
    ax[0].set_xlabel('DSMC f(3000) [%]'); ax[0].set_ylabel('forecast f(3000) [%]'); ax[0].set_title(f'f: MAE {m.f_mae_pp:.2f} pp (f = 0 drawn at 0.001 %)', fontsize=9)
    yt, yp = 10 ** q.y_true, 10 ** q.y_pred; lim = [1e-7, 1e4]
    ax[1].fill_between(lim, [lim[0] / 2, lim[1] / 2], [lim[0] * 2, lim[1] * 2], color='0.9', label='within ×2')
    ax[1].loglog(yt, yp, '.', c=C['extra'], ms=3, alpha=0.5); ax[1].plot(lim, lim, c='0.3', lw=0.8)
    ax[1].set_xlabel('DSMC $T_r(3000)$'); ax[1].set_ylabel('forecast $T_r(3000)$'); ax[1].legend(fontsize=8, loc='upper left')
    ax[1].set_title(f'$T_r$: MAE {m.Tr_mae_dex:.3f} dex, {m.Tr_within2:.0%} within ×2', fontsize=9)
    fig.suptitle('test 4 (2000 runs, 400 unseen sets): final v3 model, parameters + theory only, no DSMC', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'pred_vs_dsmc_v3.png'); plt.close(fig)


def seed_floor_by_regime():
    """params-only floor per true-f regime: |y - mean of the other seeds| * sqrt((n-1)/n), train/val sets."""
    meta, _, f, y, g = Cm.trainval()
    s = pd.Series(y).groupby(g); n = s.transform('size')
    e = np.abs(y - (s.transform('sum') - y) / (n - 1)) * np.sqrt((n - 1) / n)
    return {rn: float(e[(f >= lo) & (f <= hi)].mean()) for rn, lo, hi in REG}


REG = [('f = 0', 0, 0), ('0 < f <= 1%', 1e-12, 0.01), ('1% < f <= 10%', 0.01 + 1e-12, 0.1), ('f > 10%', 0.1 + 1e-12, 1.)]


def regimes():
    m = pd.read_csv(RES / 'test4_metrics.csv').set_index('model')   # (no per-regime floor: conditioning on the run's own regime biases it)
    fig, ax = plt.subplots(figsize=(7.5, 4.0)); x = np.arange(len(REG)); w = 0.25
    for j, (name, lab, c) in enumerate((('theory', 'theory alone', C['theory']), ('ml (ens_nodsmc)', 'ML (ens_nodsmc)', C['hist']),
                                        ('stacked', 'final: ML + theory gate', C['extra']))):
        v = [m.loc[name, f'Tr_{rn}'] for rn, *_ in REG]
        ax.bar(x + (j - 1) * w, v, w, color=c, label=lab, edgecolor='white')
    ax.set_yscale('log'); ax.set_xticks(x)
    ax.set_xticklabels([f'{rn}\n(n={int(m.loc["stacked", f"n_{rn}"])})' for rn, *_ in REG])
    ax.set_ylabel(r'$\log_{10}T_r(3000)$ MAE [dex], log scale'); ax.legend(fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.set_title('test 4: theory is exact without freezing, ML where it freezes; gate combines them', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'regimes_v3.png'); plt.close(fig)


def analyses():
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4))
    # (a) screening, test 3, logistic + theory
    s = pd.read_csv(RES / 'test3_screen.csv'); s = s[(s.model == 'logreg') & (s.feats == 'params_thrich')]
    x = np.arange(len(s)); a = ax[0, 0]
    a.bar(x - 0.18, 100 * s.dsmc_time_skipped, 0.36, color=C['extra'], label='model (recall ≥ 0.98)')
    a.bar(x + 0.18, 100 * s.ideal_time_skipped, 0.36, color='0.75', label='ideal classifier')
    for xi, r in zip(x, s.itertuples()):
        a.text(xi - 0.18, 100 * r.dsmc_time_skipped + 1, f'{1/(1-r.dsmc_time_skipped):.1f}×', ha='center', fontsize=7)
    a.set_xticks(x); a.set_xticklabels([f'f > {100*t:g} %\nAUC {auc:.3f}' for t, auc in zip(s.threshold, s.roc_auc)], fontsize=8)
    a.set_ylabel('DSMC time skipped in a scan [%]'); a.legend(fontsize=7.5); a.set_title('(a) screening "will it freeze?" (test 3)', fontsize=9)
    # (b) learning curve
    lc = pd.read_csv(RES / 'cv_lcurve.csv').groupby(['model', 'n_sets']).f_mae_pp.agg(['mean', 'std']).reset_index(); a = ax[0, 1]
    for mname, c, lab in (('params_only', C['params'], 'params only'), ('nodsmc', C['theory'], 'params + theory'),
                          ('frag_t1', C['hist'], 'params + theory + fragment t≤1')):
        q = lc[lc.model == mname]; a.errorbar(q.n_sets, q['mean'], q['std'], c=c, marker='o', ms=4, capsize=2, label=lab)
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('number of training parameter sets'); a.set_ylabel('f(3000) MAE [pp]')
    a.legend(fontsize=7.5); a.set_title('(b) learning curve (CV, boosting)', fontsize=9)
    # (c) extrapolation
    e = pd.read_csv(RES / 'cv_extrap.csv'); e = e[e.model == 'nodsmc']; a = ax[1, 0]
    keys = [('Tt0', 'above', '$T_t(0)$ above\n80 % quantile'), ('Tt0', 'below', '$T_t(0)$ below\n20 % quantile'),
            ('mu_k', 'above', r'$\mu_k$ above'), ('mu_k', 'below', r'$\mu_k$ below')]; x = np.arange(len(keys))
    for j, (setting, c, lab) in enumerate((('interpolation (same runs, 5-fold CV)', '0.7', 'inside training range'),
                                           ('extrapolation', C['last_T'], 'outside training range'))):
        v = [e[(e.param == p) & (e.side == sd) & (e.setting == setting)].Tr_mae_dex.iloc[0] for p, sd, _ in keys]
        a.bar(x + (j - 0.5) * 0.36, v, 0.36, color=c, label=lab)
    a.set_xticks(x); a.set_xticklabels([k[2] for k in keys], fontsize=8); a.set_ylabel(r'$\log_{10}T_r(3000)$ MAE [dex]')
    a.legend(fontsize=7.5); a.set_title('(c) extrapolation, no-DSMC model (CV)', fontsize=9)
    # (d) feature families
    im = pd.read_csv(RES / 'cv_importance.csv'); im = im[(im.t_obs == 10) & im.with_theory].groupby('family')[['d_f_mae_pp', 'd_Tr_mae_dex']].mean()
    im = im.sort_values('d_Tr_mae_dex'); a = ax[1, 1]; y = np.arange(len(im))
    a.barh(y, im.d_Tr_mae_dex, color=[C['extra'] if 'K(t)' in i else C['params'] for i in im.index]); a.set_xscale('log')
    a.set_yticks(y); a.set_yticklabels(im.index, fontsize=8); a.set_xlabel(r'$T_r$ error increase when the family is permuted [dex]')
    a.set_title('(d) feature families, fragment t≤10 + theory (CV)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'analyses_v3.png'); plt.close(fig)


if __name__ == '__main__':
    for fn in (tradeoff, versions, ladder, pred_vs_dsmc, regimes, analyses):
        fn(); print('ok', fn.__name__, flush=True)
