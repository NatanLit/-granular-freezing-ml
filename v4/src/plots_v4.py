"""v4 figures for the team (from saved results only; no DSMC, no refits).
  figs/v2_vs_v4.png   : v2 (what the team saw) vs v4 final, each on a fresh test it never saw: f, T_r error, speedup
  figs/regimes_v4.png : test 5, T_r and f error by freezing regime: theory alone, v4, + DSMC seed-noise level
  figs/curves_v4.png  : T_t(t), T_r(t) curves on test 5: error vs t and three example runs
  figs/nscan_v4.png   : weak freezing, N = 20 000 vs 40 000: seed noise and v4 error fall together (feedback f < 1 %)
  figs/ladder_v4.png  : CV on the v4 data, from theory alone to theory + ML (feedback: simple alternatives)
  figs/analyses_v4.png: CV on the v4 data: screening, learning curve, extrapolation, feature families
  figs/history_v4.png : TASK hypothesis (history vs last state of the DSMC start) on the v4 data, with and without theory
Usage: python v4/src/plots_v4.py [function names, e.g. ladder analyses]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.ticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as Cm  # noqa: E402
sys.path.insert(0, str(Cm.ROOT / 'src'))
from plots import C  # noqa: E402

RES, FIGS = Cm.RES, Cm.FIGS; FIGS.mkdir(exist_ok=True)
T5 = pd.read_csv(RES / 'test5_metrics.csv').set_index('model')


def v2_vs_v4():
    t3 = pd.read_csv(Cm.V3 / 'results' / 'test3_metrics.csv').set_index('model')
    md = Cm.RES / 'test5_metrics.md'
    sp4 = float([l for l in md.read_text(encoding='utf-8').splitlines() if l.startswith('| v4 final')][0].split('|')[-2].split('×')[0])
    rows = [('v2 best\n(DSMC fragment t ≤ 10)', *t3.loc['v2_ens_t10', ['f_mae_pp', 'Tr_mae_dex', 'speedup_med']], C['last_T']),
            ('v2 without DSMC', *t3.loc['v2_no_dsmc', ['f_mae_pp', 'Tr_mae_dex', 'speedup_med']], C['params']),
            ('v4 final\n(no DSMC)', T5.loc['v4 final (stacked)', 'f_mae_pp'], T5.loc['v4 final (stacked)', 'Tr_mae_dex'], sp4, C['hist'])]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4)); x = np.arange(len(rows))
    for j, (lab, fmt, log) in enumerate((('f(3000) MAE [pp]  (lower is better)', '{:.3f}', False),
                                         (r'$\log_{10}T_r(3000)$ MAE [dex]  (lower is better)', '{:.3f}', False),
                                         ('median speedup vs full DSMC  (higher is better)', '{:.0f}×', True))):
        v = [r[1 + j] for r in rows]
        ax[j].bar(x, v, color=[r[4] for r in rows], width=0.6, edgecolor='white')
        for xi, vi in zip(x, v):
            ax[j].text(xi, vi * 1.1 if log else vi + max(v) * 0.02, fmt.format(vi), ha='center', fontsize=9)
        ax[j].set_xticks(x); ax[j].set_xticklabels([r[0] for r in rows], fontsize=8); ax[j].set_ylabel(lab, fontsize=8)
        if log:
            ax[j].set_yscale('log'); ax[j].set_ylim(1, 800)
        else:
            ax[j].set_ylim(0, max(v) * 1.15)
    fig.suptitle('v2 vs v4: each model on a fresh test it never saw (v2: test 3, v4: test 5; 400 new parameter sets × 5 seeds each)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'v2_vs_v4.png'); plt.close(fig)


def regimes():
    reg = ['f = 0', '0 < f <= 1%', '1% < f <= 10%', 'f > 10%']; lab = ['f = 0', '0 < f ≤ 1 %', '1–10 %', '> 10 %']
    meta, R, f, y, g = Cm.trainval(); d = pd.DataFrame(dict(g=g, f=f, y=y))
    d['loo'] = (d.groupby('g').y.transform('sum') - d.y) / 4
    bounds = [(0, 0), (1e-12, .01), (.01 + 1e-12, .1), (.1 + 1e-12, 1)]
    noise = [np.abs(d.y - d.loo)[(d.f >= lo) & (d.f <= hi)].mean() / np.sqrt(1.25) for lo, hi in bounds]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); x = np.arange(4); w = 0.38
    th = [T5.loc['theory', f'Tr_{r}'] for r in reg]; v4 = [T5.loc['v4 final (stacked)', f'Tr_{r}'] for r in reg]
    ax[0].bar(x - w / 2, th, w, color=C['theory'], label='theory alone', edgecolor='white')
    ax[0].bar(x + w / 2, v4, w, color=C['hist'], label='v4 final', edgecolor='white')
    ax[0].scatter(x + w / 2, noise, marker='_', s=400, color='black', zorder=3, linewidths=2, label='DSMC seed-noise level')
    for xi, vi in zip(x, v4):
        ax[0].text(xi + w / 2, vi * 1.15, f'{vi:.3f}', ha='center', fontsize=8)
    ax[0].set_yscale('log'); ax[0].set_xticks(x); ax[0].set_xticklabels(lab); ax[0].set_xlabel('true f(3000)')
    ax[0].set_ylabel(r'$\log_{10}T_r(3000)$ MAE [dex]'); ax[0].legend(fontsize=8, loc='upper right'); ax[0].set_ylim(0.005, 30)
    n = [int(T5.loc['v4 final (stacked)', f'n_{r}']) for r in reg]
    fv = [T5.loc['v4 final (stacked)', f'f_{r}'] for r in reg]; ft = [T5.loc['theory', f'f_{r}'] for r in reg]
    ax[1].bar(x - w / 2, ft, w, color=C['theory'], label='theory alone', edgecolor='white')
    ax[1].bar(x + w / 2, fv, w, color=C['hist'], label='v4 final', edgecolor='white')
    for xi, vi in zip(x, fv):
        ax[1].text(xi + w / 2, max(vi, 1e-3) * 1.15, f'{vi:.3f}', ha='center', fontsize=8)
    ax[1].set_yscale('log'); ax[1].set_xticks(x); ax[1].set_xticklabels([f'{l}\n(n = {k})' for l, k in zip(lab, n)])
    ax[1].set_xlabel('true f(3000)'); ax[1].set_ylabel('f(3000) MAE [pp]'); ax[1].legend(fontsize=8, loc='upper left'); ax[1].set_ylim(1e-4, 50)
    fig.suptitle('test 5 by freezing regime: the theory fails where particles freeze, v4 fixes it (noise level: spread between DSMC seeds)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'regimes_v4.png'); plt.close(fig)


def nscan():
    d = pd.read_csv(RES / 'nscan.csv').set_index('regime').iloc[:2]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for j, (reg, r) in enumerate(d.iterrows()):
        x = np.arange(2); w = 0.38
        nz = [r.noise_N20000, r.noise_N40000]; md = [r.model_N20000, r.model_N40000]
        ax[j].bar(x - w / 2, nz, w, color='0.6', label='DSMC seed noise', edgecolor='white')
        ax[j].bar(x + w / 2, md, w, color=C['hist'], label='v4 error', edgecolor='white')
        for xi, a, b in zip(x, nz, md):
            ax[j].text(xi - w / 2, a * 1.02, f'{a:.3f}', ha='center', fontsize=8); ax[j].text(xi + w / 2, b * 1.02, f'{b:.3f}', ha='center', fontsize=8)
        ax[j].set_xticks(x); ax[j].set_xticklabels(['N = 20 000', 'N = 40 000']); ax[j].set_ylim(0, max(md) * 1.2)
        ax[j].set_title(f'{reg.replace("<=", "≤")}  ({int(r.n_sets)} sets × 5 seeds)', fontsize=9)
        ax[j].set_ylabel(r'$\log_{10}T_r(3000)$ MAE [dex]'); ax[j].legend(fontsize=8)
    fig.suptitle('weak freezing: doubling N cuts the DSMC noise by √2, and the v4 error falls with it (model not retrained)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'nscan_v4.png'); plt.close(fig)


def curves():
    z = np.load(RES / 'curves_test5_pred.npz'); d = pd.read_csv(RES / 'curves_test5.csv'); t = z['t']
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
    for q, ls in (('Tr', '-'), ('Tt', '--')):
        e = d[d.quantity == q]
        ax[0].loglog(e.t, e.theory_mae_dex, ls, c=C['theory'], label=f'theory alone, $T_{{{q[1]}}}$')
        ax[0].loglog(e.t, e.ml_mae_dex, ls, c=C['hist'], label=f'v4 curves, $T_{{{q[1]}}}$')
    ax[0].set(xlabel='t', ylabel='MAE [dex] (test 5, 2000 runs)', title='error along the curve'); ax[0].legend(fontsize=7)
    f = z['f_true']; picks = [('no freezing', np.where(f == 0)[0]), ('weak freezing', np.where((f > .001) & (f < .01))[0]),
                              ('strong freezing', np.where(f > .1)[0])]
    for j, (name, cand) in enumerate(picks):
        i = cand[len(cand) // 2]; a = ax[j + 1]
        for q, c in (('Tt', '0.6'), ('Tr', '0.1')):
            a.loglog(t, 10 ** z[f'true_{q}'][i], 'o', ms=3.5, c=c, label=f'DSMC $T_{{{q[1]}}}$')
            a.loglog(t, 10 ** z[f'theory_{q}'][i], ':', c=C['theory'], lw=1.3, label='theory' if q == 'Tr' else None)
            a.loglog(t, 10 ** z[f'pred_{q}'][i], '-', c=C['hist'], lw=1.4, label='v4 curve forecast' if q == 'Tr' else None)
        a.set(xlabel='t', title=f'{name}\nset {z["set_id"][i]}, DSMC f(3000) = {100*f[i]:.2f} %'); a.legend(fontsize=7, loc='lower left')
    ax[1].set_ylabel('temperature')
    fig.suptitle('curves $T_t(t)$, $T_r(t)$ on test 5 without DSMC: theory + ML correction at each time (examples: one test run per regime, f = 0 / 0.1–1 % / > 10 %)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'curves_v4.png'); plt.close(fig)


def ladder():
    """CV on the 5207 v4 train/val sets (exp4.py base / core, same grouped folds 5 x 3): from theory alone to theory + ML."""
    d = pd.read_csv(RES / 'cv_base.csv').groupby('model', sort=False)[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std'])
    core = pd.read_csv(RES / 'cv_core.csv').groupby('model', sort=False)[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std'])
    d.loc['v4_final'] = core.loc['stacked']
    order = [('theory_only', 'theory\nalone'), ('theory_scalar', 'theory\n+ 1 num.'), ('theory_linear', 'theory\n+ 2 num.'),
             ('ridge_params_thrich', 'linear\nparams\n+ theory'), ('gbr_params', 'boosting\nparams\nonly'),
             ('gbr_params_thrich', 'boosting\nparams\n+ theory'), ('gru_theory', 'GRU over\ntheory\ncurve'), ('v4_final', 'v4 final\n(tuned\nensemble\n+ gate)')]
    cols = [C['theory']] * 3 + [C['last']] + [C['params']] + [C['hist']] * 2 + [C['extra']]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); x = np.arange(len(order))
    for j, (col, lab) in enumerate((('f_mae_pp', 'f(3000) MAE [pp]'), ('Tr_mae_dex', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        v = [d.loc[k, (col, 'mean')] for k, _ in order]; s = [d.loc[k, (col, 'std')] for k, _ in order]
        ax[j].bar(x, v, yerr=s, color=cols, width=0.62, capsize=2, edgecolor='white'); ax[j].set_yscale('log')
        ax[j].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax[j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for xi, vi in zip(x, v):
            ax[j].text(xi, vi * 1.15, f'{vi:.2f}' if vi >= 1 else f'{vi:.3f}', ha='center', fontsize=7)
        ax[j].set_xticks(x); ax[j].set_xticklabels([o[1] for o in order], fontsize=7); ax[j].set_ylabel(lab + ' (log scale)')
    fig.suptitle('grouped CV on the v4 data (5207 sets, 5 folds × 3 repeats), no DSMC in any model: '
                 'simple corrections of the theory fail, ML on top of it works', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'ladder_v4.png'); plt.close(fig)


def analyses():
    """CV on the v4 data: (a) screening, (b) learning curve, (c) extrapolation, (d) feature families."""
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.6))
    s = pd.read_csv(RES / 'cv_screen.csv'); s = s[(s.model == 'logreg') & (s.feats == 'params_thrich')]
    s = s.groupby('threshold')[['dsmc_time_skipped', 'ideal_time_skipped', 'roc_auc', 'recall']].mean().reset_index()
    x = np.arange(len(s)); a = ax[0, 0]
    a.bar(x - 0.18, 100 * s.dsmc_time_skipped, 0.36, color=C['extra'], label=f'model (recall ≥ {s.recall.min():.2f})')
    a.bar(x + 0.18, 100 * s.ideal_time_skipped, 0.36, color='0.75', label='ideal classifier')
    for xi, r in zip(x, s.itertuples()):
        a.text(xi - 0.18, 100 * r.dsmc_time_skipped + 1, f'{1/(1-r.dsmc_time_skipped):.1f}×', ha='center', fontsize=7)
    a.set_xticks(x); a.set_xticklabels([f'f > {100*t:g} %\nAUC {auc:.3f}' for t, auc in zip(s.threshold, s.roc_auc)], fontsize=8)
    a.set_ylabel('DSMC time skipped in a scan [%]'); a.legend(fontsize=7.5, loc='upper left')
    a.set_ylim(0, 100 * max(s.dsmc_time_skipped.max(), s.ideal_time_skipped.max()) * 1.25)
    a.set_title('(a) screening "will it freeze?" (CV, logistic on params + theory)', fontsize=9)
    lc = pd.read_csv(RES / 'cv_lcurve.csv').groupby(['model', 'n_sets']).f_mae_pp.agg(['mean', 'std']).reset_index(); a = ax[0, 1]
    for mname, c, lab in (('params_only', C['params'], 'params only'), ('nodsmc', C['theory'], 'params + theory (no DSMC)'),
                          ('frag_t1', C['hist'], 'params + theory + DSMC start t≤1')):
        q = lc[lc.model == mname]; a.errorbar(q.n_sets, q['mean'], q['std'], c=c, marker='o', ms=4, capsize=2, label=lab)
    a.axvline(1925, c='0.6', lw=0.8, ls=':'); a.text(1925, a.get_ylim()[1] * 0.8, ' v3 data', fontsize=7, color='0.4')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('number of training parameter sets'); a.set_ylabel('f(3000) MAE [pp]')
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xticks([100, 250, 500, 1000, 2000, 4165]); a.set_xticklabels(['100', '250', '500', '1000', '2000', '4165'])
    a.set_yticks([0.2, 0.3, 0.5, 1, 2, 5]); a.set_yticklabels(['0.2', '0.3', '0.5', '1', '2', '5'])
    a.legend(fontsize=7.5); a.set_title('(b) learning curve (CV, boosting)', fontsize=9)
    e = pd.read_csv(RES / 'cv_extrap.csv'); e = e[e.model == 'nodsmc']; a = ax[1, 0]
    keys = [('Tt0', 'above', '$T_t(0)$ above\n80 % quantile'), ('Tt0', 'below', '$T_t(0)$ below\n20 % quantile'),
            ('mu_k', 'above', r'$\mu_k$ above' + '\n80 % quantile'), ('mu_k', 'below', r'$\mu_k$ below' + '\n20 % quantile')]
    x = np.arange(len(keys))
    for j, (setting, c, lab) in enumerate((('interpolation (same runs, 5-fold CV)', '0.7', 'inside training range'),
                                           ('extrapolation', C['last_T'], 'outside training range'))):
        v = [e[(e.param == p) & (e.side == sd) & (e.setting == setting)].Tr_mae_dex.iloc[0] for p, sd, _ in keys]
        a.bar(x + (j - 0.5) * 0.36, v, 0.36, color=c, label=lab)
    a.set_xticks(x); a.set_xticklabels([k[2] for k in keys], fontsize=8); a.set_ylabel(r'$\log_{10}T_r(3000)$ MAE [dex]')
    a.legend(fontsize=7.5); a.set_title('(c) extrapolation, no-DSMC model (CV)', fontsize=9)
    im = pd.read_csv(RES / 'cv_importance.csv')
    im = im[(im.t_obs == 10) & im.with_theory].groupby('family')[['d_f_mae_pp', 'd_Tr_mae_dex']].mean().sort_values('d_Tr_mae_dex')
    a = ax[1, 1]; y = np.arange(len(im))
    a.barh(y, im.d_Tr_mae_dex.clip(lower=1e-3), color=[C['extra'] if 'K(t)' in i else C['params'] for i in im.index]); a.set_xscale('log')
    a.set_yticks(y); a.set_yticklabels(im.index, fontsize=8); a.set_xlabel(r'$T_r$ error increase when the family is permuted [dex]')
    a.set_title('(d) feature families, model with DSMC start t≤10 + theory (CV)', fontsize=9)
    fig.suptitle('additional checks requested in the feedback, on the v4 data (5207 parameter sets, grouped CV)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIGS / 'analyses_v4.png'); plt.close(fig)


def history():
    """TASK hypothesis on the v4 data (history_v4.py, CV 5 x 3): top = v1 protocol at t_obs = 10; bottom = with theory."""
    d = pd.read_csv(RES / 'cv_history.csv').groupby(['t_obs', 'kind'])[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std'])
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
    groups = [('params', None, 'M0\nparams', C['params']), ('last_T', 'last_T+params', 'M1-T\nlast T', C['last_T']),
              ('last', 'last+params', 'M1\nlast 4 obs', C['last']), ('hist', 'hist+params', 'M2\nhistory', C['hist'])]
    for j, (col, lab) in enumerate((('f_mae_pp', 'f(3000) MAE [pp]'), ('Tr_mae_dex', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        a = ax[0, j]; w = 0.38
        for i, (k1, k2, name, c) in enumerate(groups):
            for o, k, hatch in ((-w / 2 if k2 else 0, k1, None), (w / 2, k2, '//')):
                if k is None:
                    continue
                m, s = d.loc[(10., k), (col, 'mean')], d.loc[(10., k), (col, 'std')]
                a.bar(i + o, m, w, yerr=s, color=c, hatch=hatch, edgecolor='white', capsize=2)
                a.text(i + o, m + s + (0.03 if j == 0 else 0.004), f'{m:.2f}' if j == 0 else f'{m:.3f}', ha='center', fontsize=7)
        a.set_xticks(range(len(groups))); a.set_xticklabels([g[2] for g in groups], fontsize=8); a.set_ylabel(lab)
        a.bar(0, 0, color='0.6', label='observables only'); a.bar(0, 0, color='0.6', hatch='//', edgecolor='white', label='+ parameters')
        a.legend(fontsize=7.5); a.set_title(f'(a) TASK protocol (as in v1), DSMC start t ≤ 10' if j == 0 else '(b) same, T_r(3000)', fontsize=9)
        a = ax[1, j]; kinds = [('params+theory', 'params + theory\n(= v4 inputs)', C['theory']), ('last+params+theory', '+ last state\nof DSMC start', C['last']),
                              ('hist+params+theory', '+ history\nof DSMC start', C['hist'])]
        for i, t in enumerate((1., 10.)):
            for q, (k, name, c) in enumerate(kinds):
                m, s = d.loc[(t, k), (col, 'mean')], d.loc[(t, k), (col, 'std')]
                a.bar(i + (q - 1) * 0.27, m, 0.27, yerr=s, color=c, edgecolor='white', capsize=2, label=name if i == 0 else None)
                a.text(i + (q - 1) * 0.27, m + s + (0.004 if j == 0 else 0.002), f'{m:.3f}', ha='center', fontsize=7)
        a.set_xticks([0, 1]); a.set_xticklabels(['DSMC start t ≤ 1', 'DSMC start t ≤ 10']); a.set_ylabel(lab)
        a.legend(fontsize=7, loc='lower left'); a.set_title('(c) with the theory: does the DSMC start still help?' if j == 0 else '(d) same, T_r(3000)', fontsize=9)
    fig.suptitle('TASK hypothesis on the v4 data (5207 sets, grouped CV 5 folds × 3 repeats, the same boosting for all inputs)', fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIGS / 'history_v4.png'); plt.close(fig)


if __name__ == '__main__':
    only = sys.argv[1:]
    for fn in (v2_vs_v4, regimes, nscan, curves, ladder, analyses, history):
        if not only or fn.__name__ in only:
            fn(); print('ok', fn.__name__, flush=True)
