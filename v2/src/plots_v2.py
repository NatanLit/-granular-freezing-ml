"""v2 figures from saved results only (no DSMC, no refits):
  v2/figs/tradeoff.png : fresh-test error vs median speedup, f and log10 T_r(3000), 95% bootstrap CI; v1 saved model marked
  v2/figs/v1_vs_v2.png : fresh-test error, v1 saved model vs best v2 models at the same cost class"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
sys.path.insert(0, str(data.ROOT / 'src'))
from plots import C  # noqa: E402  (same palette and rcParams as v1 figures)

RES, FIGS = data.OUT / 'results', data.OUT / 'figs'
FAM = {  # family -> (color, marker, label); fixed order
    'v1cfg_hist': (C['params'], 'o', 'boosting, history (v1 method)'),
    'gru': (C['extra'], 's', 'GRU, history'),
    'ens': (C['hist'], 'D', 'GRU + boosting + theory features'),
    'smallN2000_th': (C['last_T'], '^', 'N=2000 fragment + theory features'),
    'params_th': (C['theory'], '*', 'no DSMC: parameters + theory'),
}
def seed_floor():
    """Best possible params-only error (true set mean), estimated on the train sets from the 5 seeds:
    |value - mean of the other seeds| * sqrt((n-1)/n). Fragment models can go below it (they see their own run)."""
    meta, _ = data.load(); out = {}
    for col, v in (('f_mae_pp', 100 * meta.f3000.values), ('Tr_mae_dex', np.log10(meta.Tr3000.values))):
        s = pd.Series(v).groupby(meta.set_id.values); n = s.transform('size')
        out[col] = float((np.abs(v - (s.transform('sum') - v) / (n - 1)) * np.sqrt((n - 1) / n)).mean())
    return out


FLOOR = None


def tradeoff():
    m = pd.read_csv(RES / 'test2_metrics.csv')
    ref = m[m.model == 'v1_saved_gbr'].iloc[0]
    global FLOOR
    FLOOR = seed_floor(); print('seed-noise floor (train):', {k: round(v, 3) for k, v in FLOOR.items()})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for j, (col, lo, hi, lab) in enumerate((('f_mae_pp', 'f_ci_lo', 'f_ci_hi', 'f(3000) MAE [pp]'),
                                            ('Tr_mae_dex', 'Tr_ci_lo', 'Tr_ci_hi', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        a = ax[j]
        for fam, (c, mk, name) in FAM.items():
            d = m[m.model == fam].sort_values('speedup_med')
            a.errorbar(d.speedup_med, d[col], [d[col] - d[lo], d[hi] - d[col]], c=c, marker=mk, ms=7 if mk != '*' else 12,
                       capsize=3, lw=1.5, label=name, mec='white', mew=1)
            if fam in ('gru', 'ens'):
                for _, r in d.iterrows():
                    a.annotate(f'{r.t_obs:g}', (r.speedup_med, r[col]), textcoords='offset points', xytext=(5, 4), fontsize=7, color='0.35')
        a.errorbar([ref.speedup_med], [ref[col]], [[ref[col] - ref[lo]], [ref[hi] - ref[col]]], c='0.15', marker='X', ms=9, capsize=3,
                   ls='none', label='v1 saved model (t_obs=10)', mec='white', mew=1)
        a.axhline(FLOOR[col], c='0.5', ls=':', lw=1); a.text(80, FLOOR[col], 'params-only seed-noise floor ', fontsize=7, color='0.4', va='top', ha='right')
        a.set(xscale='log', yscale='log', xlabel='median speedup vs full DSMC (all costs included)', ylabel=lab, xlim=(1.2, 90))
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, FormatStrFormatter
        a.xaxis.set_major_locator(FixedLocator([1.5, 2, 3, 5, 10, 20, 50])); a.xaxis.set_major_formatter(FormatStrFormatter('%g×'))
        a.xaxis.set_minor_locator(NullLocator()); a.xaxis.set_minor_formatter(NullFormatter())
        a.yaxis.set_minor_formatter(FormatStrFormatter('%g')); a.yaxis.set_major_formatter(FormatStrFormatter('%g'))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle('fresh test: 400 unseen parameter sets × 5 seeds; numbers at points = $t_{obs}$; bars = 95% bootstrap CI over sets', fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(FIGS / 'tradeoff.png'); plt.close(fig)


def v1_vs_v2():
    m = pd.read_csv(RES / 'test2_metrics.csv').set_index(['model', 't_obs'])
    rows = [('v1 saved\n(t_obs=10)', ('v1_saved_gbr', 10.), '0.15'), ('v2 ensemble\n(t_obs=10)', ('ens', 10.), C['hist']),
            ('v2 no DSMC\n(params+theory)', ('params_th', 0.), C['theory']), ('v2 GRU\n(t_obs=1)', ('gru', 1.), C['extra'])]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2)); x = np.arange(len(rows))
    for j, (col, lo, hi, lab) in enumerate((('f_mae_pp', 'f_ci_lo', 'f_ci_hi', 'f(3000) MAE [pp]'),
                                            ('Tr_mae_dex', 'Tr_ci_lo', 'Tr_ci_hi', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        v = np.array([m.loc[k, col] for _, k, _ in rows]); e = np.array([[m.loc[k, col] - m.loc[k, lo], m.loc[k, hi] - m.loc[k, col]] for _, k, _ in rows]).T
        ax[j].bar(x, v, 0.6, yerr=e, capsize=3, color=[c for *_, c in rows], edgecolor='white', linewidth=2)
        for xi, (_, k, _) in zip(x, rows):
            ax[j].text(xi, 0.02 * v.max(), f"{m.loc[k, 'speedup_med']:.1f}×", ha='center', fontsize=7, color='white')
        ax[j].set_xticks(x); ax[j].set_xticklabels([r for r, *_ in rows], fontsize=7); ax[j].set_ylabel(lab); ax[j].grid(axis='x', visible=False)
    fig.suptitle('fresh test, 95% bootstrap CI; label in bar = median speedup', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'v1_vs_v2.png'); plt.close(fig)


def pred_vs_dsmc():
    """fresh test: forecast vs full DSMC for every test run, two v2 models; runs with f=0 drawn at the axis floor."""
    P = pd.read_csv(RES / 'test2_predictions.csv'); m = pd.read_csv(RES / 'test2_metrics.csv').set_index(['model', 't_obs'])
    sel = [(('params_th', 0.), 'no DSMC: parameters + theory', C['theory']), (('ens', 10.), 'ensemble, fragment t ≤ 10', C['hist'])]
    lo = 1e-3
    fig, ax = plt.subplots(2, 2, figsize=(8.6, 8))
    for r, (key, name, c) in enumerate(sel):
        q = P[(P.model == key[0]) & (P.t_obs == key[1])]; mm = m.loc[key]
        a = ax[r, 0]; ft, fp = np.maximum(100 * q.f_true, lo), np.maximum(100 * q.f_pred, lo)
        a.scatter(ft, fp, s=6, c=c, alpha=0.45, lw=0); a.plot([lo, 100], [lo, 100], c='0.3', lw=1)
        a.set(xscale='log', yscale='log', xlim=(lo * 0.7, 130), ylim=(lo * 0.7, 130), xlabel='DSMC f(3000) [%]', ylabel='forecast f(3000) [%]')
        a.set_title(f'{name}: f MAE {mm.f_mae_pp:.2f} pp', fontsize=9)
        a = ax[r, 1]; yt, yp = 10 ** q.y_true, 10 ** q.y_pred
        a.scatter(yt, yp, s=6, c=c, alpha=0.45, lw=0); e = [yt.min() / 2, yt.max() * 2]; a.plot(e, e, c='0.3', lw=1)
        a.fill_between(e, [e[0] / 2, e[1] / 2], [e[0] * 2, e[1] * 2], color='0.5', alpha=0.12, lw=0, label='within ×2')
        a.set(xscale='log', yscale='log', xlabel='DSMC $T_r(3000)$', ylabel='forecast $T_r(3000)$')
        a.set_title(f'{name}: {mm.Tr_mae_dex:.3f} dex, {100*mm.Tr_within2:.0f}% within ×2', fontsize=9); a.legend(fontsize=7, frameon=False, loc='upper left')
    fig.suptitle(f'fresh test, 2000 runs from 400 unseen parameter sets (f = 0 shown at {lo:g}%)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'pred_vs_dsmc_v2.png'); plt.close(fig)


if __name__ == '__main__':
    FIGS.mkdir(exist_ok=True); tradeoff(); v1_vs_v2(); pred_vs_dsmc()
    print('figs written: v2/figs/tradeoff.png, v2/figs/v1_vs_v2.png, v2/figs/pred_vs_dsmc_v2.png')
