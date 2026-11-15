"""Figures for stage 6 (GRU and curve forecasts), from saved results only (no DSMC):
  figs/gru_vs_simple.png   CV error vs t_obs: GRU vs gradient boosting (history / last state), mean ± std over 15 splits
  figs/curves_examples.png three test runs: observed fragment, DSMC future, GRU / gbr / theory forecasts of T_t(t), T_r(t)
  figs/curves_error.png    test MAE of the future log-curves, runs with and without freezing"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from plots import C  # noqa: E402  (same fixed palette and rcParams)

RES, FIGS = data.OUT / 'results', data.OUT / 'figs'
CM = {'gru': C['extra'], 'gbr': C['hist'], 'ridge': C['params'], 'theory_restart': C['theory']}
LM = {'gru': 'GRU', 'gbr': 'gradient boosting (PCA)', 'ridge': 'ridge (PCA)', 'theory_restart': 'two-temp. theory from t=10'}


def gru_vs_simple():
    g = pd.read_csv(RES / 'cv_gru.csv'); g = g[g.task == 'scalar']
    c = pd.read_csv(RES / 'cv_metrics.csv'); c = c[c.model == 'gbr']
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    series = [('GRU (full sequence + params)', g, C['extra']),
              ('boosting: history + params', c[c.kind == 'hist+params'], C['hist']),
              ('boosting: last state + params', c[c.kind == 'last+params'], C['last'])]
    for j, (col, lab) in enumerate((('f_mae_pp', 'f MAE [pp]'), ('Tr_mae_dex', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        for name, d, col_ in series:
            s = d.groupby('t_obs')[col].agg(['mean', 'std'])
            ax[j].errorbar(s.index, s['mean'], s['std'], c=col_, marker='o', ms=5, capsize=3, label=name)
        ax[j].set(xscale='log', xlabel='observed fragment length $t_{obs}$', ylabel=lab)
    ax[0].legend(fontsize=7, frameon=False)
    fig.suptitle('grouped CV on train/val sets: mean ± std over 5 folds × 3 repeats', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'gru_vs_simple.png'); plt.close(fig)


def curves_examples():
    z = np.load(RES / 'curves_test_examples.npz'); t = z['t']; Y = z['Y']; L = len(t)
    fr = Y[:, -1]  # log10 T_r(3000)
    picks = [int(np.argmin(np.abs(fr - q))) for q in (np.log10(2.5e-7), -3.0, 0.0)]  # no freezing / weak / strong
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for a, r in zip(ax, picks):
        a.loglog(z['obs_t'][r], z['obs_Tt'][r], c='0.55', lw=2.5); a.loglog(z['obs_t'][r], z['obs_Tr'][r], c='0.15', lw=2.5, label='observed fragment')
        a.loglog(t, 10 ** Y[r, :L], c='0.55', lw=1, ls=':'); a.loglog(t, 10 ** Y[r, L:], c='0.15', lw=1, ls=':', label='DSMC (truth)')
        for m in ('gru', 'gbr', 'theory_restart'):
            a.loglog(t, 10 ** z[f'P_{m}'][r, L:], c=CM[m], lw=1.5, label=LM[m] + ' $T_r$')
        a.axvline(10, c='0.6', lw=0.8, ls='--'); a.set_xlabel('t')
        a.set_title(f"test set {int(z['set_id'][r])}: DSMC $T_r(3000)$={10**Y[r,-1]:.1e}", fontsize=8)
    ax[0].set_ylabel('temperature ($T_t$ grey, $T_r$ dark)'); ax[0].legend(fontsize=6.5, frameon=False, loc='lower left')
    fig.tight_layout(); fig.savefig(FIGS / 'curves_examples.png'); plt.close(fig)


def curves_error():
    m = pd.read_csv(RES / 'metrics_curves.csv').set_index('model').loc[['ridge', 'gbr', 'gru', 'theory_restart']]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
    x = np.arange(len(m))
    ax[0].bar(x, m.Tt_curve_mae_dex, 0.6, color=[CM[k] for k in m.index], edgecolor='white', linewidth=2)
    ax[0].set_ylabel('$\\log_{10}T_t(t)$ MAE [dex], t>10'); ax[0].set_title('translational temperature', fontsize=9)
    w = 0.38
    ax[1].bar(x - w / 2, m.Tr_curve_mae_dex_nofreeze, w, color=[CM[k] for k in m.index], edgecolor='white', linewidth=2, label='runs without freezing')
    ax[1].bar(x + w / 2, m.Tr_curve_mae_dex_frozen, w, color=[CM[k] for k in m.index], hatch='//', edgecolor='white', linewidth=2, label='runs with freezing')
    ax[1].set_yscale('log'); ax[1].set_ylabel('$\\log_{10}T_r(t)$ MAE [dex], t>10'); ax[1].set_title('rotational temperature', fontsize=9)
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(facecolor='0.6', label='no freezing (f=0)'), Patch(facecolor='0.6', hatch='//', edgecolor='white', label='with freezing (f>0)')],
                 fontsize=7, frameon=False)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(['ridge', 'boosting', 'GRU', 'theory'], fontsize=8); a.grid(axis='x', visible=False)
    fig.suptitle('future-curve forecast error on test sets (t_obs = 10)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'curves_error.png'); plt.close(fig)


if __name__ == '__main__':
    gru_vs_simple(); curves_examples(); curves_error()
    print('figs written: gru_vs_simple.png, curves_examples.png, curves_error.png')
