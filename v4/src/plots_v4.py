"""v4 figures for the team (from saved results only; no DSMC, no refits).
  figs/v2_vs_v4.png   : v2 (what the team saw) vs v4 final, each on a fresh test it never saw: f, T_r error, speedup
  figs/regimes_v4.png : test 5, T_r and f error by freezing regime: theory alone, v4, + DSMC seed-noise level
  figs/curves_v4.png  : T_t(t), T_r(t) curves on test 5: error vs t and three example runs
  figs/nscan_v4.png   : weak freezing, N = 20 000 vs 40 000: seed noise and v4 error fall together (feedback f < 1 %)
Usage: python v4/src/plots_v4.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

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


v2_vs_v4(); regimes(); nscan(); curves(); print('ok: figs/v2_vs_v4.png, regimes_v4.png, nscan_v4.png, curves_v4.png')
