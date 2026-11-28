"""Poster figures (ML results + method). Plots only from saved v4 results; no retraining.
Usage: .venv/Scripts/python.exe poster/src/poster_figs.py [hero ladder regimes speed pipeline versions borderline]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / 'v4' / 'results'; OUT = ROOT / 'poster' / 'figs'; OUT.mkdir(exist_ok=True)
CACHE = ROOT / 'poster' / 'src' / 'noise_cache.csv'
DS, ML, TH, PO, NZ, WARN = '#333333', '#1f5fbf', '#d9622b', '#8e6cc4', '#9aa5b1', '#e0a100'
plt.rcParams.update({'font.size': 15, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 14,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'lines.linewidth': 2.5, 'pdf.fonttype': 42, 'hatch.linewidth': 1.5})
M = pd.read_csv(RES / 'test5_metrics.csv').set_index('model')
B = pd.read_csv(RES / 'test5_baseline.csv').set_index('model')
P = pd.read_csv(RES / 'test5_predictions.csv')
V4, TM = 'v4 final (stacked)', 'theory'


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight'); plt.close(fig)


def hero():
    th = P[P.model == TM].reset_index(drop=True); v4 = P[P.model == V4].reset_index(drop=True)
    assert (th.set_id == v4.set_id).all() and (th.seed_idx == v4.seed_idx).all()
    lg2 = np.log10(2)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6))
    x = 10 ** v4.y_true.values
    for a, p, c, lab in ((ax[0], th, TH, 'Two-temperature theory'), (ax[1], v4, ML, 'ML model v4')):
        y = 10 ** p.y_pred.values; ok = np.abs(p.y_pred - p.y_true) <= lg2
        lo, hi = min(x.min(), y.min()) * .5, max(x.max(), y.max()) * 2
        a.scatter(x, y, s=10, alpha=.35, color=c, edgecolor='none', rasterized=True)
        g = np.array([lo, hi]); a.plot(g, g, color=DS, lw=2.5)
        a.fill_between(g, g / 2, g * 2, color=NZ, alpha=.3, lw=0)
        a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
        a.set_xlabel(r'DSMC  $T_r(3000)$'); a.text(.04, .94, f'{lab}\nwithin ×2: {ok.mean() * 100:.0f} %', transform=a.transAxes, va='top', fontsize=16, color=c, fontweight='bold')
        a.set_aspect('equal'); a.tick_params(axis='both', pad=2)
    ax[0].set_ylabel(r'Predicted  $T_r(3000)$')
    fig.tight_layout(); save(fig, 'fig_hero')
    return dict(th_within2=(np.abs(th.y_pred - th.y_true) <= lg2).mean(), v4_within2=(np.abs(v4.y_pred - v4.y_true) <= lg2).mean(),
                th_max_dex=np.abs(th.y_pred - th.y_true).max(), th_p95=np.abs(th.y_pred - th.y_true).quantile(.95))


def ladder():
    rows = [('Theory', M.loc[TM], TH), ('Params-only\nML', B.loc['params-only boosting'], PO), ('v4\n(theory + ML)', M.loc[V4], ML)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for a, (k, ci, lab) in zip(ax, (('f_mae_pp', 'f', 'f(3000) MAE  [pp]'), ('Tr_mae_dex', 'Tr', r'$T_r(3000)$ MAE  [dex]'))):
        v = [r[1][k] for r in rows]; lo = [r[1][f'{ci}_ci_lo'] for r in rows]; hi = [r[1][f'{ci}_ci_hi'] for r in rows]
        xs = np.arange(3)
        a.bar(xs, v, color=[r[2] for r in rows], width=.62)
        a.errorbar(xs, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt='none', ecolor=DS, elinewidth=2.5, capsize=7, capthick=2.5)
        for xi, vi, h in zip(xs, v, hi):
            a.text(xi, h * 1.12, f'{vi:.3g}', ha='center', fontsize=16, fontweight='bold')
        a.set_xticks(xs); a.set_xticklabels([r[0] for r in rows]); a.set_ylabel(lab); a.set_yscale('log')
        a.set_ylim(min(v) * .5, max(hi) * 2.2)
    fig.tight_layout(); save(fig, 'fig_ladder')


def noise_floor():
    if CACHE.exists():
        return pd.read_csv(CACHE).noise.values
    sys.path.insert(0, str(ROOT / 'v4' / 'src')); import common as Cm
    meta, R, f, y, g = Cm.trainval(); d = pd.DataFrame(dict(g=g, f=f, y=y))
    d['loo'] = (d.groupby('g').y.transform('sum') - d.y) / 4
    bd = [(0, 0), (1e-12, .01), (.01 + 1e-12, .1), (.1 + 1e-12, 1)]
    n = np.array([np.abs(d.y - d.loo)[(d.f >= lo) & (d.f <= hi)].mean() / np.sqrt(1.25) for lo, hi in bd])
    pd.DataFrame(dict(noise=n)).to_csv(CACHE, index=False); return n


def regimes():
    reg = ['f = 0', '0 < f <= 1%', '1% < f <= 10%', 'f > 10%']; lab = ['f = 0', '0–1 %', '1–10 %', '> 10 %']
    v = np.array([M.loc[V4, f'Tr_{r}'] for r in reg]); nz = noise_floor()
    fig, ax = plt.subplots(figsize=(9, 5.4)); x = np.arange(4); w = .36
    ax.bar(x - w / 2, nz, w, color='white', edgecolor=NZ, hatch='//', label='DSMC seed-noise floor', lw=2)
    ax.bar(x + w / 2, v, w, color=ML, label='ML model v4')
    for xi, a, b in zip(x, nz, v):
        ax.text(xi - w / 2, a * 1.1, f'{a:.3f}', ha='center', fontsize=13); ax.text(xi + w / 2, b * 1.1, f'{b:.3f}', ha='center', fontsize=13, color=ML, fontweight='bold')
    ax.set_yscale('log'); ax.set_ylim(.004, 1.2); ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_xlabel('true frozen fraction f(3000)'); ax.set_ylabel(r'$T_r(3000)$ error  [dex]'); ax.legend(loc='upper right', frameon=False)
    fig.tight_layout(); save(fig, 'fig_regimes'); return v, nz


def speed():
    ode, inf, dsmc = 0.056, 0.385e-3, 12.2
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    vals = [dsmc, ode + inf]; ax.bar([0, 1], vals, color=[DS, ML], width=.55)
    ax.set_yscale('log'); ax.set_ylim(.02, 60); ax.set_xticks([0, 1]); ax.set_xticklabels(['DSMC\nsimulation', 'ML model v4\n(ODE + inference)'])
    ax.set_ylabel('time per forecast  [s]')
    ax.text(0, dsmc * 1.15, '12.2 s', ha='center', fontsize=18, fontweight='bold'); ax.text(1, vals[1] * 1.15, '0.056 s', ha='center', fontsize=18, fontweight='bold', color=ML)
    ax.annotate('', xy=(.4, vals[1] * 1.6), xytext=(.4, dsmc * .8), arrowprops=dict(arrowstyle='-|>', lw=3, color=WARN))
    ax.text(.5, 1.2, '211×\nfaster', ha='left', va='center', fontsize=24, fontweight='bold', color=WARN)
    fig.tight_layout(); save(fig, 'fig_speed')


def box(ax, x, y, w, h, txt, fc, ec, fs=17, tc='white', bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=2.5))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=tc, fontweight='bold' if bold else 'normal', linespacing=1.25)


def arrow(ax, p, q, c=DS):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=28, lw=3, color=c))


def pipeline():
    fig, ax = plt.subplots(figsize=(8, 10.9)); ax.set_xlim(0, 8.6); ax.set_ylim(-0.4, 10.5); ax.axis('off')
    box(ax, 0.6, 9.1, 6.8, 1.15, 'DSMC simulations (synthetic)\n5607 parameter sets x 5 seeds', DS, DS, fs=17)
    arrow(ax, (4, 9.1), (4, 8.55))
    box(ax, 0.2, 7.2, 3.5, 1.3, 'Train / CV'+chr(10)+'5207 sets'+chr(10)+'(by parameter set)', '#e6e9ee', DS, tc=DS, fs=16)
    box(ax, 3.95, 7.2, 3.85, 1.3, 'Test 5: 400 sets'+chr(10)+'opened once,'+chr(10)+'preregistered', '#fdf1cf', WARN, tc=DS, fs=16)
    arrow(ax, (2.0, 7.2), (2.0, 6.75))
    box(ax, 0.2, 5.3, 7.6, 1.4, 'Inputs: $T_t(0)$, $theta_0$, $mu_k$\n+ fast theory-ODE features (0.056 s)'.replace('theta', '\\' + 'theta').replace('mu_k', '\\' + 'mu_k'), '#fbe3d6', TH, tc=DS, fs=16)
    arrow(ax, (4, 5.3), (4, 4.85))
    box(ax, 0.2, 3.0, 7.6, 1.8, '', 'white', ML)
    ax.text(4, 4.45, 'ML models', ha='center', fontsize=17, fontweight='bold', color=ML)
    box(ax, 0.4, 3.15, 2.3, 1.1, '$f$: boosting\n+ GRU', ML, ML, fs=16)
    box(ax, 2.85, 3.15, 2.3, 1.1, '$T_r$: stacked\nmodel', ML, ML, fs=16)
    box(ax, 5.3, 3.15, 2.3, 1.1, 'Classifier\nP(freeze)', ML, ML, fs=16)
    arrow(ax, (4, 3.0), (4, 2.45))
    box(ax, 0.2, 1.1, 7.6, 1.3, 'Outputs: $f(3000)$, $T_r(3000)$\nflag if 0.1 < P(freeze) < 0.9', '#fdf1cf', WARN, tc=DS, fs=17)
    ax.plot([7.8, 8.2, 8.2], [7.85, 7.85, 1.75], color=WARN, lw=3, ls='--')
    arrow(ax, (8.2, 1.75), (7.82, 1.75), c=WARN)
    ax.text(8.35, 4.8, 'final check, once', rotation=90, ha='left', va='center', fontsize=15, color=DS)
    arrow(ax, (4, 1.1), (4, 0.75))
    box(ax, 1.0, 0.0, 6.0, 0.7, '211x faster than DSMC', WARN, WARN, fs=19, tc='white', bold=True)
    save(fig, 'fig_pipeline')


def versions():
    v = ['v1', 'v2', 'v3', 'v4']; f = [.337, .241, .210, .157]; t = [.140, .128, .131, .124]; sp = [2.7, 2.0, 209, 211]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.6)); xs = np.arange(4)
    for a, y, lab, fmt in zip(ax, (f, t, sp), ('f MAE  [pp]', r'$T_r$ MAE  [dex]', 'speedup vs DSMC'), ('{:.3f}', '{:.3f}', '{:g}×')):
        a.plot(xs, y, 'o-', color=ML, ms=11)
        for xi, yi in zip(xs, y): a.annotate(fmt.format(yi), (xi, yi), textcoords='offset points', xytext=(0, 14), ha='center', fontsize=14)
        a.set_xticks(xs); a.set_xticklabels(v); a.set_ylabel(lab)
        if lab[0] == 's': a.set_yscale('log'); a.set_ylim(1, 2000); a.set_xlim(-.5, 3.6)
        else: a.set_ylim(0, max(y) * 1.3); a.set_xlim(-.5, 3.6)
    fig.tight_layout(); save(fig, 'fig_versions')


def borderline():
    b = pd.read_csv(RES / 'borderline.csv'); r = b[b.data.str.startswith('test')].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 5.2)); vals = [r.Tr_mae_not_flagged, r.Tr_mae_flagged]
    ax.bar([0, 1], vals, color=[ML, WARN], width=.55)
    for i, vv in enumerate(vals): ax.text(i, vv + .015, f'{vv:.3f}', ha='center', fontsize=18, fontweight='bold')
    ax.set_xticks([0, 1]); ax.set_xticklabels([f'not flagged\n({100 - r.flagged_share * 100:.0f} % of runs)', f'borderline flag\n({r.flagged_share * 100:.0f} % of runs)'])
    ax.set_ylabel(r'$T_r(3000)$ MAE  [dex]'); ax.set_ylim(0, .8)
    fig.tight_layout(); save(fig, 'fig_borderline'); return r


if __name__ == '__main__':
    todo = sys.argv[1:] or ['hero', 'ladder', 'regimes', 'speed', 'pipeline', 'versions', 'borderline']
    for n in todo:
        out = globals()[n](); print(n, 'ok', out if out is not None and n != 'borderline' else '')
