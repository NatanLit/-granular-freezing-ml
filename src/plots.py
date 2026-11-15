"""Poster figures (png, figs/) from results/*.csv. Run after cv.py and evaluate.py.
  pred_vs_dsmc.png      predicted vs DSMC for f and T_r(3000), log axes (best model at --tobs-main)
  model_comparison.png  CV error (mean ± std over repeated group splits) per feature set
  error_vs_tobs.png     CV error vs length of the observed fragment
  speedup.png           median speedup vs full DSMC (fragment time included), IQR bars
  theory_vs_dsmc.png    T_r(3000): two-temperature theory vs DSMC on the test sets"""
import sys, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

RES, FIGS = data.OUT / 'results', data.OUT / 'figs'
# fixed categorical order (slot 1..6), never cycled
C = dict(params='#2a78d6', last_T='#eb6834', last='#1baf7a', hist='#eda100', theory='#e87ba4', ode='#e87ba4', extra='#008300')
LABEL = {'params': 'M0: parameters only', 'last_T': 'M1-T: last $T_t,T_r$', 'last': 'M1: last state (4 obs.)',
         'hist': 'M2: history (same 4 obs.)', 'theory_t0': 'two-temp. theory from t=0', 'theory_restart': 'theory restarted at $t_{obs}$'}
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 2, 'savefig.dpi': 160, 'savefig.facecolor': 'white'})
FLOOR_F = 1e-3  # % — runs with f = 0 are drawn at this edge value


def cv_summary(suffix):
    cv = pd.read_csv(RES / 'cv_metrics.csv')
    cv = cv[cv.kind.str.endswith(suffix) if suffix else ~cv.kind.str.contains(r'\+')].copy()
    cv['base'] = cv.kind.str.replace('+params', '', regex=False)
    return cv.drop(columns=['kind']).groupby(['t_obs', 'base', 'model']).agg(['mean', 'std']).reset_index()


def pred_vs_dsmc(to, kind_f, kind_tr, model_f, model_tr):
    P = pd.read_csv(RES / 'test_predictions.csv')
    pf = P[(P.t_obs == to) & (P.kind == kind_f) & (P.model == model_f)]
    pt = P[(P.t_obs == to) & (P.kind == kind_tr) & (P.model == model_tr)]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.9))
    x, yv = np.maximum(100 * pf.f_true, FLOOR_F), np.maximum(100 * pf.f_pred, FLOOR_F)
    ax[0].scatter(x, yv, s=9, c=C['hist'], alpha=0.5, edgecolors='none')
    ax[0].plot([FLOOR_F, 100], [FLOOR_F, 100], c='0.3', lw=1)
    ax[0].set(xscale='log', yscale='log', xlabel='DSMC f(3000) [%]', ylabel='predicted f(3000) [%]',
              title=f'frozen share f, test sets (t_obs={to:g})')
    ax[0].text(0.03, 0.95, f'f = 0 runs drawn at {FLOOR_F:g}%', transform=ax[0].transAxes, fontsize=7, va='top', color='0.35')
    ax[1].scatter(10 ** pt.y_true, 10 ** pt.y_pred, s=9, c=C['hist'], alpha=0.5, edgecolors='none')
    lo, hi = 10 ** min(pt.y_true.min(), pt.y_pred.min()), 10 ** max(pt.y_true.max(), pt.y_pred.max())
    ax[1].plot([lo, hi], [lo, hi], c='0.3', lw=1)
    ax[1].set(xscale='log', yscale='log', xlabel='DSMC $T_r(3000)$', ylabel='predicted $T_r(3000)$',
              title='rotational temperature at t = 3000')
    fig.tight_layout(); fig.savefig(FIGS / 'pred_vs_dsmc.png'); plt.close(fig)


def model_comparison(to, model):
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    bases = ['params', 'last_T', 'last', 'hist']
    for j, (col, lab) in enumerate((('f_mae_pp', 'f MAE [pp]'), ('Tr_mae_dex', r'$\log_{10}T_r(3000)$ MAE [dex]'))):
        for k, (suffix, hatch) in enumerate((('', None), ('+params', '//'))):
            s = cv_summary(suffix); s = s[(s.t_obs == to) & (s.model == model)].set_index('base')
            bb = [b for b in bases if b in s.index and not (suffix and b == 'params')]
            xs = np.array([bases.index(b) for b in bb]) + (k - 0.5) * 0.38
            ax[j].bar(xs, s.loc[bb, (col, 'mean')], 0.36, yerr=s.loc[bb, (col, 'std')], color=[C[b] for b in bb],
                      hatch=hatch, edgecolor='white', linewidth=2, capsize=3, error_kw=dict(lw=1, ecolor='0.25'))
        ax[j].set_xticks(range(4)); ax[j].set_xticklabels(['M0\nparams', 'M1-T\nlast T', 'M1\nlast 4 obs', 'M2\nhistory'], fontsize=8)
        ax[j].set_ylabel(lab); ax[j].grid(axis='x', visible=False)
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(facecolor='0.6', label='observables only'), Patch(facecolor='0.6', hatch='//', edgecolor='white', label='+ parameters')],
                 fontsize=7, frameon=False)
    cv = pd.read_csv(RES / 'cv_metrics.csv')
    fig.suptitle(f'grouped CV ({model}), t_obs={to:g}: mean ± std over {cv.fold.nunique()} folds × {cv.repeat.nunique()} repeats', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'model_comparison.png'); plt.close(fig)


def error_vs_tobs(model):
    s = cv_summary('+params'); s0 = cv_summary('')
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for j, (col, lab) in enumerate((('f_mae_pp', 'f MAE [pp]'), ('Tr_mae_dex', r'$\log_{10}T_r$ MAE [dex]'))):
        p0 = s0[(s0.base == 'params') & (s0.model == model)]
        ax[j].axhline(p0[(col, 'mean')].iloc[0], c=C['params'], lw=1.5, ls='--', label=LABEL['params'])
        for b in ('last_T', 'last', 'hist'):
            q = s[(s.base == b) & (s.model == model)].sort_values('t_obs')
            ax[j].errorbar(q.t_obs, q[(col, 'mean')], q[(col, 'std')], c=C[b], marker='o', ms=5, capsize=3, label=LABEL[b] + ' + params')
        ax[j].set(xscale='log', xlabel='observed fragment length $t_{obs}$', ylabel=lab)
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIGS / 'error_vs_tobs.png'); plt.close(fig)


def speedup():
    S = pd.read_csv(RES / 'speedup.csv')
    g = S.groupby('t_obs')
    med = g.speedup_wall.median(); q1, q3 = g.speedup_wall.quantile(0.25), g.speedup_wall.quantile(0.75)
    meds = g.speedup_steps.median()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(med))
    ax.bar(x - 0.2, med, 0.38, yerr=[med - q1, q3 - med], color=C['params'], edgecolor='white', linewidth=2, capsize=3,
           error_kw=dict(lw=1, ecolor='0.25'), label='wall time (median, IQR)')
    ax.bar(x + 0.2, meds, 0.38, color=C['last_T'], edgecolor='white', linewidth=2, label='DSMC steps (median)')
    for xi, v, top in zip(x, med, q3):
        ax.text(xi - 0.2, top + 0.3, f"{v:.1f}×", ha="center", fontsize=8)
    ax.axhline(1, c='0.3', lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f'{t:g}' for t in med.index]); ax.set_xlabel('observed fragment length $t_{obs}$')
    ax.set_ylabel('speedup vs full DSMC (×)'); ax.legend(fontsize=7, frameon=False); ax.grid(axis='x', visible=False)
    ax.set_title('fragment + ML forecast vs full DSMC to t = 3000', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'speedup.png'); plt.close(fig)


def theory_vs_dsmc(to):
    P = pd.read_csv(RES / 'test_predictions.csv')
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    for kind, c, mk in (('theory_t0', C['theory'], 'o'), ('theory_restart', C['params'], 's')):
        p = P[(P.t_obs == to) & (P.kind == kind)]
        ax.scatter(10 ** p.y_true, 10 ** p.y_pred, s=9, c=c, marker=mk, alpha=0.5, edgecolors='none',
                   label=LABEL[kind].replace('$t_{obs}$', f't={to:g}'))
    lim = [1e-8, 1e3]; ax.plot(lim, lim, c='0.3', lw=1)
    ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim, xlabel='DSMC $T_r(3000)$', ylabel='two-temperature theory $T_r(3000)$')
    ax.legend(fontsize=7, frameon=False, loc='upper left'); ax.set_title('Gaussian closure vs DSMC (test sets)', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGS / 'theory_vs_dsmc.png'); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tobs-main', type=float, default=10.); ap.add_argument('--model', default='gbr')
    a = ap.parse_args(); FIGS.mkdir(exist_ok=True)
    import joblib
    b = joblib.load(data.OUT / 'models' / 'best.joblib')
    mf = 'gbr' if 'Hist' in type(getattr(b['model_f'], 'm', b['model_f'])).__name__ else 'ridge'
    mt = 'gbr' if 'Hist' in type(b['model_Tr']).__name__ else 'ridge'
    pred_vs_dsmc(b['t_obs'], b['kind_f'], b['kind_Tr'], mf, mt)
    model_comparison(a.tobs_main, a.model); error_vs_tobs(a.model); speedup(); theory_vs_dsmc(a.tobs_main)
    print('figs written:', sorted(p.name for p in FIGS.glob('*.png')))
