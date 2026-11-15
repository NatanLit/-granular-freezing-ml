"""v4 report from the saved test-5 results and models (no refits, no DSMC; test 5 was already opened once by eval_test5.py).
 1. verify: v4/models/v4_models.joblib reproduces v4/models/v4_test5_reference.npz and results/test5_metrics.csv
 2. per-model speedup (review fix): each model timed on its own; theory row = ODE only
    speedup = full DSMC wall / (fast theory ODE + inference), per run; median and ratio of totals
 3. break-even: how many forecasts pay for the training dataset (sum of DSMC wall of all train/val runs)
 4. results/test5_metrics.md, figs/pred_vs_dsmc_v4.png, figs/versions_v4.png
Usage: python v4/src/report_v4.py"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import importlib.util
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import metrics  # noqa: E402
from eval_test5 import V4  # noqa: E402
sys.path.insert(0, str(C.ROOT / 'src'))
from plots import C as PAL  # noqa: E402  (palette + rcParams of v1..v3 figures)

C.FIGS.mkdir(exist_ok=True)
tm, TR, ft, yt, tg = C.test5(); Tt, Tr, ode = C.theory(tm); tw = TR[:, -1, 6]
spec = importlib.util.spec_from_file_location('v3eval', C.V3 / 'src' / 'eval_test4.py'); v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)
M4 = V4(joblib.load(C.OUT / 'models' / 'v4_models.joblib')); M3 = v3.V3(joblib.load(C.V3 / 'models' / 'v3_models.joblib'))

# 1. verify
ref = np.load(C.OUT / 'models' / 'v4_test5_reference.npz')
assert (ref['set_id'] == tm.set_id.values).all() and (ref['seed_idx'] == tm.seed_idx.values).all()
out4 = M4.predict(tm, Tt, Tr)
for k in ('f', 'y_ml', 'y_stacked', 'p_freeze'):
    d = float(np.abs(out4[k] - ref[k]).max()); print(f'verify {k:10s} max |diff| {d:.2e}'); assert d < 1e-5, k
T = pd.read_csv(C.RES / 'test5_metrics.csv').set_index('model')
mm = metrics(ft, out4['f'], yt, out4['y_stacked'])
assert abs(mm['Tr_mae_dex'] - T.loc['v4 final (stacked)', 'Tr_mae_dex']) < 1e-6 and abs(mm['f_mae_pp'] - T.loc['v4 final (stacked)', 'f_mae_pp']) < 1e-6
print('OK: the shipped v4 model is the evaluated one')


# 2. per-model timing (best of 3 batch predictions over all 2000 runs, per run)
def timed(M):
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter(); M.predict(tm, Tt, Tr); best = min(best, time.perf_counter() - t0)
    return best / len(tm)


inf = {'v4': timed(M4), 'v3': timed(M3)}
sp = {}
for name, key in (('v4 final (stacked)', 'v4'), ('v4 ML (ens)', 'v4'), ('v3 final (stacked)', 'v3'), ('v3 ML (ens)', 'v3'), ('theory', None)):
    cost = ode + (inf[key] if key else 0.)
    sp[name] = (float(np.median(tw / cost)), float(tw.sum() / cost.sum()), 1e3 * (inf[key] if key else 0.))
print('inference ms/run: v4 %.3f, v3 %.3f; ODE median %.3f s; DSMC median %.1f s' % (1e3 * inf['v4'], 1e3 * inf['v3'], np.median(ode), np.median(tw)))

# 3. break-even
meta, R, *_ = C.trainval(); data_h = R[:, -1, 6].sum() / 3600
save_per = float(np.mean(tw - (ode + inf['v4'])))
be = data_h * 3600 / save_per
print(f'dataset {data_h:.1f} CPU-h ({len(meta)} runs); mean saving {save_per:.1f} s/forecast -> break-even {be:,.0f} forecasts')

# 4. markdown table
REG = ['f = 0', '0 < f <= 1%', '1% < f <= 10%', 'f > 10%']
L = ['# v4 test 5 (sets 3207..3606, 400 × 5 = 2000 runs, opened once)', '',
     'f MAE in percentage points, log10 T_r(3000) MAE in dex (T_r(3000) is the value at t = 3000, not a limit). '
     '95 % CI: paired bootstrap over parameter sets; Δ = difference to `v3 final (stacked)` (shipped v3 model, same runs). '
     'Speedup = full DSMC wall / (fast theory ODE + inference of that model), per run: median / ratio of totals; '
     'theory row = ODE only. No DSMC in any model.', '',
     '| model | f MAE [pp] (CI) | Δf [pp] (CI) | T_r MAE [dex] (CI) | ΔT_r [dex] (CI) | within ×2 | speedup median / total |',
     '|---|---|---|---|---|---|---|']
for name, r in T.iterrows():
    s = sp[name]
    L.append(f'| {name} | {r.f_mae_pp:.3f} ({r.f_ci_lo:.3f}–{r.f_ci_hi:.3f}) | {r.df_vs_ref:+.3f} ({r.df_lo:+.3f}…{r.df_hi:+.3f}) | '
             f'{r.Tr_mae_dex:.4f} ({r.Tr_ci_lo:.3f}–{r.Tr_ci_hi:.3f}) | {r.dTr_vs_ref:+.4f} ({r.dTr_lo:+.4f}…{r.dTr_hi:+.4f}) | '
             f'{r.Tr_within2:.0%} | {s[0]:.0f}× / {s[1]:.0f}× |')
L += ['', '## By regime (true f(3000)); T_r MAE [dex] / f MAE [pp]', '',
      '| model | ' + ' | '.join(f'{g} (n = {int(T.iloc[0][f"n_{g}"])})' for g in REG) + ' |', '|---' * (len(REG) + 1) + '|']
for name, r in T.iterrows():
    L.append(f'| {name} | ' + ' | '.join(f'{r[f"Tr_{g}"]:.3f} / {r[f"f_{g}"]:.3f}' for g in REG) + ' |')
L += ['', f'Inference per run: v4 {1e3*inf["v4"]:.2f} ms, v3 {1e3*inf["v3"]:.2f} ms; fast theory ODE median {np.median(ode):.3f} s; '
      f'full DSMC median {np.median(tw):.1f} s (one PC, 16 cores).',
      f'Break-even: the train/val dataset cost {data_h:.1f} CPU-h ({len(meta)} runs); one forecast saves {save_per:.1f} s on average, '
      f'so the dataset pays off after ~{be:,.0f} forecasts.']
(C.RES / 'test5_metrics.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

# figures
P = pd.read_csv(C.RES / 'test5_predictions.csv'); g = P[P.model == 'v4 final (stacked)'].sort_values(['set_id', 'seed_idx'])
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
FL = 1e-3
ax[0].scatter(np.maximum(100 * g.f_true, FL), np.maximum(100 * g.f_pred, FL), s=6, alpha=.5, color=PAL['hist'], edgecolors='none')
ax[0].plot([FL, 100], [FL, 100], color='0.4', lw=1); ax[0].set(xscale='log', yscale='log', xlabel='DSMC f(3000) [%]', ylabel='v4 prediction [%]',
                                                             title=f'f: MAE {T.loc["v4 final (stacked)", "f_mae_pp"]:.3f} pp (f = 0 drawn at {FL}%)')
ax[1].scatter(g.y_true, g.y_pred, s=6, alpha=.5, color=PAL['params'], edgecolors='none')
lim = [min(g.y_true.min(), g.y_pred.min()), max(g.y_true.max(), g.y_pred.max())]
ax[1].plot(lim, lim, color='0.4', lw=1); ax[1].plot(lim, np.add(lim, np.log10(2)), color='0.6', lw=.8, ls='--'); ax[1].plot(lim, np.subtract(lim, np.log10(2)), color='0.6', lw=.8, ls='--')
ax[1].set(xlabel='DSMC log10 T_r(3000)', ylabel='v4 prediction', title=f'T_r(3000): MAE {T.loc["v4 final (stacked)", "Tr_mae_dex"]:.3f} dex (dashed: ×2)')
fig.suptitle('v4 final model on test 5 (2000 runs, no DSMC in the input)'); fig.tight_layout(); fig.savefig(C.FIGS / 'pred_vs_dsmc_v4.png'); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
names = ['v3 final (stacked)', 'v4 final (stacked)']; col = [PAL['last_T'], PAL['hist']]
for j, (c, lo, hi, lab) in enumerate((('f_mae_pp', 'f_ci_lo', 'f_ci_hi', 'f(3000) MAE [pp]'), ('Tr_mae_dex', 'Tr_ci_lo', 'Tr_ci_hi', 'log10 T_r(3000) MAE [dex]'))):
    v = T.loc[names, c].values; e = np.vstack([v - T.loc[names, lo].values, T.loc[names, hi].values - v])
    ax[j].bar(['v3 (2407 sets)', 'v4 (5207 sets)'], v, yerr=e, color=col, width=.55, capsize=4)
    for k, x in enumerate(v):
        ax[j].text(k, x / 2, f'{x:.3f}', ha='center', color='white', fontsize=10)
    ax[j].set(ylabel=lab)
fig.suptitle('Same test 5 runs, paired: v4 vs shipped v3 (95 % CI per model)'); fig.tight_layout(); fig.savefig(C.FIGS / 'versions_v4.png'); plt.close(fig)
print('ok: results/test5_metrics.md, figs/pred_vs_dsmc_v4.png, figs/versions_v4.png')
