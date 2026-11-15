"""Markdown tables from the saved test results: v3/results/test3_metrics.md, test4_metrics.md.
Usage: python v3/src/tables_v3.py"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def sp(r):
    return 'no DSMC, no theory (ms)' if pd.isna(r.speedup_med) else f'{r.speedup_med:.1f}× / {r.speedup_total:.1f}×'


t3 = pd.read_csv(C.RES / 'test3_metrics.csv')
L = ['# v3 test 3 (sets 2407..2806, 400 × 5 = 2000 runs, opened once)', '',
     'f MAE in percentage points, log10 T_r(3000) MAE in dex, 95 % paired-bootstrap CI over parameter sets. '
     'Speedup = full DSMC wall / (fragment + fast theory ODE + inference), median / ratio of totals. '
     'Δ = difference to `v2_no_dsmc` (v2 shipped no-DSMC model, original theory ODE).', '',
     '| model | type | f MAE [pp] (CI) | Δf [pp] (CI) | T_r MAE [dex] (CI) | ΔT_r [dex] (CI) | T_r within ×2 | speedup median / total |',
     '|---|---|---|---|---|---|---|---|']
for r in t3.itertuples():
    L.append(f'| {r.model} | {r.kind} | {r.f_mae_pp:.3f} ({r.f_ci_lo:.3f}–{r.f_ci_hi:.3f}) | {r.df_vs_ref:+.3f} ({r.df_lo:+.3f}…{r.df_hi:+.3f}) | '
             f'{r.Tr_mae_dex:.3f} ({r.Tr_ci_lo:.3f}–{r.Tr_ci_hi:.3f}) | {r.dTr_vs_ref:+.3f} ({r.dTr_lo:+.3f}…{r.dTr_hi:+.3f}) | '
             f'{r.Tr_within2:.0%} | {sp(r)} |')
(C.RES / 'test3_metrics.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

t4 = pd.read_csv(C.RES / 'test4_metrics.csv')
L = ['# v3b test 4 (sets 2807..3206, 400 × 5 = 2000 runs, opened once): theory gate', '',
     'Δ = difference to `ml (ens_nodsmc)`; 95 % paired-bootstrap CI over parameter sets. No DSMC in any model.', '',
     '| model | f MAE [pp] | T_r MAE [dex] (CI) | ΔT_r [dex] (CI) | within ×2 | T_r: f = 0 | 0 < f ≤ 1 % | 1–10 % | f > 10 % | speedup median |',
     '|---|---|---|---|---|---|---|---|---|---|']
for r in t4.itertuples(index=False):
    d = r._asdict()
    L.append(f"| {d['model']} | {d['f_mae_pp']:.3f} | {d['Tr_mae_dex']:.3f} ({d['Tr_ci_lo']:.3f}–{d['Tr_ci_hi']:.3f}) | "
             f"{d['dTr_vs_ref']:+.4f} ({d['dTr_lo']:+.4f}…{d['dTr_hi']:+.4f}) | {d['Tr_within2']:.0%} | "
             + ' | '.join(f'{v:.3f}' for v in t4.loc[t4.model == d['model'], [c for c in t4.columns if c.startswith('Tr_') and '%' in c or c == 'Tr_f = 0']].values[0])
             + f" | {d['speedup_med']:.0f}× |")
(C.RES / 'test4_metrics.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('ok')
