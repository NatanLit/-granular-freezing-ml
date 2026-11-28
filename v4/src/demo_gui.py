"""Interactive poster demo (matplotlib window). Parameters -> theory ODE + v4 forecast (live) -> optional real DSMC check.

  python v4/src/demo_gui.py                 # window (TkAgg); curves model loads in the background
  python v4/src/demo_gui.py --no-curves     # skip the 342 MB curves model
  python v4/src/demo_gui.py --selftest [--no-curves] [--selftest-dsmc]   # headless: renders PNGs into v4/figs/demo and exits
Reuses demo_v4 (models, theory, expected error, run_dsmc). Nothing in the existing files is changed.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse, threading
sys.stdout.reconfigure(errors='replace')
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import fast_theory  # noqa: E402
import demo_v4 as D  # noqa: E402
from gen_dataset import FIXED, TMAX, touts, BOUNDS  # noqa: E402
from eval_test5 import V4, X_nodsmc  # noqa: E402

COL = dict(dsmc='#333333', ml='#1f5fbf', theory='#d9622b', warn='#e0a100', bg='#f6f6f4')
PRESETS = [('Paper run A', 100, 0.1, 0.01), ('Intermediate', 300, 0.2, 0.012),
           ('Borderline', 53.03, 0.01429, 0.005728), ('Strong freezing', 500, 0.3, 0.007)]
LIM = dict(Tt0=(1., 1e4), theta0=(0.01, 1.), mu_k=(0.003, 0.03))
FIGDIR = C.ROOT / 'v4' / 'figs' / 'demo'


class Engine:
    """All numerics, no GUI. predict() ~ 0.1-0.3 s."""
    def __init__(self, want_curves=True):
        t0 = time.perf_counter(); self.v4 = V4(joblib.load(C.OUT / 'models' / 'v4_models.joblib'))
        self.t_load = time.perf_counter() - t0; self.g = touts()
        self.curves = None; self.curves_state = 'off' if not want_curves else 'loading'; self.t_curves = None
        if want_curves:
            threading.Thread(target=self._load_curves, daemon=True).start()

    def _load_curves(self):
        try:
            t0 = time.perf_counter(); self.curves = joblib.load(C.OUT / 'models' / 'v4_curves.joblib')
            self.t_curves = time.perf_counter() - t0; self.curves_state = 'ready'
        except Exception as e:  # GUI must work without it
            print('curves model failed:', e); self.curves_state = 'failed'

    def predict(self, Tt0, th0, mk):
        t0 = time.perf_counter()
        lTt, lTr, _ = fast_theory.cool(Tt0, th0, mk, self.g, FIXED)
        meta = pd.DataFrame(dict(Tt0=[Tt0], theta0=[th0], mu_k=[mk]))
        out = self.v4.predict(meta, lTt[None], lTr[None])
        r = dict(Tt0=Tt0, th0=th0, mk=mk, lTt=lTt, lTr=lTr, f=float(out['f'][0]), y=float(out['y_stacked'][0]), p=float(out['p_freeze'][0]))
        r['f_th'] = float(C.f_maxwell(10 ** lTr[-1])); r['Tr_th'] = float(10 ** lTr[-1]); r['Tr_ml'] = 10 ** r['y']
        r['border'] = D.BORDER[0] < r['p'] < D.BORDER[1]
        reg, eT, eF, n = D.expected_error(r['f'])
        if r['border']:
            b = pd.read_csv(C.RES / 'borderline.csv').set_index('data').loc['test 5 (400 sets)']
            eT, n, reg = float(b.Tr_mae_flagged), int(b.flagged), 'borderline flag'
        r.update(reg=reg, eT=eT, eF=eF, nreg=n)
        r['out_of_range'] = [k for k, v in (('T_t(0)', Tt0), ('theta0', th0), ('mu_k', mk)) if not LIM[{'T_t(0)': 'Tt0'}.get(k, k)][0] * 0.9999 <= v <= LIM[{'T_t(0)': 'Tt0'}.get(k, k)][1] * 1.0001]
        r['ml_curve'] = self.ml_curve(r, meta, lTt, lTr)
        r['t_pred'] = time.perf_counter() - t0
        return r

    def ml_curve(self, r, meta, lTt, lTr):
        if self.curves is None:
            return None
        b = self.curves; X = X_nodsmc(meta, lTt[None], lTr[None]); idx = b['idx']
        Tt = np.array([lTt[i] + b['models'][('Tt', j)].predict(X)[0] for j, i in enumerate(idx)])
        Tr = np.array([lTr[i] + b['models'][('Tr', j)].predict(X)[0] for j, i in enumerate(idx)])
        return b['t'], 10 ** Tt, 10 ** Tr


def dsmc_worker(args):      # top-level: spawn-safe
    return D.run_dsmc(args)


def build_gui(eng, selftest=False):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.size': 15, 'axes.titlesize': 17, 'axes.labelsize': 16, 'legend.fontsize': 13})
    fig = plt.figure(figsize=(18, 9.6), facecolor=COL['bg'])
    try:
        fig.canvas.manager.set_window_title('Granular gas surrogate: live demo')
        fig.canvas.manager.full_screen_toggle() if False else None
    except Exception:
        pass
    S = dict(res=None, dsmc=None, job=None, ex=None, t0=0., seeds=3, timer=None, busy=False)
    fig.text(0.02, 0.965, 'Granular gas: ML surrogate vs DSMC vs theory', fontsize=24, weight='bold', va='center')

    # --- sliders (log scale; slider position = log10 value)
    sl = {}
    for i, (key, lab, fmt) in enumerate((('Tt0', 'T_t(0)', '{:.4g}'), ('theta0', 'theta0 = T_r(0)/T_t(0)', '{:.4g}'), ('mu_k', 'mu_k', '{:.4g}'))):
        ax = fig.add_axes([0.05, 0.855 - 0.075 * i, 0.30, 0.03], facecolor='#e4e4e0')
        lo, hi = np.log10(LIM[key][0]), np.log10(LIM[key][1])
        s = Slider(ax, '', lo, hi, valinit=np.log10(PRESETS[1][1 + i]), color=COL['ml'], valfmt='%.3f')
        s.valtext.set_visible(False); s.vline.set_visible(False); s.key, s.fmt = key, fmt
        fig.text(0.02, 0.905 - 0.075 * i, lab, fontsize=16, weight='bold', va='center')
        s.vt = fig.text(0.35, 0.905 - 0.075 * i, '', fontsize=18, weight='bold', color=COL['ml'], ha='right', va='center')
        sl[key] = s
    def val(k): return 10 ** sl[k].val
    def relabel(_=None):
        for s in sl.values():
            s.vt.set_text(s.fmt.format(10 ** s.val))
        fig.canvas.draw_idle()
    for s in sl.values():
        s.on_changed(relabel)
    relabel()

    # --- preset buttons
    btns = []
    for i, (name, a, b, c) in enumerate(PRESETS):
        ax = fig.add_axes([0.02 + 0.1675 * (i % 2) * 1.0, 0.585 - 0.055 * (i // 2), 0.16, 0.045])
        bt = Button(ax, name, color='#dcdcd6', hovercolor='#c8d4e8'); bt.label.set_fontsize(15); btns.append(bt)
        bt.on_clicked(lambda _e, a=a, b=b, c=c: set_params(a, b, c))
    axd = fig.add_axes([0.02, 0.465, 0.328, 0.05]); bd = Button(axd, f'Run DSMC check ({S["seeds"]} seeds)', color='#d5d5d0', hovercolor='#b9b9b2'); bd.label.set_fontsize(16)

    # --- result panel
    axp = fig.add_axes([0.02, 0.02, 0.328, 0.43]); axp.axis('off'); axp.set_xlim(0, 1); axp.set_ylim(0, 1)
    # --- plot
    axg = fig.add_axes([0.45, 0.10, 0.52, 0.80], facecolor='white')
    status = fig.text(0.45, 0.025, '', fontsize=14, color='#555555')

    def set_params(a, b, c):
        for k, v in zip(('Tt0', 'theta0', 'mu_k'), (a, b, c)):
            sl[k].eventson = False; sl[k].set_val(np.log10(v)); sl[k].eventson = True
        relabel(); S['dsmc'] = None; update()

    def txt(x, y, s, **kw):
        kw.setdefault('fontsize', 16); axp.text(x, y, s, va='center', transform=axp.transAxes, **kw)

    def draw_panel():
        axp.clear(); axp.axis('off'); axp.set_xlim(0, 1); axp.set_ylim(0, 1); r = S['res']; d = S['dsmc']
        axp.add_patch(FancyBboxPatch((0, 0.0), 1, 1, boxstyle='round,pad=0,rounding_size=0.02', fc='white', ec='#bbbbbb', transform=axp.transAxes))
        txt(0.03, 0.94, '', fontsize=1)
        txt(0.03, 0.935, 'Frozen fraction f(3000)', weight='bold', fontsize=15)
        txt(0.03, 0.835, f'{100*r["f"]:.2f} %', fontsize=34, weight='bold', color=COL['ml'])
        txt(0.52, 0.935, 'T_r(3000)', weight='bold', fontsize=15)
        txt(0.52, 0.835, f'{r["Tr_ml"]:.2e}', fontsize=34, weight='bold', color=COL['ml'])
        txt(0.03, 0.74, f'theory alone: {100*r["f_th"]:.3g} %', color=COL['theory'], fontsize=15)
        txt(0.52, 0.74, f'theory alone: {r["Tr_th"]:.2e}', color=COL['theory'], fontsize=15)
        txt(0.03, 0.665, f'P(frozen) = {r["p"]:.2f}', fontsize=19, weight='bold')
        txt(0.52, 0.665, f'ML is x{10**abs(r["y"]-np.log10(r["Tr_th"])):.3g} from theory', fontsize=13, color='#555555')
        txt(0.03, 0.595, f'expected error, regime "{r["reg"]}":' if not r['border'] else 'expected T_r error (borderline flag):', fontsize=13, color='#444444')
        txt(0.03, 0.54, f'f +-{r["eF"]:.2f} pp,  T_r x{10**r["eT"]:.2f}' if not r['border'] else f'T_r x{10**r["eT"]:.2f}  (single run can be far off)', fontsize=15, weight='bold')
        y = 0.47
        if r['border']:
            axp.add_patch(FancyBboxPatch((0.02, 0.30), 0.96, 0.15, boxstyle='round,pad=0,rounding_size=0.02', fc=COL['warn'], ec='#7a5a00', lw=2, transform=axp.transAxes))
            txt(0.04, 0.41, 'WARNING: BORDERLINE REGIME', weight='bold', fontsize=17, color='black')
            txt(0.04, 0.34, 'freezing is random run to run: one DSMC run\ncan differ by orders of magnitude', fontsize=12, color='black')
            y = 0.25
        if r['out_of_range']:
            txt(0.03, y, 'OUT OF TRAINING RANGE: ' + ', '.join(r['out_of_range']) + ' (unreliable)', color='#b00020', weight='bold', fontsize=14); y -= 0.06
        if d is not None:
            f_t, Tr_t = d['f'], d['Tr']; yt = np.log10(Tr_t)
            txt(0.03, y - 0.02, f'DSMC ({len(f_t)} seeds, {d["wall"]:.0f} s):', weight='bold', fontsize=15, color=COL['dsmc']); y -= 0.075
            for s_, fv, tv in zip(d['seeds'], f_t, Tr_t):
                txt(0.03, y, f'seed {s_ % 1000}: f = {100*fv:.2f} %   T_r = {tv:.2e}', fontsize=13, color=COL['dsmc']); y -= 0.05
            txt(0.03, y - 0.005, f'ML: f {100*(r["f"]-f_t.mean()):+.2f} pp,  T_r  x{10**(r["y"]-yt.mean()):.2f} of DSMC mean', fontsize=15, weight='bold', color=COL['ml'])
            txt(0.03, y - 0.065, f'theory: T_r  x{10**(np.log10(r["Tr_th"])-yt.mean()):.3g} of DSMC mean', fontsize=14, color=COL['theory'])
        elif S['busy']:
            txt(0.03, y - 0.03, 'DSMC running ...', fontsize=16, color=COL['dsmc'])
        else:
            txt(0.03, y - 0.02, 'DSMC not run for these parameters', fontsize=13, color='#777777')

    def draw_plot():
        r = S['res']; d = S['dsmc']; ax = axg; ax.clear(); g = eng.g[1:]
        ax.loglog(g, 10 ** r['lTr'][1:], c=COL['theory'], lw=3, ls='--', label='T_r theory alone')
        ax.loglog(g, 10 ** r['lTt'][1:], c=COL['theory'], lw=2.2, ls=':', label='T_t theory alone')
        if d is not None:
            for j, o in enumerate(d['outs']):
                ax.loglog(o[1:, 0], o[1:, 2], c=COL['dsmc'], lw=2.4, alpha=.9, label='T_r DSMC' if j == 0 else None)
                ax.loglog(o[1:, 0], o[1:, 1], c=COL['dsmc'], lw=1.8, ls=':', alpha=.9, label='T_t DSMC' if j == 0 else None)
        mc = r['ml_curve']
        if mc is not None:
            ax.loglog(mc[0], mc[2], c=COL['ml'], lw=3.2, marker='o', ms=4, label='T_r ML v4')
            ax.loglog(mc[0], mc[1], c=COL['ml'], lw=2.2, ls=':', label='T_t ML v4')
        ax.errorbar([3000], [r['Tr_ml']], yerr=[[r['Tr_ml'] * (1 - 10 ** -r['eT'])], [r['Tr_ml'] * (10 ** r['eT'] - 1)]], fmt='*', c=COL['ml'], ms=22, mec='black', mew=1, capsize=6, zorder=6, label='ML v4 T_r(3000) +- exp. error')
        ax.axvline(3000, c='#999999', lw=1.5, ls='-', zorder=0); ax.text(3000, 0.97, ' t = 3000', transform=ax.get_xaxis_transform(), ha='right', va='top', color='#666666', fontsize=13, rotation=90)
        ax.set_xlabel('time t'); ax.set_ylabel('temperature'); ax.set_xlim(0.9, 4500); ax.grid(alpha=.25, which='both')
        ax.set_title(f'T_t(0)={r["Tt0"]:.4g}, theta0={r["th0"]:.4g}, mu_k={r["mk"]:.4g}', fontsize=17)
        ax.legend(loc='best', frameon=True, framealpha=.9, ncol=2, fontsize=12)
        if r['border']:
            for sp in ax.spines.values():
                sp.set_edgecolor(COL['warn']); sp.set_linewidth(5)
        else:
            for sp in ax.spines.values():
                sp.set_edgecolor('black'); sp.set_linewidth(0.8)

    def note():
        r = S['res']; cs = eng.curves_state
        c = {'loading': 'loading curves model ... (ML curve appears when ready)', 'ready': f'ML curves model loaded ({eng.t_curves:.1f} s)' if eng.t_curves else 'ML curves ready',
             'off': 'curves model off (--no-curves)', 'failed': 'curves model failed to load'}[cs]
        status.set_text(f'prediction {1e3*r["t_pred"]:.0f} ms   |   {c}' + (f'   |   {S["msg"]}' if S.get('msg') else ''))

    def update(_=None):
        S['res'] = eng.predict(val('Tt0'), val('theta0'), val('mu_k'))
        S['res_key'] = (val('Tt0'), val('theta0'), val('mu_k')); draw_panel(); draw_plot(); note(); fig.canvas.draw_idle()
    def on_release(ev):
        if any(s.ax is ev.inaxes for s in sl.values()):
            S['dsmc'] = None; update()
    fig.canvas.mpl_connect('button_release_event', on_release)

    # --- DSMC in background processes
    def start_dsmc(_e=None):
        if S['busy']:
            return
        from concurrent.futures import ProcessPoolExecutor
        r = S['res']; S['seeds_l'] = [D.SEED0 + k for k in range(S['seeds'])]
        S['ex'] = ProcessPoolExecutor(max_workers=max(1, min(S['seeds'], (os.cpu_count() or 2) - 2)))
        S['futs'] = [S['ex'].submit(dsmc_worker, (r['Tt0'], r['th0'], r['mk'], s)) for s in S['seeds_l']]
        S['busy'] = True; S['t0'] = time.perf_counter(); S['key'] = S['res_key']; bd.label.set_text('DSMC running ...'); draw_panel(); fig.canvas.draw_idle()
        if S['timer'] is None:
            S['timer'] = fig.canvas.new_timer(interval=500); S['timer'].add_callback(poll)
        S['timer'].start()
    def poll():
        el = time.perf_counter() - S['t0']; done = sum(f.done() for f in S['futs'])
        if done < len(S['futs']):
            S['msg'] = f'DSMC: {done}/{len(S["futs"])} done, {el:.0f} s elapsed'; bd.label.set_text(f'DSMC running {el:.0f} s ({done}/{len(S["futs"])})'); note(); fig.canvas.draw_idle(); return
        S['timer'].stop(); res = [f.result() for f in S['futs']]; S['ex'].shutdown(); S['busy'] = False
        bd.label.set_text(f'Run DSMC check ({S["seeds"]} seeds)'); S['msg'] = f'DSMC finished in {el:.0f} s'
        if S['key'] != S['res_key']:       # parameters changed meanwhile: discard
            S['msg'] = 'DSMC result discarded (parameters changed)'; draw_panel(); note(); fig.canvas.draw_idle(); return
        outs = [x[0] for x in res]
        S['dsmc'] = dict(outs=outs, f=np.array([o[-1, 3] for o in outs]), Tr=np.array([o[-1, 2] for o in outs]), seeds=S['seeds_l'], wall=el)
        draw_panel(); draw_plot(); note(); fig.canvas.draw_idle()
    bd.on_clicked(start_dsmc)

    def wait_dsmc():            # for selftest
        start_dsmc()
        while S['busy']:
            time.sleep(0.5); poll()
    if not selftest:
        def curves_tick():
            if eng.curves_state == 'ready' and S['res'] is not None and S['res']['ml_curve'] is None:
                update()
            elif eng.curves_state != 'loading':
                tm.stop()
        tm = fig.canvas.new_timer(interval=1000); tm.add_callback(curves_tick); tm.start(); S['ctimer'] = tm
    update()
    return fig, S, set_params, update, wait_dsmc, bd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-curves', action='store_true'); ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--selftest-dsmc', action='store_true'); ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args(); T0 = time.perf_counter()
    import matplotlib
    matplotlib.use('Agg' if a.selftest else 'TkAgg')
    eng = Engine(want_curves=not a.no_curves)
    print(f'models loaded in {eng.t_load:.1f} s; imports+load total {time.perf_counter()-T0:.1f} s')
    if a.selftest:
        FIGDIR.mkdir(parents=True, exist_ok=True)
        if not a.no_curves:
            t0 = time.perf_counter()
            while eng.curves_state == 'loading':
                time.sleep(0.2)
            print(f'curves model: {eng.curves_state}, load {eng.t_curves}')
        fig, S, set_params, update, wait_dsmc, bd = build_gui(eng, selftest=True); S['seeds'] = 1 if a.selftest_dsmc else a.seeds
        for name, Tt, th, mk in PRESETS:
            set_params(Tt, th, mk); r = S['res']
            print(f'{name:16s} f={100*r["f"]:.3f}% Tr={r["Tr_ml"]:.3e} theory Tr={r["Tr_th"]:.3e} P={r["p"]:.2f} border={r["border"]} '
                  f'err="{r["reg"]}" eT={r["eT"]:.3f} latency={1e3*r["t_pred"]:.0f} ms curve={r["ml_curve"] is not None}')
            fig.savefig(FIGDIR / ('demo_gui_screenshot.png' if name == 'Intermediate' else f'demo_gui_{name.replace(" ", "_").lower()}.png'), dpi=80)
        if a.selftest_dsmc:
            set_params(300, 0.2, 0.012); t0 = time.perf_counter(); wait_dsmc(); S['seeds'] = 1
            d = S['dsmc']; print(f'DSMC check: {time.perf_counter()-t0:.1f} s, f={100*d["f"][0]:.3f}% Tr={d["Tr"][0]:.3e}')
            fig.savefig(FIGDIR / 'demo_gui_dsmc.png', dpi=80)
        print('selftest done'); return
    import matplotlib.pyplot as plt
    fig, S, *_ = build_gui(eng)
    plt.show()


if __name__ == '__main__':
    import multiprocessing; multiprocessing.freeze_support(); main()
