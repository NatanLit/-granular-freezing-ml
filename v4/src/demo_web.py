"""Live demo for the jury (Streamlit, runs locally, no internet needed).

  python -m streamlit run v4/src/demo_web.py

Three parameters -> theory ODE + v4 ML forecast in ~0.1 s -> optional real DSMC check (3 seeds in parallel).
All numerics come from demo_gui.Engine / demo_v4 (nothing in the existing files is changed).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, base64, functools, re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

# figures shown in the tabs + the Inter font (the portable build copies these paths)
ASSET_FILES = ['v4/figs/demo/fig_explain_ai.png', 'v4/figs/demo/fig_explain_collision.png', 'v4/figs/demo/fig_explain_friction.png',
               'v4/figs/demo/fig_bimodal.png', 'v4/figs/demo/fig_map_compact.png', 'v4/figs/demo/fig_hero.png',
               'v4/figs/demo/fig_ladder.png', 'v4/figs/demo/fig_regimes.png', 'v4/figs/demo/fig_speed.png',
               'v4/src/static/fonts/Inter-Regular.woff2', 'v4/src/static/fonts/Inter-Medium.woff2',
               'v4/src/static/fonts/Inter-SemiBold.woff2', 'v4/src/static/fonts/Inter-LICENSE.txt']

# colours carry meaning: ink = normal, orange = so-so / theory, red = bad
INK, GREY, RULE = '#1a1a1a', '#6b6b6b', '#e4e4e2'
ORANGE, RED = '#b8742f', '#a8423a'
COL = dict(ml='#2f6fd0', theory=ORANGE, dsmc=INK, muted=GREY)
FONT = 'Inter, "Segoe UI", system-ui, sans-serif'
PRESETS = [('Paper run A', 'weak freezing', 100., 0.1, 0.01),
           ('Intermediate', 'theory fails', 300., 0.2, 0.012),
           ('Borderline', 'random outcome', 53.03, 0.01429, 0.005728),
           ('Strong freezing', 'half the grains frozen', 500., 0.3, 0.007)]
LIM = dict(Tt0=(1., 1e4), theta0=(0.01, 1.), mu_k=(0.003, 0.03))
LABEL = dict(Tt0='Initial temperature $T_t(0)$', theta0='Initial spin ratio $\\theta_0 = T_r(0)/T_t(0)$', mu_k='Kinetic friction $\\mu_k$')
HELP = dict(Tt0='Range 1 to 10 000.', theta0='Range 0.01 to 1.', mu_k='Sliding friction of the grains (Stribeck law). Range 0.003 to 0.03.')
N_SEEDS = 3
DSMC_REF_S = 12.2      # median DSMC wall time per run on the test set (PC), from the paper results

OOR_NAME = {'T_t(0)': '<i>T</i><sub>t</sub>(0)', 'theta0': 'θ<sub>0</sub>', 'mu_k': 'μ<sub>k</sub>'}
_SUP = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')


def sci(v, d=2):
    """1.47 × 10⁻² (Unicode superscripts)."""
    m, e = f'{v:.{d}e}'.split('e')
    return f'{m} × 10{str(int(e)).translate(_SUP)}'


def xr(v):
    """multiplicative ratio: ×0.98, ×155, ×5.6·10⁴."""
    if 0.01 <= v < 1000:
        return f'×{v:.3g}'
    m, e = f'{v:.1e}'.split('e')
    return f'×{float(m):.2g}·10{str(int(e)).translate(_SUP)}'


_SUPRE = re.compile('[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+')
_UNSUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻', '0123456789-')


def hs(html):
    """Unicode superscripts -> <sup> (steady baseline in HTML)."""
    return _SUPRE.sub(lambda m: '<sup>' + m.group(0).translate(_UNSUP).replace('-', '−') + '</sup>', html)


def sev(ratio):
    """colour class for a multiplicative error: ink below x2, orange below x10, red otherwise."""
    a = abs(np.log10(max(ratio, 1e-300)))
    return 'ink' if a < 0.31 else ('org' if a < 1 else 'red')


def fmt(v):
    return f'{v:,.0f}' if v >= 100 else f'{v:.4g}'


def fnum(v):
    """plain number for LaTeX captions"""
    return f'{v:.0f}' if v >= 100 else f'{v:.4g}'


@functools.lru_cache(maxsize=1)
def font_css():
    """Inter embedded as base64 (works offline, needs no server flags)."""
    out = []
    for fn, w in (('Regular', 400), ('Medium', 500), ('SemiBold', 600)):
        p = HERE / 'static' / 'fonts' / f'Inter-{fn}.woff2'
        if p.exists():
            b = base64.b64encode(p.read_bytes()).decode()
            out.append(f"@font-face{{font-family:'Inter';font-weight:{w};font-style:normal;font-display:swap;"
                       f"src:url(data:font/woff2;base64,{b}) format('woff2');}}")
    return '\n'.join(out)


CSS = """
:root {--ink:#1a1a1a; --grey:#6b6b6b; --rule:#e4e4e2; --org:#b8742f; --red:#a8423a; --f:Inter,"Segoe UI",system-ui,sans-serif;}
html, body, .stApp, .stApp *:not(.katex):not(.katex *):not([data-testid="stIconMaterial"]):not([class*="material"]) {font-family: var(--f);}
.stApp {color: var(--ink);}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"], footer, #MainMenu {display: none !important;}
.block-container {padding: 1.5rem 2.5rem 1.5rem; max-width: 1480px;}
h1 {font-size: 1.5rem !important; font-weight: 600 !important; letter-spacing: -0.015em; margin: 0 !important; padding: 0 !important;}
h3 {font-size: 1.05rem !important; font-weight: 600 !important; padding: .2rem 0 .2rem !important;}
.sub {color: var(--grey); font-size: .95rem; margin: .25rem 0 .7rem;}
.sec {font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--grey); margin: 0 0 .1rem; padding-top: .2rem;}
.cards, .tbl, .note {font-variant-numeric: tabular-nums;}
sup {font-size: .62em; line-height: 0; vertical-align: .55em; position: static;}
sub {line-height: 0;}
[data-baseweb="tab-list"] {gap: 1.6rem;}
button[data-baseweb="tab"] {padding: .5rem 0 !important; background: none;}
button[data-baseweb="tab"] p {font-size: .95rem; font-weight: 500; color: var(--grey);}
button[data-baseweb="tab"][aria-selected="true"] p {color: var(--ink);}
[data-baseweb="tab-highlight"] {background-color: var(--ink) !important; height: 2px !important;}
.cards {display: grid; grid-template-columns: 1fr 1.2fr 1fr 1fr; gap: 12px; margin: .2rem 0 .6rem;}
.card {border: 1px solid #e7e5e0; border-radius: 10px; padding: 13px 18px 12px; background: #fafaf9; min-width: 0; height: 86px; box-sizing: border-box;}
.card .lab, .card .big, .card .th {white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.card .lab {font-size: .74rem; color: var(--grey); font-weight: 500; letter-spacing: .01em;}
.card .big {font-size: 1.5rem; font-weight: 600; line-height: 1.25; margin-top: 2px; letter-spacing: -.01em;}
.card .th {font-size: .76rem; color: var(--grey); margin-top: 2px;}
.cards.eq {grid-template-columns: repeat(4, minmax(0, 1fr));}
.org {color: var(--org) !important;} .red {color: var(--red) !important;}
.note {border: 1px solid #e7e5e0; border-left: 2px solid #cfcdc8; border-radius: 8px; background: #fafaf9; padding: 8px 14px; margin: .4rem 0; font-size: .84rem; color: #3d3d3d; line-height: 1.5;}
.note.org {border-left-color: var(--org);} .note.red {border-left-color: var(--red);}
.tblwrap {border: 1px solid #e7e5e0; border-radius: 10px; background: #fafaf9; padding: 4px 14px 6px;}
.note b {font-weight: 600;}
.tbl {border-collapse: collapse; width: 100%; margin: 0 !important; font-size: .85rem; border: 0 !important;}
.tbl th, .tbl td {border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; background: none !important;}
.tbl th {font-weight: 500; color: var(--grey); text-align: right; padding: 4px 10px !important; border-bottom: 1px solid var(--ink) !important; white-space: nowrap;}
.tbl td {text-align: right; padding: 4px 10px !important; border-bottom: 1px solid var(--rule) !important; white-space: nowrap;}
.tbl th:first-child, .tbl td:first-child {text-align: left; padding-left: 0;}
.tbl tr:last-child td {border-bottom: 0 !important;}
.tbl tr.key td {font-weight: 600;}
div[data-testid="stCheckbox"] {display: flex; justify-content: flex-end; width: 100%;}
[data-testid="stVerticalBlock"]:has(> .stElementContainer > div[data-testid="stCheckbox"]) {align-items: flex-end;}
div[data-testid="stCheckbox"] p {font-size: .82rem; color: var(--grey);}
.cap {font-size: .78rem; color: var(--grey);}
div.stButton > button, div.stFormSubmitButton > button {width: 100%; height: 2.4rem; border-radius: 8px; font-weight: 500; border: 1px solid #d9d7d2; background: #fff; color: var(--ink); box-shadow: none;}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {border-color: var(--ink); color: var(--ink); background: #fff;}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {background: var(--ink); border-color: var(--ink); color: #fff;}
div.stButton > button[kind="primary"]:hover {background: #000; color: #fff;}
div.stButton > button p {font-size: .86rem;}
[data-testid="stWidgetLabel"] p {font-size: .85rem; font-weight: 500; color: #3d3d3d;}
[data-testid="stExpander"] {border: 1px solid #e7e5e0; border-radius: 10px; background: #fafaf9; box-shadow: none;}
[data-testid="stExpander"] summary p {font-size: .85rem; font-weight: 500;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color: #3d3d3d !important; opacity: 1 !important;}
[data-testid="stCaptionContainer"] p {font-size: .9rem;}
[data-testid="stProgress"] p {font-size: .82rem; color: var(--grey);}
[data-testid="stImageCaption"] {font-size: .78rem; color: var(--grey);}
"""


def card(lab, big, th='', big_cls='', th_cls=''):
    return hs(f'<div class="card"><div class="lab">{lab}</div><div class="big {big_cls}">{big}</div>'
            f'<div class="th {th_cls}">{th}</div></div>')


TR, TT = '<i>T</i><sub>r</sub>', '<i>T</i><sub>t</sub>'


def main():
    """Whole UI. Guarded so that spawned DSMC worker processes (which re-import this file as __mp_main__) do not run it."""
    st.set_page_config(page_title='Frozen spins in a granular gas', layout='wide', initial_sidebar_state='collapsed')
    st.markdown(f'<style>{font_css()}\n{CSS}</style>', unsafe_allow_html=True)

    # ---------------- engine (loaded once per server) ----------------
    @st.cache_resource(show_spinner=False)
    def get_engine():
        import demo_gui as G
        eng = G.Engine(want_curves=True)
        while eng.curves_state == 'loading':
            time.sleep(0.1)
        return eng


    @st.cache_resource(show_spinner=False)
    def get_pool():
        """Worker processes for DSMC, started once and pre-warmed (imports done before the first click)."""
        from concurrent.futures import ProcessPoolExecutor
        n = max(1, min(N_SEEDS, (os.cpu_count() or 2) - 1))
        ex = ProcessPoolExecutor(max_workers=n)
        for f in [ex.submit(exec, 'import demo_gui') for _ in range(n)]:
            f.result()
        return ex, n


    @st.cache_data(show_spinner=False, max_entries=256)
    def predict(Tt0, th0, mk):
        eng = get_engine(); cur = eng.curves
        eng.curves = None                      # 1) the forecast itself (theory ODE + v4 models): f, T_r(3000), P(freeze)
        try:
            r = eng.predict(Tt0, th0, mk)
        finally:
            eng.curves = cur
        import demo_gui as G                   # pure compute time (theory ODE + v4 models), same definition as the 211x on the poster
        meta = pd.DataFrame(dict(Tt0=[Tt0], theta0=[th0], mu_k=[mk])); t0 = time.perf_counter()
        lTt, lTr, _ = G.fast_theory.cool(Tt0, th0, mk, eng.g, G.FIXED); eng.v4.predict(meta, lTt[None], lTr[None])
        r['t_core'] = time.perf_counter() - t0
        t0 = time.perf_counter()               # 2) the whole ML cooling curve for the plot (separate curves model)
        r['ml_curve'] = eng.ml_curve(r, meta, r['lTt'], r['lTr']); r['t_curve'] = time.perf_counter() - t0
        keep = ('Tt0', 'th0', 'mk', 'lTt', 'lTr', 'f', 'y', 'p', 'f_th', 'Tr_th', 'Tr_ml', 'border', 'reg', 'eT', 'eF', 'nreg', 'out_of_range', 'ml_curve', 't_pred', 't_core', 't_curve')
        return {k: r[k] for k in keep}


    def log_grid(lo, hi, extra):
        g = {float(f'{v:.3g}') for v in np.logspace(np.log10(lo), np.log10(hi), 61)}
        return sorted(g | {float(v) for v in extra})


    def fmt(v):
        return f'{v:,.0f}' if v >= 100 else f'{v:.4g}'


    # ---------------- state ----------------
    ss = st.session_state
    if 'P' not in ss:
        ss.P = dict(Tt0=300., theta0=0.2, mu_k=0.012)
        for k in ss.P:
            ss[f's_{k}'] = ss[f'n_{k}'] = ss.P[k]
    ss.setdefault('dsmc', {})        # key (Tt0, th0, mk) -> result


    def set_params(Tt0, th0, mk):
        ss.P = dict(Tt0=float(Tt0), theta0=float(th0), mu_k=float(mk))
        for k in ss.P:
            ss[f's_{k}'] = ss[f'n_{k}'] = ss.P[k]


    def on_slider(k):
        ss.P[k] = ss[f'n_{k}'] = float(ss[f's_{k}'])


    def on_exact():
        vals = [ss['n_Tt0'], ss['n_theta0'], ss['n_mu_k']]
        set_params(*vals)


    # ---------------- chart ----------------
    def chart(r, d, P, show_tt=False):
        g = get_engine().g[1:]
        ml, th, ink = COL['ml'], COL['theory'], COL['dsmc']
        BAND, MID = 'rgba(150,150,146,0.42)', '#7c7c78'
        fig = go.Figure()

        def line(x, y, color, width, name=None, dash=None, opacity=1., hover=False):
            kw = dict(hovertemplate=name + '  %{customdata}<extra></extra>', customdata=[sci(v) for v in y]) if hover else dict(hoverinfo='skip')
            fig.add_trace(go.Scatter(x=x, y=y, mode='lines', showlegend=False, opacity=opacity,
                                     line=dict(color=color, width=width, dash=dash), **kw))

        allv = [10 ** r['lTr'][1:]]
        mc = r['ml_curve']
        if mc is not None:
            allv.append(np.asarray(mc[2]))
        # 1) DSMC ground truth, in the background: band over seeds (or a wide pale line for one run)
        if d is not None:
            n = min(len(o) for o in d['outs'])
            X = d['outs'][0][1:n, 0]; Y = np.array([o[1:n, 2] for o in d['outs']])
            allv.append(Y)
            if len(Y) == 1:
                fig.add_trace(go.Scatter(x=X, y=Y[0], mode='lines', showlegend=False, line=dict(color=BAND, width=8),
                                         hovertemplate='T<sub>r</sub> DSMC  %{customdata}<extra></extra>', customdata=[sci(v) for v in Y[0]]))
            else:
                mn, mx = Y.min(0), Y.max(0); mean = 10 ** np.log10(np.clip(Y, 1e-300, None)).mean(0)
                fig.add_trace(go.Scatter(x=X, y=mx, mode='lines', showlegend=False, line=dict(width=0), hoverinfo='skip'))
                fig.add_trace(go.Scatter(x=X, y=mn, mode='lines', showlegend=False, line=dict(width=0), fill='tonexty', fillcolor=BAND, hoverinfo='skip'))
                fig.add_trace(go.Scatter(x=X, y=mean, mode='lines', showlegend=False, line=dict(color=BAND, width=7), hoverinfo='skip'))
                fig.add_trace(go.Scatter(x=X, y=mean, mode='lines', showlegend=False, line=dict(color=MID, width=1),
                                         customdata=[f'{sci(a)} (min {sci(b)}, max {sci(c)})' for a, b, c in zip(mean, mn, mx)],
                                         hovertemplate='T<sub>r</sub> DSMC mean  %{customdata}<extra></extra>'))
            if show_tt:
                for o in d['outs']:
                    line(o[1:, 0], o[1:, 1], MID, 1, opacity=.45); allv.append(o[1:, 1])
        # 2) T_t (optional, thin and light)
        if show_tt:
            allv.append(10 ** r['lTt'][1:])
            line(g, 10 ** r['lTt'][1:], th, 1, opacity=.4)
            if mc is not None:
                line(mc[0], mc[1], ml, 1, opacity=.4); allv.append(np.asarray(mc[1]))
        # 3) theory and ML T_r
        line(g, 10 ** r['lTr'][1:], th, 1.8, 'T<sub>r</sub> theory', dash='dash', hover=True)
        if mc is not None:
            fig.add_trace(go.Scatter(x=mc[0], y=mc[2], mode='lines+markers', showlegend=False, line=dict(color=ml, width=2.5), marker=dict(size=4.5, color=ml),
                                     hovertemplate='T<sub>r</sub> ML  %{customdata}<extra></extra>', customdata=[sci(v) for v in mc[2]]))
        lo_e, hi_e = r['Tr_ml'] * (1 - 10 ** -r['eT']), r['Tr_ml'] * (10 ** r['eT'] - 1)
        fig.add_trace(go.Scatter(x=[3000], y=[r['Tr_ml']], mode='markers', showlegend=False,
                                 marker=dict(symbol='circle', size=9, color=ml, line=dict(color='white', width=1.5)),
                                 error_y=dict(type='data', symmetric=False, array=[hi_e], arrayminus=[lo_e], color=ml, thickness=1.5, width=5),
                                 hovertemplate='T<sub>r</sub>(3000) ML  ' + sci(r['Tr_ml']) + '<br>expected error ×' + f'{10**r["eT"]:.2f}<extra></extra>'))

        # y range and ticks (integer decades)
        vals = np.concatenate([np.asarray(a, float).ravel() for a in allv]); vals = vals[vals > 0]
        lo = min(np.log10(vals.min()), np.log10(max(r['Tr_ml'] - lo_e, 1e-300))); hi = np.log10(vals.max())
        pad = 0.06 * (hi - lo + 1); lo, hi = lo - pad, hi + pad
        step = max(1, int(np.ceil((hi - lo) / 11)))
        ticks = [e for e in range(int(np.ceil(lo)), int(np.floor(hi)) + 1) if e % step == 0]
        tv = [10. ** e for e in ticks]; tl = [f'10{str(e).translate(_SUP)}' for e in ticks]
        if len(ticks) < 5:     # narrow range: add 3 x 10^n ticks
            for e in range(int(np.floor(lo)), int(np.floor(hi)) + 1):
                if lo <= np.log10(3 * 10. ** e) <= hi:
                    tv.append(3 * 10. ** e); tl.append(f'3·10{str(e).translate(_SUP)}')

        # direct labels at the line ends, pushed apart in log space
        labs = [(np.log10(r['Tr_th']), f'theory<br>{xr(ratio_th(r))} {"too low" if th_low(r) else "too high"}', th if sev(ratio_th(r)) != 'red' else RED),
                (np.log10(r['Tr_ml']), 'ML', ml)]
        if d is not None:
            labs.append((float(np.log10(d['Tr']).mean()), 'DSMC', '#5a5a58'))
        labs.sort(key=lambda a: a[0])
        unit = 0.06 * (hi - lo); pos = []; hts = [t.count('<br>') + 1 for _, t, _ in labs]
        for i, (y, t, c) in enumerate(labs):
            pos.append(y if not pos else max(y, pos[-1] + unit * (hts[i - 1] + hts[i]) / 2))
        over = pos[-1] + unit * hts[-1] / 2 - hi
        if over > 0:
            pos = [p - over for p in pos]
        ann = [dict(xref='paper', yref='y', x=1.012, y=p, text=t, showarrow=False, xanchor='left', yanchor='middle', align='left',
                    font=dict(size=12, color=c, family=FONT)) for p, (y, t, c) in zip(pos, labs)]
        ann.append(dict(xref='x', yref='paper', x=np.log10(3000), y=1.0, yshift=10, xanchor='center', yanchor='bottom', showarrow=False,
                        text='t = 3000', font=dict(size=11, color=GREY, family=FONT)))
        axis = dict(showline=True, linecolor='#bdbdba', linewidth=1, ticks='outside', tickcolor='#bdbdba', ticklen=4,
                    tickfont=dict(size=12, color=GREY, family=FONT), fixedrange=True, zeroline=False)
        fig.update_xaxes(type='log', range=[0, np.log10(4500)], showgrid=False, tickvals=[1, 10, 100, 1000],
                         ticktext=['1', '10', '100', '1000'], hoverformat=',.0f',
                         title=dict(text='time t', font=dict(size=12.5, color=GREY, family=FONT), standoff=8), **axis)
        fig.update_yaxes(type='log', range=[lo, hi], showgrid=True, gridcolor='#ececea', gridwidth=1,
                         tickvals=tv, ticktext=tl,
                         title=dict(text='temperature', font=dict(size=12.5, color=GREY, family=FONT), standoff=14), **axis)
        fig.add_vline(x=3000, line=dict(color='#b5b5b2', width=1, dash='dot'))
        fig.update_layout(height=400, margin=dict(l=16, r=150, t=40, b=8), plot_bgcolor='white', paper_bgcolor='white',
                          font=dict(family=FONT, size=12, color=INK), annotations=ann, hovermode='x unified',
                          hoverlabel=dict(bgcolor='white', bordercolor='#d0d0cd', font=dict(family=FONT, size=12, color=INK)),
                          xaxis_hoverformat=',.0f')
        return fig


    def ratio_th(r):
        return 10 ** abs(r['y'] - np.log10(r['Tr_th']))


    def th_low(r):
        return np.log10(r['Tr_th']) < r['y']


    # ---------------- header ----------------
    st.markdown('<h1>Frozen spins in a granular gas</h1>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Forecast of rotational cooling from three parameters, compared with direct simulation (DSMC).</div>',
                unsafe_allow_html=True)

    if 'engine_ready' not in ss:
        with st.spinner('Loading models (first start takes 10 to 20 s)'):
            get_engine()
        ss.engine_ready = True

    tab_live, tab_how, tab_res = st.tabs(['Forecast', 'Method', 'Test results'])

    # ======================= LIVE TAB =======================
    with tab_live:
        left, right = st.columns([0.8, 2.2], gap='large')

        with left:
            st.markdown('<div class="sec">Examples</div>', unsafe_allow_html=True)
            bc = st.columns(2)
            for i, (name, sub, a, b, c) in enumerate(PRESETS):
                bc[i % 2].button(name, key=f'pre{i}', help=sub, on_click=set_params, args=(a, b, c), width='stretch')
            st.markdown('<div class="sec" style="margin-top:.8rem">Parameters</div>', unsafe_allow_html=True)
            for k in ('Tt0', 'theta0', 'mu_k'):
                opts = log_grid(*LIM[k], [p[2 + ('Tt0', 'theta0', 'mu_k').index(k)] for p in PRESETS] + [ss.P[k]])
                st.select_slider(LABEL[k], options=opts, key=f's_{k}', format_func=fmt, help=HELP[k], on_change=on_slider, args=(k,))
            with st.expander('Exact values'):
                with st.form('exact', border=False):
                    c1, c2, c3 = st.columns(3)
                    c1.number_input('$T_t(0)$', min_value=0.01, max_value=1e6, key='n_Tt0', format='%.4g')
                    c2.number_input('$\\theta_0$', min_value=1e-4, max_value=10., key='n_theta0', format='%.4g')
                    c3.number_input('$\\mu_k$', min_value=1e-4, max_value=1., key='n_mu_k', format='%.4g')
                    st.form_submit_button('Forecast', on_click=on_exact, width='stretch')

        P = ss.P
        key = (P['Tt0'], P['theta0'], P['mu_k'])
        r = predict(*key)
        ss.setdefault('nseeds', N_SEEDS if (os.cpu_count() or 2) >= 4 else 1)
        d = ss.dsmc.get(key + (ss.nseeds,))

        with right:
            ratio = 10 ** abs(r['y'] - np.log10(r['Tr_th']))
            sv = sev(ratio)
            cards = [card('Frozen fraction <i>f</i>(3000)', f'{100*r["f"]:.2f} %', f'theory: {100*r["f_th"]:.2g} %'),
                     card(f'Temperature {TR}(3000)', sci(r['Tr_ml']), f'theory: {sci(r["Tr_th"])}', th_cls='' if sv == 'ink' else sv),
                     card('Freezing probability', f'{100*r["p"]:.0f} %', '0.1 to 0.9 is borderline', big_cls='org' if r['border'] else ''),
                     card('Compute time', f'{r["t_core"]:.2f} s', f'DSMC: about {DSMC_REF_S:.0f} s per run')]
            st.markdown('<div class="cards">' + ''.join(cards) + '</div>', unsafe_allow_html=True)

            if r['out_of_range']:
                st.markdown(f'<div class="note red"><b>Outside the training range</b> ({", ".join(OOR_NAME.get(k, k) for k in r["out_of_range"])}). '
                            'The model was not trained here; the forecast is an extrapolation and not reliable.</div>', unsafe_allow_html=True)
            if r['border']:
                st.markdown('<div class="note org"><b>Borderline regime:</b> freezing is random for these parameters. A single DSMC run can '
                            f'differ from the forecast by orders of magnitude.</div>', unsafe_allow_html=True)
            elif not r['out_of_range']:
                st.markdown(f'<div class="note">Expected error in this regime ({r["reg"].replace("<=", "≤")}; {r["nreg"]} unseen test runs): '
                            f'<i>f</i> ± {r["eF"]:.2f} percentage points, {TR} within ×{10**r["eT"]:.2f}.</div>', unsafe_allow_html=True)

            # ---------- chart ----------
            hc1, hc2 = st.columns([4, 1], vertical_alignment='center')
            hc1.caption(f'$T_t(0) = {fnum(P["Tt0"])}$, $\\theta_0 = {fnum(P["theta0"])}$, $\\mu_k = {fnum(P["mu_k"])}$')
            show_tt = hc2.checkbox('Show $T_t$', key='show_tt')
            fig = chart(r, d, P, show_tt)
            st.plotly_chart(fig, width='stretch', config=dict(displayModeBar=False, displaylogo=False, scrollZoom=False))

            # ---------- DSMC check ----------
            st.markdown('<div class="sec" style="margin-top:.4rem">Check against direct simulation (DSMC)</div>', unsafe_allow_html=True)
            bcol, rcol = st.columns([1.6, 1], vertical_alignment='center')
            rcol.radio('Simulation runs', [1, N_SEEDS], key='nseeds', horizontal=True, label_visibility='collapsed',
                       format_func=lambda k: '1 run' if k == 1 else f'{k} runs',
                       help='DSMC is random: different seeds give different answers. 3 runs go in parallel on different CPU cores '
                            '(about 12 to 40 s); on a weak laptop choose 1 run.')
            ns = ss.nseeds
            run = bcol.button(f'Run DSMC ({ns} run{"s" if ns > 1 else ""}, N = 20 000)', type='primary', width='stretch')
            if st.query_params.get('selftest') == 'dsmc' and not ss.get('selftest_done'):   # test hook: http://localhost:8501/?selftest=dsmc
                run = ss.selftest_done = True
            box = st.empty()
            if run and d is None:
                import demo_gui as G
                ex, n = get_pool()
                seeds = [G.D.SEED0 + k for k in range(ns)]; rounds = -(-ns // n)
                t0 = time.perf_counter()
                futs = [ex.submit(G.dsmc_worker, (key[0], key[1], key[2], s)) for s in seeds]
                bar = box.progress(0.0, text='DSMC running')
                while not all(f.done() for f in futs):
                    el = time.perf_counter() - t0; done = sum(f.done() for f in futs)
                    bar.progress(min(0.97, el / (DSMC_REF_S * rounds * 1.15)),
                                 text=f'DSMC running: {el:.0f} s, {done} of {ns} runs done. ML answered in {r["t_core"]:.2f} s.')
                    time.sleep(0.25)
                outs = [f.result()[0] for f in futs]; wall = time.perf_counter() - t0
                per_run = float(np.median([f.result()[1] for f in futs]))
                ss.dsmc[key + (ns,)] = d = dict(outs=outs, f=np.array([o[-1, 3] for o in outs]), Tr=np.array([o[-1, 2] for o in outs]),
                                        seeds=seeds, wall=wall, per_run=per_run)
                print(f'DSMC check done: {wall:.1f} s, per run {per_run:.1f} s, f = {d["f"]}, Tr = {d["Tr"]}', flush=True)
                box.empty()
                st.rerun()
            if d is not None:
                yt = np.log10(d['Tr'])
                speed = d['per_run'] / r['t_core']
                c1, c2 = st.columns([1.15, 1], gap='large')
                rows = [(f'DSMC, seed {k + 1}', f'{100*v:.2f}', sci(t), '') for k, (v, t) in enumerate(zip(d['f'], d['Tr']))]
                if len(d['f']) > 1:
                    rows.append(('DSMC, mean', f'{100*d["f"].mean():.2f}', sci(10 ** yt.mean()), 'key'))
                rows += [('ML forecast', f'{100*r["f"]:.2f}', sci(r['Tr_ml']), 'key'),
                         ('Theory alone', f'{100*r["f_th"]:.2g}', sci(r['Tr_th']), 'org')]
                body = ''.join(f'<tr class="{c}"><td class="{c if c == "org" else ""}">{a}</td><td class="{c if c == "org" else ""}">{b}</td>'
                               f'<td class="{c if c == "org" else ""}">{t}</td></tr>' for a, b, t, c in rows)
                c1.markdown(hs(f'<div class="tblwrap"><table class="tbl"><tr><th></th><th><i>f</i>(3000), %</th><th>{TR}(3000)</th></tr>{body}</table></div>'), unsafe_allow_html=True)
                mlr = 10 ** (r['y'] - yt.mean()); thr = 10 ** (np.log10(r['Tr_th']) - yt.mean())
                ref = 'DSMC mean' if len(d['f']) > 1 else 'DSMC'
                c2.markdown(hs(f'<div class="note {sev(mlr).replace("ink", "")}"><b>ML vs {ref}:</b> <i>f</i> differs by {100*abs(r["f"]-d["f"].mean()):.2f} pp; '
                            f'{TR} {xr(mlr)}</div>'
                            f'<div class="note {sev(thr).replace("ink", "")}"><b>Theory vs {ref}:</b> {TR} {xr(thr)}</div>'
                            f'<div class="note"><b>Speed on this computer:</b> DSMC {d["per_run"]:.1f}&nbsp;s per run, theory&nbsp;+&nbsp;ML {r["t_core"]:.2f}&nbsp;s, '
                            f'<b>{speed:,.0f}×&nbsp;faster</b></div>'), unsafe_allow_html=True)
                if d['f'].std() > 0 and (d['f'].min() == 0) != (d['f'].max() == 0):
                    st.markdown('<div class="cap">Some runs froze and some did not: the borderline behaviour.</div>', unsafe_allow_html=True)
            elif not run:
                box.markdown(f'<div class="cap">Takes about {DSMC_REF_S:.0f} to 40 s depending on the computer. The forecast above is already available.</div>',
                             unsafe_allow_html=True)

    # ======================= METHOD =======================
    def img(p, caption=None, width=None):
        f = ROOT / p
        if f.exists():
            st.image(str(f), caption=caption, width=width or 'stretch')


    with tab_how:
        st.markdown('### Physics')
        a, b, c = st.columns(3, gap='large')
        with a:
            img('v4/figs/demo/fig_explain_collision.png', 'Collision: energy loss and exchange of spin.')
        with b:
            img('v4/figs/demo/fig_explain_friction.png', 'Friction depends on sliding speed (Stribeck law).')
        with c:
            img('v4/figs/demo/fig_bimodal.png', 'A group of fast rotators freezes; the theory does not describe it.')
        st.markdown('### Model')
        img('v4/figs/demo/fig_explain_ai.png')
        st.markdown('1. **Theory.** Two-temperature equations for $T_t$ and $T_r$ (about 0.06 s).  \n'
                    '2. **Correction.** Gradient boosting and a small GRU network read the theory curve and correct it.  \n'
                    '3. **Gate.** A classifier estimates $P(\\mathrm{freeze})$ and sets the weight of theory versus ML.  \n'
                    '4. **Flag.** If $0.1 < P(\\mathrm{freeze}) < 0.9$ the outcome is random and the forecast is marked borderline.')
        img('v4/figs/demo/fig_map_compact.png', 'Freezing occurs at weak friction and a hot or fast-spinning start.', width=720)

    # ======================= TEST RESULTS =======================
    with tab_res:
        st.markdown('### Held-out test: 400 parameter sets × 5 seeds = 2000 DSMC runs, not used in training')
        rc = [card('Speed-up over DSMC', '211×', ' '),
              card('Forecasts within ×2', '89 %', 'theory: 46 %', th_cls='org'),
              card(f'Typical {TR} error', '×1.33', 'theory: ×155', th_cls='red'),
              card('Frozen-fraction error', '0.16 pp', 'theory: 4.0 pp', th_cls='org')]
        st.markdown('<div class="cards eq">' + ''.join(rc) + '</div>', unsafe_allow_html=True)
        a, b = st.columns(2, gap='large')
        with a:
            img('v4/figs/demo/fig_hero.png', 'Theory fails; ML follows the simulation.')
        with b:
            img('v4/figs/demo/fig_ladder.png', 'Each step adds accuracy; physics input is essential.')
        a, b = st.columns(2, gap='large')
        with a:
            img('v4/figs/demo/fig_regimes.png', 'ML error compared with the seed-to-seed noise of DSMC.')
        with b:
            img('v4/figs/demo/fig_speed.png', 'Computing time: theory + ML versus DSMC.')

    # warm the DSMC pool in the background of the first page view (so the first click does not pay the import cost)
    if 'pool_warm' not in ss:
        get_pool(); ss.pool_warm = True


if __name__ == '__main__':
    main()
