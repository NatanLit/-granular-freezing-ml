"""v2 final models: trained on ALL 2007 train/val sets with exactly the settings evaluated on the fresh test
(eval_test2.py), saved to v2/models/v2_models.joblib. Three ready-to-use predictors:
  no_dsmc : parameters + two-temperature theory features (boosting)          cost: theory ODE only (~1.6 s)
  gru_t1  : GRU on the DSMC fragment t <= 1                                   cost: fragment to t=1
  ens_t10 : mean of GRU and boosting(hist + params + theory) on fragment t<=10 cost: fragment to t=10 + ODE
Each = mean over model seeds 0,1,2 (as in the evaluation).

Usage: python v2/src/final_models.py train            -> v2/models/v2_models.joblib
       python v2/src/final_models.py verify           -> re-predicts the fresh test runs and checks they equal
                                                         results/test2_predictions.csv (same models as evaluated; no tuning)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse, platform
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, torch, sklearn
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, gru, exp  # noqa: E402

MODEL_FILE = data.OUT / 'models' / 'v2_models.joblib'
SEEDS = (0, 1, 2)


# ---------------------------------------------------------------- theory trajectory for arbitrary parameters
def theory_curve(Tt0, theta0, mu_k):
    """log10 T_t, log10 T_r of the two-temperature theory on the dataset output grid (parameters only)."""
    import gen_dataset as g
    M = g.Model(mu_k=mu_k, **g.FIXED); grid = g.touts()
    t0 = time.perf_counter(); _, yv = M.cool(Tt0, theta0 * Tt0, grid[-1], teval=grid)
    return np.log10(np.maximum(yv[0], 1e-300)), np.log10(np.maximum(yv[1], 1e-300)), time.perf_counter() - t0


# ---------------------------------------------------------------- feature builders (rows = runs)
def X_no_dsmc(meta, Tt, Tr):
    Xp = np.column_stack([np.log10(meta.Tt0.values), np.log10(meta.theta0.values), np.log10(meta.mu_k.values)])  # = data 'params'
    return np.column_stack([Xp, exp.theory_cols(Tt, Tr, None, 1., False)])


def X_hist_th(meta, R, Tt, Tr, t_obs):
    X, _ = data.features(meta, R, t_obs, 'hist+params')
    return np.column_stack([X, exp.theory_cols(Tt, Tr, R, t_obs)])


# ---------------------------------------------------------------- GRU (de)serialisation
def gru_pack(m):
    return dict(state={k: v.clone() for k, v in m.net.state_dict().items()}, norm=dict(ms=m.ms, ss=m.ss, mp=m.mp, sp=m.sp, my=m.my, sy=m.sy))


def gru_unpack(d):
    m = gru.GRUModel('scalar'); m.net = gru.Net(2); m.net.load_state_dict(d['state'])
    for k, v in d['norm'].items():
        setattr(m, k, v)
    return m


def _fit_gbr(X, f, y, cfg, s):
    return exp.FModel(cfg['f_variant'], s, **cfg['f_hp']).fit(X, f), exp.gbr(s, cfg['Tr_loss'], **cfg['Tr_hp']).fit(X, y)


def _fit_gru(S, P, f, y, groups, s):
    torch.set_num_threads(1)
    return gru_pack(gru.GRUModel('scalar', s).fit(S, P, (f, y), groups))


# ---------------------------------------------------------------- predictor
class V2:
    def __init__(self, bundle):
        self.b = bundle

    @classmethod
    def load(cls, path=MODEL_FILE):
        return cls(joblib.load(path))

    def _gbr(self, key, X):
        ms = self.b[key]
        return np.mean([mf.predict(X) for mf, _ in ms], 0), np.mean([mt.predict(X) for _, mt in ms], 0)

    def _gru(self, key, meta, R, t_obs):
        S, P, _ = gru.seq_inputs(meta, R, t_obs); out = [gru_unpack(d).predict(S, P) for d in self.b[key]]
        return np.mean([o[0] for o in out], 0), np.mean([o[1] for o in out], 0)

    def no_dsmc(self, meta, Tt, Tr):
        """-> f(3000) in [0,1], log10 T_r(3000)"""
        return self._gbr('no_dsmc', X_no_dsmc(meta, Tt, Tr))

    def gru_t1(self, meta, R):
        return self._gru('gru_t1', meta, R, 1.)

    def ens_t10(self, meta, R, Tt, Tr):
        g = self._gru('gru_t10', meta, R, 10.); b = self._gbr('hist_th_t10', X_hist_th(meta, R, Tt, Tr, 10.))
        return (g[0] + b[0]) / 2, (g[1] + b[1]) / 2


def train(workers):
    meta, R, f, y, groups = exp.train_data(); cfg = exp.best_config()
    z = np.load(data.OUT / 'data' / 'theory_t0.npz'); row = dict(zip(z['set_id'].tolist(), range(len(z['set_id']))))
    ix = np.array([row[s] for s in meta.set_id.values]); Tt, Tr = z['lTt'][ix], z['lTr'][ix]
    t0 = time.time()
    gb = Parallel(n_jobs=workers)(delayed(_fit_gbr)(X, f, y, cfg, s) for X in (X_no_dsmc(meta, Tt, Tr), X_hist_th(meta, R, Tt, Tr, 10.)) for s in SEEDS)
    S1, P1, _ = gru.seq_inputs(meta, R, 1.); S10, P10, _ = gru.seq_inputs(meta, R, 10.)
    gr = Parallel(n_jobs=workers)(delayed(_fit_gru)(S, P, f, y, groups, s) for S, P in ((S1, P1), (S10, P10)) for s in SEEDS)
    bundle = dict(no_dsmc=gb[:3], hist_th_t10=gb[3:], gru_t1=gr[:3], gru_t10=gr[3:], config=cfg,
                  trained_on=f'{meta.set_id.nunique()} parameter sets, {len(meta)} runs (all v2 train/val)',
                  targets='f(3000) in [0,1]; log10 T_r(3000) (value at t=3000, not a limit)',
                  fixed=dict(e=0.98, b0=0, q=0.4, mu_s=0.12, vS=1, p=2, N=20000),
                  versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, torch=torch.__version__))
    MODEL_FILE.parent.mkdir(exist_ok=True); joblib.dump(bundle, MODEL_FILE)
    print(f'trained in {time.time()-t0:.0f}s -> {MODEL_FILE}', flush=True)


def verify():
    """Saved models must reproduce the evaluated test predictions (proves the shipped model is the evaluated one)."""
    m = V2.load(); tm, TR = data.load(run_dir=data.TEST2_DIR, cache=data.OUT / 'data' / 'test2_cache.npz')
    z = np.load(data.OUT / 'data' / 'theory_t0.npz'); row = dict(zip(z['set_id'].tolist(), range(len(z['set_id']))))
    ix = np.array([row[s] for s in tm.set_id.values]); Tt, Tr = z['lTt'][ix], z['lTr'][ix]
    P = pd.read_csv(data.OUT / 'results' / 'test2_predictions.csv')
    for name, to, (pf, py) in (('params_th', 0., m.no_dsmc(tm, Tt, Tr)), ('gru', 1., m.gru_t1(tm, TR)), ('ens', 10., m.ens_t10(tm, TR, Tt, Tr))):
        q = P[(P.model == name) & (P.t_obs == to)]
        assert (q.set_id.values == tm.set_id.values).all()
        df_, dy_ = np.abs(q.f_pred.values - pf).max(), np.abs(q.y_pred.values - py).max()
        print(f'{name:10s} t_obs={to:g}: max |f diff| {df_:.2e}, max |log Tr diff| {dy_:.2e}')
        assert df_ < 1e-5 and dy_ < 1e-5, 'saved models do not reproduce the evaluated predictions'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['train', 'verify']); ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    train(a.workers) if a.mode == 'train' else verify()
