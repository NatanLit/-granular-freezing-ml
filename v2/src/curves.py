"""Forecast of the future curves log10 T_t(t), log10 T_r(t) for t_obs < t <= 3000 (stage 6), t_obs = 10.
Simple models: features hist+params -> PCA of the standardized future curves -> one model per component (ridge or gbr).
Baseline: two-temperature theory restarted from the DSMC state at t_obs (test runs only; no training needed).
GRU curve model: src/gru.py (task='curve').
Usage: python src/curves.py cv    -> results/cv_curves.csv
       python src/curves.py test  -> results/metrics_curves.csv, results/curves_test_examples.npz"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
import gru  # noqa: E402

RES = data.OUT / 'results'
TOBS, NPC, KIND = 10., 12, 'hist+params'


class PCACurve:
    def __init__(self, base, seed=0):
        self.base, self.seed = base, seed

    def fit(self, X, Y):
        self.my, self.sy = Y.mean(0), Y.std(0) + 1e-6
        self.pca = PCA(NPC, random_state=0).fit((Y - self.my) / self.sy)
        Z = self.pca.transform((Y - self.my) / self.sy)
        mk = (lambda: make_pipeline(StandardScaler(), Ridge(1.0))) if self.base == 'ridge' else \
             (lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=20, random_state=self.seed))
        self.ms = [mk().fit(X, Z[:, c]) for c in range(NPC)]
        return self

    def predict(self, X):
        Z = np.column_stack([m.predict(X) for m in self.ms])
        return self.pca.inverse_transform(Z) * self.sy + self.my


def theory_job(args):
    from gen_dataset import FIXED
    from theory import Model
    mu_k, Tt, Tr, dts = args
    M = Model(mu_k=mu_k, **FIXED)
    t, y = M.cool(Tt, Tr, dts[-1], teval=dts)
    return np.concatenate([np.log10(np.maximum(y[0], 1e-300)), np.log10(np.maximum(y[1], 1e-300))])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['cv', 'test'])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2)); a = ap.parse_args()
    meta, R = data.load(); sp = data.make_split(meta); grid = data.tgrid(R); i = data.idx_at(grid, TOBS)
    X, _ = data.features(meta, R, TOBS, KIND); Y = gru.curve_targets(R, i)
    trv = np.where(meta.set_id.isin(sp['trainval_sets']))[0]; te = np.where(meta.set_id.isin(sp['test_sets']))[0]
    if a.mode == 'cv':
        from joblib import Parallel, delayed
        groups = meta.set_id.values[trv]

        def job(base, r, k, tr, va):
            m = PCACurve(base, 100 * r + k).fit(X[trv][tr], Y[trv][tr])
            return dict(task='curve', t_obs=TOBS, kind=KIND, model=base, repeat=r, fold=k, **gru.curve_metrics(Y[trv][va], m.predict(X[trv][va])))
        rows = Parallel(n_jobs=a.workers)(delayed(job)(b, r, k, tr, va) for b in ('ridge', 'gbr') for r, k, tr, va in data.group_folds(groups, 5, 3))
        df = pd.DataFrame(rows); df.to_csv(RES / 'cv_curves.csv', index=False)
        print(df.groupby('model').mean(numeric_only=True).drop(columns=['repeat', 'fold']).round(4).to_string())
    else:
        import torch; torch.set_num_threads(8)
        rows = []; P = {}
        for base in ('ridge', 'gbr'):
            m = PCACurve(base).fit(X[trv], Y[trv]); P[base] = m.predict(X[te])
            rows.append(dict(model=base, **gru.curve_metrics(Y[te], P[base])))
        S, Pp, _ = gru.seq_inputs(meta, R, TOBS)
        g = gru.GRUModel('curve', 0).fit(S[trv], Pp[trv], Y[trv], meta.set_id.values[trv]); P['gru'] = g.predict(S[te], Pp[te])
        rows.append(dict(model='gru', **gru.curve_metrics(Y[te], P['gru'])))
        t0 = time.time()
        jobs = [(meta.mu_k.iloc[r], R[r, i, 1], R[r, i, 2], R[r, i + 1:, 0] - R[r, i, 0]) for r in te]
        with Pool(a.workers) as pool:
            P['theory_restart'] = np.array(pool.map(theory_job, jobs, chunksize=8))
        rows.append(dict(model='theory_restart', **gru.curve_metrics(Y[te], P['theory_restart'])))
        print(f'theory curves: {time.time()-t0:.0f}s', flush=True)
        froz = meta.f3000.values[te] > 0
        for row in rows:
            p = P[row['model']]; L = Y.shape[1] // 2
            row['Tr_curve_mae_dex_frozen'] = float(np.abs(p[froz, L:] - Y[te][froz, L:]).mean())
            row['Tr_curve_mae_dex_nofreeze'] = float(np.abs(p[~froz, L:] - Y[te][~froz, L:]).mean())
        df = pd.DataFrame(rows); df.to_csv(RES / 'metrics_curves.csv', index=False)
        np.savez(RES / 'curves_test_examples.npz', t=grid[i + 1:], run=te, set_id=meta.set_id.values[te], Y=Y[te],
                 obs_t=R[te][:, 1:i + 1, 0], obs_Tt=R[te][:, 1:i + 1, 1], obs_Tr=R[te][:, 1:i + 1, 2], **{f'P_{k}': v for k, v in P.items()})
        print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
