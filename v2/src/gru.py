"""Small GRU on the observed fragment (stage 6). Same split and folds as the simple models.
Input sequence: output times 0..t_obs, per step (lTt, lTr, f, lK, log10 t); static input: log10 (Tt0, theta0, mu_k).
task='scalar': heads f(3000) (sigmoid, BCE on the fraction) and log10 T_r(3000) (MSE).
task='curve' : future log10 T_t(t), log10 T_r(t) at all output times t_obs < t <= 3000 (MSE).
Early stopping on 10% of the TRAIN sets (grouped); test sets are never seen during training/selection.

Usage: python src/gru.py cv   [--tobs 1,3,10,30] [--workers 14]   -> results/cv_gru.csv
       python src/gru.py test [--tobs 10]                          -> results/metrics_gru.csv, results/test_predictions_gru.csv, models/gru.pt
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from models import metrics  # noqa: E402

RES = data.OUT / 'results'
H, EPOCHS, BATCH, LR, PATIENCE = 32, 120, 256, 3e-3, 15


def seq_inputs(meta, R, t_obs):
    """(n, L, 5) sequence up to t_obs (inclusive, no future data) and (n, 3) static params."""
    grid = data.tgrid(R); i = data.idx_at(grid, t_obs)
    O = data.observables(R[:, :i + 1])
    lt = np.log10(R[:, :i + 1, 0] + 1e-2)[..., None]
    S = np.concatenate([O, lt], axis=-1)
    P = np.column_stack([np.log10(meta.Tt0.values), np.log10(meta.theta0.values), np.log10(meta.mu_k.values)])
    return S.astype(np.float32), P.astype(np.float32), i


def curve_targets(R, i):
    """future log10 T_t, log10 T_r at output indices > i."""
    return np.concatenate([np.log10(R[:, i + 1:, 1]), np.log10(R[:, i + 1:, 2])], axis=1).astype(np.float32)


class Net(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.gru = nn.GRU(5, H, batch_first=True)
        self.head = nn.Sequential(nn.Linear(H + 3, 64), nn.GELU(), nn.Linear(64, n_out))

    def forward(self, s, p):
        _, h = self.gru(s)
        return self.head(torch.cat([h[-1], p], dim=1))


class GRUModel:
    def __init__(self, task, seed=0):
        self.task, self.seed = task, seed

    def _norm(self, S, P):
        return (S - self.ms) / self.ss, (P - self.mp) / self.sp

    def fit(self, S, P, Y, groups):
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        self.ms, self.ss = S.reshape(-1, S.shape[-1]).mean(0), S.reshape(-1, S.shape[-1]).std(0) + 1e-6
        self.mp, self.sp = P.mean(0), P.std(0) + 1e-6
        if self.task == 'scalar':
            f, y = Y
            self.my, self.sy = y.mean(), y.std() + 1e-6
            T = np.column_stack([f, (y - self.my) / self.sy]).astype(np.float32)
        else:
            self.my, self.sy = Y.mean(0), Y.std(0) + 1e-6
            T = ((Y - self.my) / self.sy).astype(np.float32)
        ug = np.unique(groups); va_g = rng.choice(ug, max(1, len(ug) // 10), replace=False)
        va = np.isin(groups, va_g); tr = ~va
        Sn, Pn = self._norm(S, P)
        St, Pt, Tt = map(torch.from_numpy, (Sn[tr], Pn[tr], T[tr])); Sv, Pv, Tv = map(torch.from_numpy, (Sn[va], Pn[va], T[va]))
        self.net = Net(2 if self.task == 'scalar' else T.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=LR, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        best, best_state, bad = np.inf, None, 0
        for ep in range(EPOCHS):
            self.net.train(); perm = torch.randperm(len(St))
            for b in range(0, len(St), BATCH):
                idx = perm[b:b + BATCH]
                loss = self._loss(self.net(St[idx], Pt[idx]), Tt[idx])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step()
            sched.step()
            self.net.eval()
            with torch.no_grad():
                v = float(self._loss(self.net(Sv, Pv), Tv))
            if v < best - 1e-5:
                best, bad = v, 0; best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        self.net.load_state_dict(best_state); self.epochs = ep + 1
        return self

    def _loss(self, out, T):
        if self.task == 'scalar':
            return nn.functional.binary_cross_entropy_with_logits(out[:, 0], T[:, 0]) + nn.functional.mse_loss(out[:, 1], T[:, 1])
        return nn.functional.mse_loss(out, T)

    def predict(self, S, P):
        Sn, Pn = self._norm(S, P); self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(Sn), torch.from_numpy(Pn)).numpy()
        if self.task == 'scalar':
            return 1 / (1 + np.exp(-out[:, 0])), out[:, 1] * self.sy + self.my
        return out * self.sy + self.my


def curve_metrics(Yt, Yp):
    L = Yt.shape[1] // 2
    return dict(Tt_curve_mae_dex=float(np.abs(Yp[:, :L] - Yt[:, :L]).mean()), Tr_curve_mae_dex=float(np.abs(Yp[:, L:] - Yt[:, L:]).mean()),
                Tr3000_from_curve_mae_dex=float(np.abs(Yp[:, -1] - Yt[:, -1]).mean()))


def cv_job(task, to, r, k, S, P, Y, groups, tr, va):
    torch.set_num_threads(1)
    t0 = time.time()
    if task == 'scalar':
        f, y = Y
        m = GRUModel('scalar', seed=100 * r + k).fit(S[tr], P[tr], (f[tr], y[tr]), groups[tr])
        pf, py = m.predict(S[va], P[va]); met = metrics(f[va], pf, y[va], py)
        d = RES / 'oof_gru'; d.mkdir(parents=True, exist_ok=True)  # v2: out-of-fold predictions for CV ensembles
        np.savez(d / f'tobs{to:g}_r{r}_k{k}.npz', va=va, f=pf, y=py)
    else:
        m = GRUModel('curve', seed=100 * r + k).fit(S[tr], P[tr], Y[tr], groups[tr])
        met = curve_metrics(Y[va], m.predict(S[va], P[va]))
    return dict(task=task, t_obs=to, kind='gru', model='gru', repeat=r, fold=k, epochs=m.epochs, fit_s=time.time() - t0, **met)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['cv', 'test'])
    ap.add_argument('--tobs', default=None); ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--repeats', type=int, default=3); ap.add_argument('--folds', type=int, default=5)
    a = ap.parse_args()
    meta, R = data.load(); sp = data.make_split(meta); f_all, y_all = data.targets(meta)
    tobs = [float(s) for s in (a.tobs or ('1,3,10,30' if a.mode == 'cv' else '10')).split(',')]
    trv = np.where(meta.set_id.isin(sp['trainval_sets']))[0]; te = np.where(meta.set_id.isin(sp['test_sets']))[0]
    assert not set(meta.set_id.iloc[trv]) & set(meta.set_id.iloc[te])
    if a.mode == 'cv':
        from joblib import Parallel, delayed
        M, Rt = meta.iloc[trv].reset_index(drop=True), R[trv]; f, y = f_all[trv], y_all[trv]; groups = M.set_id.values
        jobs = []
        for to in tobs:
            S, P, i = seq_inputs(M, Rt, to)
            for r, k, tr, va in data.group_folds(groups, a.folds, a.repeats):
                jobs.append(delayed(cv_job)('scalar', to, r, k, S, P, (f, y), groups, tr, va))
                if to == 10.:
                    jobs.append(delayed(cv_job)('curve', to, r, k, S, P, curve_targets(Rt, i), groups, tr, va))
        print(f'{len(jobs)} GRU fits on {len(M)} train/val runs', flush=True); t0 = time.time()
        rows = Parallel(n_jobs=a.workers)(jobs)
        df = pd.DataFrame(rows); RES.mkdir(exist_ok=True); df.to_csv(RES / 'cv_gru.csv', index=False)
        print(f'done in {time.time()-t0:.0f}s', flush=True)
        print(df.groupby(['task', 't_obs']).mean(numeric_only=True).drop(columns=['repeat', 'fold']).round(3).to_string(), flush=True)
    else:
        torch.set_num_threads(4)
        rows, preds = [], []
        for to in tobs:
            S, P, i = seq_inputs(meta, R, to)
            for seed in (0, 1, 2):
                t0 = time.time()
                m = GRUModel('scalar', seed).fit(S[trv], P[trv], (f_all[trv], y_all[trv]), meta.set_id.values[trv])
                t1 = time.perf_counter(); pf, py = m.predict(S[te], P[te]); inf = (time.perf_counter() - t1) / len(te)
                rows.append(dict(task='scalar', t_obs=to, seed=seed, infer_s_per_run=inf, fit_s=time.time() - t0, **metrics(f_all[te], pf, y_all[te], py)))
                preds.append(pd.DataFrame(dict(set_id=meta.set_id.values[te], seed_idx=meta.seed_idx.values[te], t_obs=to, seed=seed,
                                               f_true=f_all[te], f_pred=pf, y_true=y_all[te], y_pred=py)))
                if seed == 0 and to == 10.:
                    (data.OUT / 'models').mkdir(exist_ok=True)
                    torch.save(dict(state=m.net.state_dict(), norm=dict(ms=m.ms, ss=m.ss, mp=m.mp, sp=m.sp, my=m.my, sy=m.sy), t_obs=to, H=H),
                               data.OUT / 'models' / 'gru.pt')
            print(f't_obs={to:g} done', flush=True)
        df = pd.DataFrame(rows); df.to_csv(RES / 'metrics_gru.csv', index=False)
        pd.concat(preds).to_csv(RES / 'test_predictions_gru.csv', index=False)
        print(df.groupby('t_obs')[['f_mae_pp', 'Tr_mae_dex', 'Tr_within2']].agg(['mean', 'std']).round(3).to_string())


if __name__ == '__main__':
    main()
