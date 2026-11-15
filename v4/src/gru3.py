"""v4: hyper-parameters are constructor arguments (defaults = v3). v3 GRU = v2/v1 GRU (same architecture, training, early stopping on 10% of TRAIN sets, same hyper-parameters)
generalised to any sequence width and any number of static inputs (v2 had 5 and 3 fixed).
Used for: fragment sequences + static (params [+ theory]); and the theory curve as a sequence (no DSMC)."""
import numpy as np
import torch
from torch import nn

H, EPOCHS, BATCH, LR, PATIENCE = 32, 120, 256, 3e-3, 15


class Net(nn.Module):
    def __init__(self, n_in, n_p, n_out=2, h=H, layers=1, head=64):
        super().__init__()
        self.gru = nn.GRU(n_in, h, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + n_p, head), nn.GELU(), nn.Linear(head, n_out))

    def forward(self, s, p):
        _, h = self.gru(s)
        return self.head(torch.cat([h[-1], p], dim=1))


class GRU:
    """f(3000) (sigmoid, BCE on the fraction) and log10 T_r(3000) (MSE on standardised target)."""
    def __init__(self, seed=0, h=H, layers=1, head=64, lr=LR, epochs=EPOCHS, batch=BATCH, wd=1e-5):
        self.seed, self.h, self.layers, self.head, self.lr, self.epochs, self.batch, self.wd = seed, h, layers, head, lr, epochs, batch, wd

    def _norm(self, S, P):
        return ((S - self.ms) / self.ss).astype(np.float32), ((P - self.mp) / self.sp).astype(np.float32)

    @staticmethod
    def _loss(out, T):
        return nn.functional.binary_cross_entropy_with_logits(out[:, 0], T[:, 0]) + nn.functional.mse_loss(out[:, 1], T[:, 1])

    def fit(self, S, P, f, y, groups):
        torch.set_num_threads(1); torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        self.ms, self.ss = S.reshape(-1, S.shape[-1]).mean(0), S.reshape(-1, S.shape[-1]).std(0) + 1e-6
        self.mp, self.sp = P.mean(0), P.std(0) + 1e-6
        self.my, self.sy = y.mean(), y.std() + 1e-6
        T = np.column_stack([f, (y - self.my) / self.sy]).astype(np.float32)
        ug = np.unique(groups); va_g = rng.choice(ug, max(1, len(ug) // 10), replace=False)
        va = np.isin(groups, va_g); tr = ~va
        Sn, Pn = self._norm(S, P)
        St, Pt, Tt = map(torch.from_numpy, (Sn[tr], Pn[tr], T[tr])); Sv, Pv, Tv = map(torch.from_numpy, (Sn[va], Pn[va], T[va]))
        self.net = Net(S.shape[-1], P.shape[1], h=self.h, layers=self.layers, head=self.head)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.net.train(); perm = torch.randperm(len(St))
            for b in range(0, len(St), self.batch):
                idx = perm[b:b + self.batch]
                loss = self._loss(self.net(St[idx], Pt[idx]), Tt[idx])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step()
            sched.step(); self.net.eval()
            with torch.no_grad():
                v = float(self._loss(self.net(Sv, Pv), Tv))
            if v < best - 1e-5:
                best, bad = v, 0; best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        self.net.load_state_dict(best_state); self.epochs_run = ep + 1
        return self

    def predict(self, S, P):
        Sn, Pn = self._norm(S, P); self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(Sn), torch.from_numpy(Pn)).numpy()
        return 1 / (1 + np.exp(-out[:, 0])), out[:, 1] * self.sy + self.my


def frag_seq(R, t_obs):
    """(n, L, 5) fragment sequence up to t_obs inclusive: lTt, lTr, f, lK, log10 t (as v2 gru.seq_inputs)."""
    import data
    i = data.idx_at(data.tgrid(R), t_obs)
    O = data.observables(R[:, :i + 1]); lt = np.log10(R[:, :i + 1, 0] + 1e-2)[..., None]
    return np.concatenate([O, lt], axis=-1).astype(np.float32)


def theory_seq(Tt, Tr, every=2):
    """theory curve as a sequence over the whole grid (no DSMC): lTt, lTr, Maxwell-tail f, log10 t."""
    from gen_dataset import touts
    from theory_baseline import f_maxwell
    g = touts()[::every]; Tt, Tr = Tt[:, ::every], Tr[:, ::every]
    lt = np.broadcast_to(np.log10(g + 1e-2), Tt.shape)
    return np.stack([Tt, Tr, f_maxwell(10 ** Tr), lt], axis=-1).astype(np.float32)
