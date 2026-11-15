"""Model zoo and metrics. Scalers live inside the pipelines (fit on train fold only)."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

# feature sets compared (see data.features). M0 = params; M1-T = last_T; M1 = last; M2 = hist
KINDS = ('params', 'last_T', 'last', 'hist', 'last_T+params', 'last+params', 'hist+params')
MODELS = ('ridge', 'gbr')


def _clip01(p):
    return np.clip(p, 0., 1.)


class Clipped:
    """Wrap a regressor so that f predictions stay in [0, 1]."""
    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        self.m.fit(X, y); return self

    def predict(self, X):
        return _clip01(self.m.predict(X))


def make_model(name, target, seed=0):
    if name == 'ridge':
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    elif name == 'gbr':
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=20, l2_regularization=1e-3, random_state=seed)
    else:
        raise ValueError(name)
    return Clipped(m) if target == 'f' else m


def metrics(f_true, f_pred, y_true, y_pred):
    """f in fraction -> errors in percentage points; y = log10 T_r(3000) -> errors in dex."""
    df = 100 * (f_pred - f_true); dy = y_pred - y_true
    return dict(f_mae_pp=float(np.abs(df).mean()), f_rmse_pp=float(np.sqrt((df ** 2).mean())),
                Tr_mae_dex=float(np.abs(dy).mean()), Tr_rmse_dex=float(np.sqrt((dy ** 2).mean())),
                Tr_medrel=float(np.median(np.abs(10 ** dy - 1))), Tr_within2=float((np.abs(dy) < np.log10(2)).mean()))
