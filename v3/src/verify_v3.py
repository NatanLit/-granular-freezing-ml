"""Check that the shipped v3 model (v3/models/v3_models.joblib) reproduces the test-4 predictions that were evaluated
(v3/models/v3_test4_reference.npz, written by eval_test4.py from the same bundle) and the metrics in results/test4_metrics.csv.
Usage: python v3/src/verify_v3.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import metrics  # noqa: E402
from eval_test4 import V3  # noqa: E402

m = V3(joblib.load(C.OUT / 'models' / 'v3_models.joblib'))
tm, TR, ft, yt, tg = C.test4(); Tt, Tr, _ = C.theory(tm)
out = m.predict(tm, Tt, Tr); ref = np.load(C.OUT / 'models' / 'v3_test4_reference.npz')
assert (ref['set_id'] == tm.set_id.values).all() and (ref['seed_idx'] == tm.seed_idx.values).all()
for k in ('f', 'y_ml', 'y_stacked', 'p_freeze'):
    d = float(np.abs(out[k] - ref[k]).max()); print(f'{k:10s} max |diff| {d:.2e}'); assert d < 1e-5, k
mm = metrics(ft, out['f'], yt, out['y_stacked']); row = pd.read_csv(C.RES / 'test4_metrics.csv').set_index('model').loc['stacked']
print(f"stacked: f {mm['f_mae_pp']:.4f} pp (table {row.f_mae_pp:.4f}), T_r {mm['Tr_mae_dex']:.4f} dex (table {row.Tr_mae_dex:.4f})")
assert abs(mm['Tr_mae_dex'] - row.Tr_mae_dex) < 1e-6 and abs(mm['f_mae_pp'] - row.f_mae_pp) < 1e-6
print('OK: the shipped model is the evaluated one')
