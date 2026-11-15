"""Model comparison by repeated grouped CV on the train/val sets only (final test untouched).
Usage: python src/cv.py [--tobs 1,3,10,30] [--folds 5 --repeats 3] [--max-sets N]  -> results/cv_metrics.csv
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from models import make_model, KINDS, MODELS, metrics  # noqa: E402


def one_fold(X, f, y, groups, tr, va, model, seed):
    out = {}
    for tgt, Y in (('f', f), ('Tr', y)):
        m = make_model(model, tgt, seed).fit(X[tr], Y[tr])
        p = m.predict(X[va])
        out[tgt] = p
    return metrics(f[va], out['f'], y[va], out['Tr'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tobs', default=','.join(f'{t:g}' for t in data.TOBS))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--max-sets', type=int, default=0, help='debug: use only the first N train/val sets')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument('--out', default=str(data.OUT / 'results' / 'cv_metrics.csv'))
    a = ap.parse_args()
    meta, R = data.load(); sp = data.make_split(meta)
    tv_sets = sp['trainval_sets'][:a.max_sets] if a.max_sets else sp['trainval_sets']
    sel = meta.set_id.isin(tv_sets).values
    assert not set(meta.set_id[sel]) & set(sp['test_sets'])
    meta, R = meta[sel].reset_index(drop=True), R[sel]
    f, y = data.targets(meta); groups = meta.set_id.values
    print(f'train/val: {len(meta)} runs, {len(np.unique(groups))} sets', flush=True)
    tasks = []
    for to in [float(s) for s in a.tobs.split(',')]:
        for kind in KINDS:
            X, names = data.features(meta, R, to, kind)
            for model in MODELS:
                for r, k, tr, va in data.group_folds(groups, a.folds, a.repeats):
                    tasks.append((dict(t_obs=to, kind=kind, model=model, repeat=r, fold=k), X, tr, va, 100 * r + k))
    print(f'{len(tasks)} fits x 2 targets', flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.workers, verbose=0)(
        delayed(one_fold)(X, f, y, groups, tr, va, info['model'], seed) for info, X, tr, va, seed in tasks)
    rows = [{**info, **m} for (info, *_), m in zip(tasks, res)]
    df = pd.DataFrame(rows); Path(a.out).parent.mkdir(exist_ok=True); df.to_csv(a.out, index=False)
    s = df.groupby(['t_obs', 'kind', 'model'])[['f_mae_pp', 'Tr_mae_dex']].agg(['mean', 'std'])
    print(f'done in {time.time()-t0:.0f}s; wrote {a.out}', flush=True)
    print(s.round(3).to_string(), flush=True)
