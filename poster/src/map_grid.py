"""v4 model inference on a (Tt0, mu_k) grid for two theta0 slices -> poster/data/map_grid.npz (resumable). Inference only."""
import os,sys
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'1')
from pathlib import Path
import numpy as np, pandas as pd, joblib
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'v4/src')); sys.path.insert(0,str(ROOT/'v2/src'))
import common as C, fast_theory
from gen_dataset import FIXED, touts
from eval_test5 import V4
n=int(sys.argv[1]) if len(sys.argv)>1 else 36; out=Path(ROOT/'poster/data/map_grid.npz')
if out.exists() and n>=36 and len(sys.argv)<3: print('exists'); sys.exit()
TH=(0.03,0.1,0.5); Tt=np.logspace(0,4,n); mk=np.logspace(np.log10(.003),np.log10(.03),n); g=touts()
m=V4(joblib.load(C.OUT/'models'/'v4_models.joblib')); F=np.zeros((3,n,n)); P=np.zeros((3,n,n))
for a,th in enumerate(TH):
    rows=[];lt=[];lr=[]
    for i,T in enumerate(Tt):
        for j,k in enumerate(mk):
            A,B,_=fast_theory.cool(T,th,k,g,FIXED); lt.append(A); lr.append(B); rows.append((T,th,k))
    meta=pd.DataFrame(rows,columns=['Tt0','theta0','mu_k']); o=m.predict(meta,np.array(lt),np.array(lr))
    F[a]=o['f'].reshape(n,n); P[a]=o['p_freeze'].reshape(n,n); print('slice',th,flush=True)
if len(sys.argv)<3: np.savez(out,Tt=Tt,mk=mk,F=F,P=P,TH=TH)
print(F.max(),P.min(),P.max())
