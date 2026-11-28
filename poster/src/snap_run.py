"""State snapshots of freezing DSMC runs (spin vectors at several times). One file per (regime, seed, time). Resumable.
usage: python snap_run.py REGIME [--N 20000] [--tmax 3000] [--seeds 3] [--out poster/data/snap]"""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'1')
import sys, argparse
from pathlib import Path
import numpy as np
from multiprocessing import Pool
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'physica_a.submission'))
from dsmc2 import dsmc
from theory import Model
REG={'D':(1e4,0.1,0.01),'B':(100.,1.0,0.01),'F':(100.,0.1,0.003),'A':(100.,0.1,0.01)}
TS=(1.,30.,300.,3000.)
def job(a):
    reg,seed,t,N,tmax,out=a
    Tt0,th,mk=REG[reg]; fn=Path(out)/f'{reg}_s{seed}_t{t:g}_N{N}.npz'
    if fn.exists(): return fn.name
    M=Model(e=0.98,b0=0,q=0.4,mu_k=mk,mu_s=0.12,vS=1.,p=2)
    o,v,w=dsmc(M,Tt0,th*Tt0,t,N=N,seed=800_000_000+seed,touts=np.array([0,t]),return_state=True)
    tmp=Path(out)/(fn.stem+'.tmp.npz')
    np.savez(tmp,w=w.astype(np.float32),row=o[-1],t=o[-1,0]); os.replace(tmp,fn); return fn.name
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('reg'); ap.add_argument('--N',type=int,default=20000)
    ap.add_argument('--tmax',type=float,default=3000); ap.add_argument('--seeds',type=int,default=3)
    ap.add_argument('--out',default=str(ROOT/'poster/data/snap')); ap.add_argument('--procs',type=int,default=6)
    a=ap.parse_args(); Path(a.out).mkdir(parents=True,exist_ok=True)
    jobs=[(a.reg,s,t,a.N,a.tmax,a.out) for s in range(a.seeds) for t in TS if t<=a.tmax]
    with Pool(min(a.procs,len(jobs))) as p:
        for r in p.imap_unordered(job,jobs): print(r,flush=True)
