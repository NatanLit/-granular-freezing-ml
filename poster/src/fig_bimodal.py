"""Spin-speed distribution at t=30,300,3000 in a freezing regime (default run B), DSMC vs Maxwellian of two-temperature theory.
usage: python fig_bimodal.py [B|F]   (needs poster/data/snap from snap_run.py)"""
import sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'physica_a.submission')); sys.path.insert(0,str(Path(__file__).parent))
from theory import Model
from snap_run import REG
reg=sys.argv[1] if len(sys.argv)>1 else 'D'; Tt0,th,mk=REG[reg]
M=Model(e=0.98,b0=0,q=0.4,mu_k=mk,mu_s=0.12,vS=1.,p=2); I=M.q/4
TS=(30.,300.,3000.)
plt.rcParams.update({'font.size':15,'axes.labelsize':18,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':14})
fig,axs=plt.subplots(1,3,figsize=(15,5.4),sharey=True)
tt,yy=M.cool(Tt0,th*Tt0,3000.,teval=np.array(TS))
bins=np.logspace(-4.2,2.3,90); ctr=np.sqrt(bins[1:]*bins[:-1]); dl=np.diff(np.log(bins)); wd=np.diff(bins)
rng=np.random.default_rng(1); info=[]
for k,(ax,t) in enumerate(zip(axs,TS)):
    x=np.concatenate([0.5*np.linalg.norm(np.load(ROOT/f'poster/data/snap/{reg}_s{s}_t{t:g}_N20000.npz')['w'].astype(float),axis=1) for s in range(3)])
    Tr_d=np.mean([float(np.load(ROOT/f'poster/data/snap/{reg}_s{s}_t{t:g}_N20000.npz')['row'][2]) for s in range(3)]); f=(x>1).mean(); h=np.histogram(x,bins)[0]/len(x)/dl
    lo=ctr<=1
    ax.bar(ctr[lo],h[lo],width=wd[lo],color='#9aa5b1',lw=0,label='bulk' if k==0 else None)
    ax.bar(ctr[~lo],h[~lo],width=wd[~lo],color='#2a9d8f',lw=0,label='frozen' if k==0 else None)
    Trth=yy[1][k]; xm=0.5*np.linalg.norm(rng.normal(0,np.sqrt(Trth/I),(400000,3)),axis=1)
    hm=np.histogram(xm,bins)[0]/len(xm)/dl
    ax.plot(ctr,hm,color='#d9622b',lw=2.5,label='Maxwellian, theory $T_r$' if k==0 else None)
    ax.axvline(1,color='k',ls='--',lw=2.5)
    ax.set_yscale('log'); ax.set_ylim(3e-5,3e4); ax.set_xscale('log'); ax.set_xlim(1e-4,2e2); ax.set_xticks([1e-4,1e-2,1,1e2]); ax.set_xlabel(r'spin speed $\sigma|\omega|/2$')
    ax.text(0.04,0.95,f'$t={t:g}$',transform=ax.transAxes,fontsize=18,va='top')
    ax.text(0.04,0.83,f'frozen: {100*f:.0f}%',transform=ax.transAxes,fontsize=16,va='top',color='#2a9d8f',fontweight='bold')
    ax.text(0.04,0.72,f'$T_r$ DSMC {Tr_d:.2g}\n$T_r$ theory {Trth:.1e}',transform=ax.transAxes,fontsize=14,va='top')
    info.append((t,f,Trth,float((x**2).mean()*2*I/3*4/4)))
    ax.tick_params(length=5)
axs[0].set_ylabel(r'density per $\ln$(spin speed)')
axs[0].text(1.1,0.6*axs[0].get_ylim()[1],'$v_S$',fontsize=18) if False else None
for ax in axs: ax.text(1.3,0.03,'$v_S$',transform=ax.get_xaxis_transform(),fontsize=16)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=15,bbox_to_anchor=(0.5,0.0))
fig.tight_layout(rect=(0,0.07,1,1))
for e in ('png','pdf'): fig.savefig(ROOT/f'poster/figs/fig_bimodal{"" if reg=="D" else "_"+reg}.{e}',dpi=300)
for i in info: print(i)
