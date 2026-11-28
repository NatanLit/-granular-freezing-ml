"""K(t) precursor figure from existing train/val DSMC data (v4 trainval, test 5 never loaded)."""
import sys, json; sys.path.insert(0,'v4/src'); sys.path.insert(0,'v2/src')
import numpy as np, common as C, data
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
meta,R,f,y,g=C.trainval(); grid=data.tgrid(R); lab=f>0
plt.rcParams.update({'font.size':15,'axes.labelsize':18,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':14})
targets={'frozen, 60%':(100,1.0,.01),'frozen, 2%':(1e4,.1,.01),'frozen, 0.2%':(100,.1,.01),'not frozen':(100,.01,.01)}
T=meta[['Tt0','theta0','mu_k']].values
fig,axs=plt.subplots(1,2,figsize=(14,5.6))
ax=axs[0]; cols={'frozen, 60%':'#2a9d8f','frozen, 2%':'#1b6f65','frozen, 0.2%':'#7fc7bd','not frozen':'#9aa5b1'}
chosen={}
for lbl,(a,b,c) in targets.items():
    d=((np.log10(T[:,0]/a))**2+(np.log10(T[:,1]/b))**2+(np.log10(T[:,2]/c))**2); d[meta.seed_idx.values!=0]=9; k=int(d.argmin())
    chosen[lbl]=(int(meta.set_id[k]),T[k].tolist(),float(f[k]))
    ax.plot(grid[1:],R[k,1:,4],color=cols[lbl],lw=2.5,label=f'frozen, f={100*f[k]:.2g}%' if f[k]>0 else 'not frozen, f=0')
ax.axhline(3,color='#333333',ls='--',lw=2.5); ax.text(0.012,3.5,'Maxwell $K=3$',fontsize=14)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('time $t$'); ax.set_ylabel(r'kurtosis $K=\langle\omega_x^4\rangle/\langle\omega_x^2\rangle^2$')
ax.set_xlim(0.01,100); ax.set_ylim(2.6,3e3); ax.legend(frameon=False,loc='upper left',fontsize=13)
ax=axs[1]; i=data.idx_at(grid,10); K=np.log10(R[:,i,4]); auc=roc_auc_score(lab,K)
bins=np.linspace(0.44,2.2,50)
ax.hist(K[~lab],bins,color='#9aa5b1',alpha=.9,density=True,label=f'not frozen at $t=3000$ ({(~lab).sum()} runs)')
ax.hist(K[lab],bins,color='#2a9d8f',alpha=.7,density=True,label=f'frozen ({lab.sum()} runs)')
ax.axvline(np.log10(3),color='#333333',ls='--',lw=2.5)
ax.set_yscale('log'); ax.set_ylim(3e-3,60); ax.set_xlabel(r'$\log_{10}K$ at $t=10$'); ax.set_ylabel('density of runs'); ax.legend(frameon=False,loc='center right',fontsize=13)
ax.text(0.30,0.95,f'AUC = {auc:.2f}',transform=ax.transAxes,fontsize=18,va='top')
fig.tight_layout()
for e in ('png','pdf'): fig.savefig(f'poster/figs/fig_kurtosis.{e}',dpi=300)
print(chosen, auc, len(meta))
