import sys; sys.path.insert(0,'v4/src'); sys.path.insert(0,'v2/src'); sys.path.insert(0,'physica_a.submission')
import numpy as np, common as C, data
from theory import Model
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
meta,R,f,y,g=C.trainval(); grid=data.tgrid(R)
ix=np.where((meta.set_id==3)&(meta.seed_idx<3))[0]; m0=meta.iloc[ix[0]]; print(m0.Tt0,m0.theta0,m0.mu_k)
M=Model(e=.98,b0=0,q=.4,mu_k=m0.mu_k,mu_s=.12,vS=1.,p=2); tt,yy=M.cool(m0.Tt0,m0.theta0*m0.Tt0,3000.)
plt.rcParams.update({'font.size':15,'axes.labelsize':18,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':14})
fig,ax=plt.subplots(figsize=(8,5.6))
for j,k in enumerate(ix):
    ax.loglog(grid[1:],R[k,1:,2],color='#333333',lw=2.5,label='DSMC $T_r$' if j==0 else None)
    ax.loglog(grid[1:],R[k,1:,1],color='#9aa5b1',lw=2.5,label='DSMC $T_t$' if j==0 else None)
ax.loglog(tt[1:],yy[1][1:],color='#d9622b',lw=2.5,ls='--',label='theory $T_r$'); ax.loglog(tt[1:],yy[0][1:],color='#d9622b',lw=2.5,ls=':',label='theory $T_t$')
ax.set_xlabel('time $t$'); ax.set_ylabel('temperature'); ax.legend(frameon=False,loc='lower left'); fig.tight_layout()
for e in ('png','pdf'): fig.savefig(f'poster/figs/fig_curves_example.{e}',dpi=300)
print([float(R[k,-1,3]) for k in ix],[float(R[k,-1,2]) for k in ix],yy[1][-1])
