"""Freezing map f(3000) over (Tt0, mu_k) for theta0 slices. Points: DSMC train/val sets (seed-mean f); lines: v4 model P(freeze)=0.5, band 0.1<P<0.9."""
import sys; sys.path.insert(0,'v4/src'); sys.path.insert(0,'v2/src')
import numpy as np, pandas as pd, common as C
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
meta,R,f,y,g=C.trainval(); d=meta.assign(f=f).groupby('set_id').agg(Tt0=('Tt0','first'),th=('theta0','first'),mk=('mu_k','first'),f=('f','mean'),fmax=('f','max'))
G=np.load('poster/data/map_grid.npz')
plt.rcParams.update({'font.size':15,'axes.labelsize':18,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':14})
fig,axs=plt.subplots(1,3,figsize=(11,4.0),sharey=True); bands=[(0.022,0.042),(0.07,0.14),(0.4,0.7)]
cm=plt.get_cmap('viridis'); norm=LogNorm(1e-3,1); stats=[]
for a,(ax,(lo,hi)) in enumerate(zip(axs,bands)):
    s=d[(d.th>lo)&(d.th<hi)]; z=s[s.f==0]; p=s[s.f>0]
    ax.scatter(z.Tt0,z.mk,s=22,c='#9aa5b1',marker='o',label='$f=0$',lw=0)
    sc=ax.scatter(p.Tt0,p.mk,s=22,c=p.f.clip(1e-3,1),cmap=cm,norm=norm,lw=0,label='$f>0$')
    X,Yg=np.meshgrid(G['Tt'],G['mk'],indexing='ij'); P=G['P'][a]
    ax.contourf(X,Yg,P,levels=[0.1,0.9],colors=['#1f5fbf'],alpha=0.18)
    ax.contour(X,Yg,P,levels=[0.5],colors=['#1f5fbf'],linewidths=2.5)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('$T_t(0)$')
    ax.set_title(rf'$\theta_0\approx{G["TH"][a]:g}$',fontsize=18,pad=4)
    # agreement of model P=0.5 with data f>0 on these points
    pp=np.array([G['P'][a][np.abs(np.log10(G['Tt'])-np.log10(t)).argmin(),np.abs(np.log10(G['mk'])-np.log10(k)).argmin()] for t,k in zip(s.Tt0,s.mk)])
    stats.append((G['TH'][a],len(s),float((s.f>0).mean()),float(((pp>0.5)==(s.f>0)).mean())))
axs[0].set_ylabel(r'$\mu_k$')
ax.set_yticks([3e-3,1e-2,3e-2]); ax.set_yticklabels(['0.003','0.01','0.03']); ax.minorticks_off()
for ax in axs: ax.set_yticks([3e-3,1e-2,3e-2]); ax.set_yticklabels(['0.003','0.01','0.03']); ax.minorticks_off(); ax.set_xticks([1,1e2,1e4])
fig.tight_layout(rect=(0,0.1,0.93,1),w_pad=0.5); cax=fig.add_axes([0.945,0.25,0.012,0.65]); cb=fig.colorbar(sc,cax=cax); cb.set_label('f(3000)',fontsize=18); cb.ax.tick_params(labelsize=14)
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
h=[Line2D([],[],marker='o',color='#9aa5b1',ls='',ms=9,label='DSMC, $f=0$'),Line2D([],[],color='#1f5fbf',lw=2.5,label='ML: $P=0.5$'),Patch(color='#1f5fbf',alpha=.18,label='ML: $0.1<P<0.9$')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,fontsize=14,bbox_to_anchor=(0.5,-0.01),handletextpad=0.3,columnspacing=1.2)
for e in ('png','pdf'): fig.savefig(f'poster/figs/fig_map_compact.{e}',dpi=300,bbox_inches='tight',pad_inches=0.03)
print(stats)
