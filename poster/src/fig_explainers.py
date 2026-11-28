"""Explainer figures: collision, friction law, hypothesis test, AI strip."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Arc
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'physica_a.submission'))
from theory import Model
OUT=ROOT/'poster/figs'
DS,ML,TH,FR,BU,WA,AC='#333333','#1f5fbf','#d9622b','#2a9d8f','#9aa5b1','#e0a100','#3d2c8d'
plt.rcParams.update({'font.size':15,'axes.labelsize':18,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':15})
def save(fig,n):
    for e in('png','pdf'): fig.savefig(OUT/f'{n}.{e}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def arr(ax,p,q,c,lw=3,ms=22):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=ms,color=c,lw=lw,shrinkA=0,shrinkB=0))
def spin(ax,c,r,col):
    ax.add_patch(Arc(c,2*r,2*r,theta1=40,theta2=320,color=col,lw=3))
    th=np.deg2rad(320); p=np.array([c[0]+r*np.cos(th),c[1]+r*np.sin(th)]); t=np.array([-np.sin(th),np.cos(th)])
    arr(ax,p-0.15*t,p+0.02*t,col,lw=3,ms=22)

def collision():
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.set_xlim(-3.6,3.6); ax.set_ylim(-2.4,2.6); ax.set_aspect('equal'); ax.axis('off')
    for c in((-1.0,0.0),(1.0,0.0)): ax.add_patch(Circle(c,1.0,fc='#dbe6f7',ec=DS,lw=2.5))
    spin(ax,(-1.0,0.0),0.5,AC); spin(ax,(1.0,0.0),0.5,AC)
    ax.text(-1.0,0,'spin',fontsize=15,ha='center',va='center',color=AC); ax.text(1.0,0,'spin',fontsize=15,ha='center',va='center',color=AC)
    arr(ax,(-3.3,0.0),(-2.1,0.0),DS); ax.text(-2.7,0.25,'velocity',fontsize=15,ha='center',color=DS)
    arr(ax,(3.3,0.0),(2.1,0.0),DS); ax.text(2.7,0.25,'velocity',fontsize=15,ha='center',color=DS)
    ax.plot(0,0,'o',color=TH,ms=11,zorder=5)
    arr(ax,(0,0),(0,1.4),TH,lw=3.5); ax.text(0.15,1.3,r'slip speed $g$',fontsize=17,color=TH,va='center')
    arr(ax,(0,0),(0,-1.4),FR,lw=3.5); ax.text(0.15,-1.45,'friction force\n(opposes slip)',fontsize=15,color=FR,va='center')
    ax.text(-0.2,2.0,'contact point',fontsize=14,color=TH,ha='right',va='center'); ax.plot([-0.2,0],[1.95,0.1],color=TH,lw=1,ls=':')
    ax.text(0,2.4,r'each collision: energy lost, spin $\leftrightarrow$ translation exchanged',fontsize=16,ha='center',va='center',color=DS,fontweight='bold')
    save(fig,'fig_explain_collision')

def friction():
    fig,ax=plt.subplots(figsize=(7,4.5)); g=np.logspace(-2,1.3,400)
    for mk,col in((0.005,FR),(0.02,ML)):
        M=Model(e=0.98,b0=0,q=0.4,mu_k=mk,mu_s=0.12,vS=1.,p=2); ax.plot(g,M.mu(g),color=col,lw=3,label=rf'$\mu_k={mk}$')
    ax.axvline(1,color='k',ls='--',lw=2); ax.text(0.93,0.185,'$v_S=1$',fontsize=17,va='top',ha='right')
    ax.axhline(0.12,color=BU,ls=':',lw=2); ax.text(0.011,0.1235,r'$\mu_s=0.12$',fontsize=15,va='bottom',color='#555')
    ax.set_xscale('log'); ax.set_ylim(0,0.2); ax.set_xlim(0.01,20)
    ax.set_xlabel(r'slip speed $g$ at the contact point'); ax.set_ylabel(r'friction coefficient $\mu(g)$')
    ax.text(0.012,0.1,'slow slip: strong\nfriction (spin is\nbraked)',fontsize=15,va='top',color=TH)
    ax.text(1.3,0.115,'fast slip: weak friction,\nfast spinners keep\nspinning (“freeze”)',fontsize=15,va='top',color=FR,fontweight='bold')
    ax.legend(loc='upper left',bbox_to_anchor=(0.0,1.0),frameon=False)
    ax.tick_params(length=5); save(fig,'fig_explain_friction')

def hypothesis():
    d=pd.read_csv(ROOT/'v4/results/cv_history.csv'); d=d[d.t_obs==10]; c=pd.read_csv(ROOT/'v4/results/cv_core.csv'); c=c[c.model=='stacked']
    rows=[('last state\n(2 temps)\n+ params',d[d.kind=='last_T+params'],BU),('last state\n(4 obs.)\n+ params',d[d.kind=='last+params'],'#6b7785'),
          ('full history\n+ params',d[d.kind=='hist+params'],WA),('v4: theory\n+ ML, no\nsimulation',c,ML)]
    fig,axs=plt.subplots(1,2,figsize=(8,5))
    for ax,(col,lab) in zip(axs,(('f_mae_pp','error in $f$ (pp)'),('Tr_mae_dex',r'error in $T_r(3000)$ (dex)'))):
        for i,(n,s,cl) in enumerate(rows):
            ax.bar(i,s[col].mean(),yerr=s[col].std(),color=cl,capsize=5,ec='k',lw=1.5,error_kw={'lw':2})
            ax.text(i,s[col].mean()+s[col].std()*1.15,f'{s[col].mean():.3g}',ha='center',va='bottom',fontsize=14)
        ax.set_xticks([]); ax.set_ylabel(lab); ax.tick_params(length=5)
    axs[0].set_ylim(0,0.62); axs[1].set_ylim(0,0.2)
    from matplotlib.patches import Patch
    fig.legend([Patch(fc=r[2],ec='k') for r in rows],[r[0].replace('\n',' ') for r in rows],loc='lower center',ncol=2,frameon=False,fontsize=14)
    axs[0].set_title('$f$: history helps',fontsize=17,color='#a87a00',fontweight='bold'); axs[1].set_title(r'$T_r$: no gain',fontsize=17,color=DS,fontweight='bold')
    axs[0].text(0.97,0.97,'history beats last\nstate in 14/15\nCV splits',transform=axs[0].transAxes,fontsize=14,ha='right',va='top',color='#a87a00',fontweight='bold')
    axs[1].text(0.97,0.97,'history does not\nbeat last state\n(4/15 splits)',transform=axs[1].transAxes,fontsize=14,ha='right',va='top',color=DS,fontweight='bold')
    fig.tight_layout(rect=(0,0.14,1,1)); save(fig,'fig_hypothesis')

def ai():
    fig,ax=plt.subplots(figsize=(12,3.2)); ax.set_xlim(0,12); ax.set_ylim(0,3.2); ax.axis('off')
    W=2.6; xs=[0.05,3.15,6.25,9.35]; cols=[DS,TH,ML,FR]
    txt=[('1 Input',r'3 numbers:'+'\n'+r'$T_t(0)$, $\theta_0$, $\mu_k$'),('2 Physics','theory ODE,\n0.056 s'),('3 ML','boosting + GRU,\nlearned from\n26,035 runs'),('4 Answer','$f$, $T_r(3000)$\n+ warning if\nborderline')]
    for i,(x,(h,b)) in enumerate(zip(xs,txt)):
        ax.add_patch(FancyBboxPatch((x,0.1),W,3.0,boxstyle='round,pad=0.02,rounding_size=0.2',fc='white',ec=cols[i],lw=3.5))
        ax.text(x+W/2,2.8,h,ha='center',va='center',fontsize=18,fontweight='bold',color=cols[i])
        ax.text(x+W/2,[1.5,0.85,0.8,1.5][i],b,ha='center',va='center',fontsize=16)
        if i<3: arr(ax,(x+W+0.05,1.6),(xs[i+1]-0.05,1.6),DS,lw=3,ms=25)
    t=np.linspace(0,1,50)
    ax.plot(xs[1]+0.3+(W-0.6)*t,1.55+0.8*np.exp(-3*t),color=TH,lw=3)
    ax.plot(xs[2]+0.3+(W-0.6)*t,1.6+0.8*np.exp(-3*t),color=TH,lw=2,ls='--'); ax.plot(xs[2]+0.3+(W-0.6)*t,1.6+0.8*np.exp(-3*t)*(1-0.3*t)-0.1*t*(1-t)*3,color=ML,lw=3)
    save(fig,'fig_explain_ai')
if __name__=='__main__':
    collision(); friction(); hypothesis(); ai()
