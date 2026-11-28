import sys; sys.path.insert(0,'v4/src'); sys.path.insert(0,'v2/src')
import numpy as np, common as C, data
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
meta,R,f,y,g=C.trainval(); print(R.shape, len(meta))
grid=data.tgrid(R); print(grid[[0,1,20,40,60,80,100,101]])
lab=f>0; print('frac frozen',lab.mean())
for t in (0.1,1,3,10,30):
    i=data.idx_at(grid,t); K=R[:,i,4]; ok=np.isfinite(K)
    print(t,grid[i],'AUC logK',roc_auc_score(lab[ok],np.log10(K[ok])),'spearman logK vs f',spearmanr(np.log10(K[ok]),f[ok])[0], 'AUC f>1%',roc_auc_score((f>0.01)[ok],np.log10(K[ok])))
# baseline: AUC with early Tt/Tr ratio
i=data.idx_at(grid,10); print('AUC logTr(10)',roc_auc_score(lab,np.log10(R[:,i,2])))
print('AUC log Tt0',roc_auc_score(lab,np.log10(meta.Tt0.values)))
