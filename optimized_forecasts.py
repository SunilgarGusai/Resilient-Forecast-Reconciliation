from pathlib import Path
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='2'
import numpy as np,pandas as pd,itertools
P=Path(__file__).resolve().parent; R=P/'results'
# Reconstruct the exact inputs from the frozen data preparation code.
src=(P/'run.py').read_text()
exec(src[:src.index('# grid ordering')])
XB,ZB,aB,bB=X,Z,a,b
src=(P/'household.py').read_text()
exec(src[:src.index("S=pd.read_csv")])
XH,ZH,aH,bH=X,B,a,b
S21=pd.read_csv(R/'optimized_21_matrix.csv').to_numpy()
def build(name,X,Z,a,b):
    Y=Z@S21.T; preds=[]
    for j in range(len(S21)):
        model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,random_state=11).fit(X[:a],Y[:a,j])
        preds.append(model.predict(X[a:]))
    F=np.maximum(np.array(preds).T,0); V=F[:b-a]; F=F[b-a:]; truth=Z[b:]
    scale=np.maximum(np.sqrt(np.mean((V-Y[a:b])**2,axis=0)),1); cov=np.cov((V-Y[a:b]).T); cov=.7*cov+.3*np.diag(np.diag(cov))+np.eye(len(S21))
    frozen=np.load(R/('frozen_forecasts.npz' if name=='bike' else 'household_forecasts.npz'))
    assert np.array_equal(truth,frozen['truth']) and np.allclose(F[:,:15],frozen['F'][:,:15])
    np.savez_compressed(R/(name+'_optimized_forecasts.npz'),F=F,truth=truth,scale=scale,cov=cov,S=S21)
    s=(P/'run.py').read_text(); exec(s[s.index('def solve('):s.index('rows=[]\nfor design',s.index('def solve('))],globals())
    rows=[]
    # Same number-generation and failure proportions as matched_failures.py.
    for ep,cp in [(0,0),(.10,0),(.20,0),(.10,.05),(.10,.10),(.20,.10),(.20,.20)]:
        for seed in (11,23,37):
            rng=np.random.default_rng(seed)
            for i,ff in enumerate(F):
                u,v=rng.random(2); priority=rng.random(24); signs=rng.choice([-1.,1.],24)
                m=21; ne=int(np.floor(ep*m+u)); nc=int(np.floor(cp*m+v)); ix=np.argsort(priority[:m]); keep=np.sort(ix[ne:]); A=S21[keep]; y=ff[keep].copy()
                for j in ix[ne:ne+nc]: y[np.searchsorted(keep,j)]+=8*signs[j]*scale[j]
                valid=np.linalg.matrix_rank(A)==8
                for method in ('ols','wls','mint_shrink','huber'):
                    mae=np.nan
                    if valid: mae=np.abs(solve(A,y,scale[keep],method,cov[np.ix_(keep,keep)])-truth[i]).mean()
                    rows.append((name,ep,cp,seed,i,'optimized21',method,ne/m,nc/m,valid,mae))
        print(name,'optimized21',ep,cp,flush=True)
    d=pd.DataFrame(rows,columns=['dataset','erase_fraction','corrupt_fraction','seed','block','design','method','realized_erase','realized_corrupt','identifiable','mae'])
    d.to_csv(R/(name+'_optimized_trials.csv'),index=False)
    d=pd.concat([pd.read_csv(R/(name+'_matched_trials.csv')),d],ignore_index=True)
    keys=['dataset','erase_fraction','corrupt_fraction','seed','block','method']
    p=d.pivot(index=keys,columns='design',values='mae').dropna().reset_index()
    d.groupby(['dataset','erase_fraction','corrupt_fraction','design','method'])[['realized_erase','realized_corrupt','identifiable','mae']].mean().to_csv(R/(name+'_three_design_summary.csv'))
    p.groupby(['dataset','erase_fraction','corrupt_fraction','method'])[['basic','augmented','optimized21']].agg(['mean','count']).to_csv(R/(name+'_three_design_paired.csv'))
    print(p[p.method=='huber'].groupby(['erase_fraction','corrupt_fraction'])[['basic','augmented','optimized21']].mean().round(3),flush=True)
build('bike',XB,ZB,aB,bB); build('household',XH,ZH,aH,bH)
