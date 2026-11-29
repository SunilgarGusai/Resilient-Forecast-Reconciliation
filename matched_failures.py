from pathlib import Path
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='2'
import numpy as np,pandas as pd,itertools
P=Path(__file__).resolve().parent; R=P/'results'
# Extract only the frozen solver function, not the main program.
s=(P/'run.py').read_text(); exec(s[s.index('def solve('):s.index('rows=[]\nfor design',s.index('def solve('))])
def decode(A,y,t):
    for bad in itertools.combinations(range(len(y)),t):
        keep=np.ones(len(y),bool); keep[list(bad)]=False
        z=np.linalg.lstsq(A[keep],y[keep],rcond=None)[0]
        if np.count_nonzero(np.abs(A@z-y)>1e-7)<=t: return z
    return None
def verify(S):
    rng=np.random.default_rng(433); rows=[]
    for design,m,d in [('basic',15,4),('augmented',24,6)]:
        for e in range(d):
            for t in range((d-e-1)//2+1):
                for _ in range(30):
                    z=rng.integers(0,100,8); ix=rng.permutation(m); keep=ix[e:]; A=S[keep]; y=A@z
                    y[:t]+=rng.choice([-1,1],t)*rng.integers(10,100,t)
                    pred=decode(A,y,t)
                    assert pred is not None and np.max(np.abs(pred-z))<1e-6
                rows.append(dict(design=design,erased=e,corrupt=t,verified=30))
    pd.DataFrame(rows).to_csv(R/'noiseless_decoder_audit.csv',index=False)
def evaluate(file,name):
    a=np.load(file); F=a['F']; truth=a['truth']; scale=a['scale']; cov=a['cov']; S=a['S']; verify(S)
    rows=[]
    for ep,cp in [(0,0),(.10,0),(.20,0),(.10,.05),(.10,.10),(.20,.10),(.20,.20)]:
        for seed in (11,23,37):
            rng=np.random.default_rng(seed)
            for i,ff in enumerate(F):
                u,v=rng.random(2); priority=rng.random(24); signs=rng.choice([-1.,1.],24)
                for design,m in [('basic',15),('augmented',24)]:
                    ne=int(np.floor(ep*m+u)); nc=int(np.floor(cp*m+v)); ix=np.argsort(priority[:m]); keep=np.sort(ix[ne:]); A=S[keep]; y=ff[keep].copy()
                    for j in ix[ne:ne+nc]: y[np.searchsorted(keep,j)]+=8*signs[j]*scale[j]
                    valid=np.linalg.matrix_rank(A)==8
                    for method in ('ols','wls','mint_shrink','huber'):
                        mae=np.nan
                        if valid: mae=np.abs(solve(A,y,scale[keep],method,cov[np.ix_(keep,keep)])-truth[i]).mean()
                        rows.append((name,ep,cp,seed,i,design,method,ne/m,nc/m,valid,mae))
        print(name,ep,cp,flush=True)
    d=pd.DataFrame(rows,columns=['dataset','erase_fraction','corrupt_fraction','seed','block','design','method','realized_erase','realized_corrupt','identifiable','mae'])
    d.to_csv(R/(name+'_matched_trials.csv'),index=False)
    keys=['dataset','erase_fraction','corrupt_fraction','seed','block','method']
    p=d.pivot(index=keys,columns='design',values='mae').dropna().reset_index()
    p['difference']=p.augmented-p.basic
    d.groupby(['dataset','erase_fraction','corrupt_fraction','design','method'])[['realized_erase','realized_corrupt','identifiable','mae']].mean().to_csv(R/(name+'_matched_summary.csv'))
    p.groupby(['dataset','erase_fraction','corrupt_fraction','method'])[['basic','augmented','difference']].agg(['mean','count']).to_csv(R/(name+'_matched_paired.csv'))
    print(p[p.method=='huber'].groupby(['erase_fraction','corrupt_fraction'])[['basic','augmented','difference']].mean().round(3),flush=True)
evaluate(R/'frozen_forecasts.npz','bike')
if (R/'household_forecasts.npz').exists(): evaluate(R/'household_forecasts.npz','household')
