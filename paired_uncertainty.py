from pathlib import Path
import numpy as np,pandas as pd,itertools,json
P=Path(__file__).resolve().parent; R=P/'results'
S=pd.read_csv(R/'optimized_21_matrix.csv').to_numpy(dtype=int)
H=np.array(list(itertools.product([0,1],repeat=8))[1:])
assert ((H@S.T)%2!=0).sum(1).min()==6
# Integer exact lower certificate and an upper witness for the evaluated design.
h=np.array([1,-1,-1,1,0,0,0,0])
W=np.array(list(itertools.product([-1,0,1],repeat=8))[1:])
W=W[np.any(W,axis=1)]
assert np.count_nonzero(W@S.T,axis=1).min()==6
out=[]
for name in ('bike','household'):
    d=pd.concat([pd.read_csv(R/(name+'_matched_trials.csv')),pd.read_csv(R/(name+'_optimized_trials.csv'))],ignore_index=True)
    d=d[d.method=='huber']
    for (e,c),g in d.groupby(['erase_fraction','corrupt_fraction']):
        cover=g.groupby('design').identifiable.mean()
        p=g.pivot(index=['block','seed'],columns='design',values='mae').dropna()
        diff=(p.optimized21-p.basic).groupby(level='block').mean()
        # circular contiguous block bootstrap, 42 four-hour blocks (roughly one week of eligible observations)
        x=diff.to_numpy(); n=len(x); rng=np.random.default_rng(2026); m=int(np.ceil(n/42))
        boot=np.empty(1000)
        for i in range(len(boot)):
            idx=(rng.integers(n,size=m)[:,None]+np.arange(42))%n
            boot[i]=x[idx.ravel()[:n]].mean()
        out.append(dict(dataset=name,erase=e,corrupt=c,coverage15=cover['basic'],coverage21=cover['optimized21'],coverage24=cover['augmented'],common_pairs=len(p),block_count=n,mean_difference=diff.mean(),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975)))
df=pd.DataFrame(out); df.to_csv(R/'paired_uncertainty.csv',index=False)
print(df.round(4).to_string(index=False),flush=True)
