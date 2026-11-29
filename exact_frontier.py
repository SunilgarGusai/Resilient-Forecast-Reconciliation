from pathlib import Path
import itertools
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent; R=P/'results'
# Reconstruct 15 mandatory and 18 possible rows; avoid MILP main.
exec((P/'design_frontier.py').read_text().split('rows=[]')[0])
masks=np.arange(1<<18,dtype=np.uint32)
counts=np.bitwise_count(masks)
power=(1<<np.arange(18,dtype=np.uint32))
def all_bounds(W,p):
    if p:
        basew=((W@base.T)%p!=0).sum(1); extra=(W@A.T)%p!=0
    else:
        basew=np.count_nonzero(W@base.T,axis=1); extra=W@A.T!=0
    code=extra.astype(np.uint32)@power
    groups={}
    for c,b in zip(code,basew): groups[int(c)]=min(groups.get(int(c),100),int(b))
    out=np.full(len(masks),100,np.uint8)
    for c,b in groups.items():
        np.minimum(out,np.bitwise_count(masks & np.uint32(c))+b,out=out)
    return out,len(groups)
# Enumerate ALL 262144 subdesigns using exact integer arithmetic.
u,nu=all_bounds(ternary,0); l2,n2=all_bounds(binary,2)
tern3=np.array(list(itertools.product([0,1,2],repeat=8))[1:])
l3,n3=all_bounds(tern3,3)
lower=np.maximum(l2,l3)
assert np.all(lower<=u)
rows=[]
for b in range(19):
    ix=np.flatnonzero(counts==b); lb=int(lower[ix].max()); ub=int(u[ix].max())
    best=int(ix[np.argmax(lower[ix])]); sel=np.flatnonzero((best & power)!=0)
    row=dict(extra=b,designs=len(ix),lower=lb,upper=ub,exact=lb==ub,selected=';'.join(names[j] for j in sel))
    rows.append(row); print(row,flush=True)
pd.DataFrame(rows).to_csv(R/'exact_exhaustive_frontier.csv',index=False)
print('COMPLETE',len(masks),'designs; constraints',nu,n2,n3,flush=True)
