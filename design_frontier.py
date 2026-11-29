from pathlib import Path
import itertools,json
import numpy as np,pandas as pd
from scipy.optimize import milp,LinearConstraint,Bounds
P=Path(__file__).resolve().parent; R=P/'results'
S=pd.read_csv(R/'aggregation_matrix.csv',index_col=0).to_numpy(int)
base=S[:15]
candidate=[]; names=[]
for h,k in itertools.combinations(range(4),2):
    for j in range(3):
        r=np.zeros(8,int); ix=[2*h+j,2*k+j] if j<2 else [2*h,2*h+1,2*k,2*k+1]
        r[ix]=1; candidate.append(r); names.append(f'h{h}_h{k}_type{j}')
A=np.array(candidate)
binary=np.array(list(itertools.product([0,1],repeat=8))[1:])
ternary=np.array([x for x in itertools.product([-1,0,1],repeat=8) if any(x) and next(t for t in x if t)!=-1])
def optimize(W,budget,kind):
    if kind=='GF2':
        basew=((W@base.T)%2!=0).sum(1); extra=(W@A.T)%2!=0
    else:
        basew=np.count_nonzero(W@base.T,axis=1); extra=W@A.T!=0
    # reduce identical constraints to strongest RHS
    groups={}
    for row,b in zip(extra,basew):
        key=tuple(row); groups[key]=min(groups.get(key,100),int(b))
    M=np.array([list(map(int,k))+[-1] for k in groups]); rhs=np.array([-b for b in groups.values()])
    con=[LinearConstraint(M,rhs,np.inf),LinearConstraint(np.r_[np.ones(18),0],budget,budget)]
    obj=np.r_[np.zeros(18),-1]
    res=milp(obj,integrality=np.ones(19),bounds=Bounds(np.zeros(19),np.r_[np.ones(18),33]),constraints=con,options={'time_limit':15,'mip_rel_gap':0})
    if res.x is None: raise RuntimeError(str(res))
    selected=np.flatnonzero(res.x[:18]>.5); d=int((basew+extra[:,selected].sum(1)).min())
    assert len(selected)==budget
    return d,selected,res
rows=[]
for b in (0,3,6,9,12,15,18):
    low,sel,lr=optimize(binary,b,'GF2')
    hi,_,ur=optimize(ternary,b,'ternary')
    upper=int(np.floor(-ur.mip_dual_bound+1e-7))
    exact=low==upper
    actual=np.vstack([base,A[sel]])
    witness=int(np.count_nonzero(ternary@actual.T,axis=1).min())
    row=dict(extra_streams=b,total_streams=15+b,gf2_feasible=low,ternary_incumbent=hi,real_upper=upper,real_exact=exact,real_design_upper=witness,lower_solver_status=int(lr.status),upper_solver_status=int(ur.status),selected=';'.join(names[j] for j in sel))
    rows.append(row); print(row,flush=True)
    if b==9: pd.DataFrame(actual).to_csv(R/'optimized_24_matrix.csv',index=False)
    pd.DataFrame(rows).to_csv(R/'redundancy_design_frontier.csv',index=False)
print('COMPLETE',flush=True)
