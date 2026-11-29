from pathlib import Path
P=Path(__file__).resolve().parent
# Reuse the existing candidate matrix construction and MILP, not its old main loop.
exec((P/'design_frontier.py').read_text().split('rows=[]')[0])
tern3=np.array(list(itertools.product([0,1,2],repeat=8))[1:])
rows=[]
for b in range(19):
    low,sel,lr=optimize(binary,b,'GF2'); hi,_,ur=optimize(ternary,b,'ternary')
    upper=int(np.floor(-ur.mip_dual_bound+1e-7))
    actual=np.vstack([base,A[sel]])
    d3=int(((tern3@actual.T)%3!=0).sum(1).min())
    lower=max(low,d3)
    witness=int(np.count_nonzero(ternary@actual.T,axis=1).min())
    row=dict(extra_streams=b,total_streams=15+b,GF2=low,GF3=d3,real_lower=lower,real_upper=upper,exact=lower==upper,design_ternary_upper=witness,lower_solver_status=int(lr.status),upper_solver_status=int(ur.status),selected=';'.join(names[j] for j in sel))
    rows.append(row); print(row,flush=True)
    if b==6: pd.DataFrame(actual).to_csv(R/'optimized_21_matrix.csv',index=False)
    pd.DataFrame(rows).to_csv(R/'full_design_frontier.csv',index=False)
print('COMPLETE',flush=True)
