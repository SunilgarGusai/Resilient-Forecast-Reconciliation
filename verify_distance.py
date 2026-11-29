from pathlib import Path
import itertools,json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
S=pd.read_csv(P/'results/aggregation_matrix.csv',index_col=0).to_numpy(dtype=int)
assert S.shape==(24,8)
H=np.array(list(itertools.product([0,1],repeat=8))[1:])
h=np.array([1,-1,-1,1,0,0,0,0])
out={}
for name,m,d in [('basic',15,4),('augmented',24,6)]:
    w=((H@S[:m].T)%2).sum(1)
    witness=np.count_nonzero(S[:m]@h)
    assert int(w.min())==d==witness
    out[name]={'nonzero_binary_vectors':len(H),'minimum_support_GF2':int(w.min()),'real_integer_witness_support':int(witness),'real_distance':d,'universal_erasure_limit':d-1}
(P/'results/exact_distance.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
