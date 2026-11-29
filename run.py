from pathlib import Path
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='2'
import numpy as np,pandas as pd,urllib.request,zipfile,io,hashlib,itertools,json,sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
P=Path(__file__).resolve().parent; D=P/'data'; R=P/'results'; D.mkdir(exist_ok=True); R.mkdir(exist_ok=True)
f=D/'bike.zip'
if not f.exists():
    with urllib.request.urlopen('https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip',timeout=40) as u: f.write_bytes(u.read())
with zipfile.ZipFile(f) as z:
    raw=pd.read_csv(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('hour.csv')))))
raw.index=pd.to_datetime(raw.dteday)+pd.to_timedelta(raw.hr,unit='h')
assert raw.index.is_unique and np.all(raw.casual+raw.registered==raw.cnt)
Y=raw[['casual','registered']].sort_index()
# nonoverlapping 4-hour blocks, require all target and lag hours to exist; no future weather or observed counts
X=[]; Z=[]; times=[]
for t in pd.date_range(Y.index.min().normalize(),Y.index.max(),freq='4h'):
    idx=pd.date_range(t,periods=4,freq='h'); lag1=idx-pd.Timedelta(days=1); lag7=idx-pd.Timedelta(days=7)
    a=Y.reindex(idx).to_numpy(); b=Y.reindex(lag1).to_numpy(); c=Y.reindex(lag7).to_numpy()
    if not np.isfinite(np.r_[a.ravel(),b.ravel(),c.ravel()]).all(): continue
    X.append(np.r_[b.ravel(),c.ravel(),np.sin(2*np.pi*t.hour/24),np.cos(2*np.pi*t.hour/24),np.sin(2*np.pi*t.dayofweek/7),np.cos(2*np.pi*t.dayofweek/7),np.sin(2*np.pi*t.dayofyear/365.25),np.cos(2*np.pi*t.dayofyear/365.25),(t-Y.index.min()).days])
    Z.append(a.ravel()); times.append(t)
X=np.array(X); Z=np.array(Z); n=len(Z); a=int(.6*n); b=int(.8*n)
# grid ordering hour0 casual, hour0 registered, ...
S=list(np.eye(8)); names=['h%d_%s'%(i//2,['casual','registered'][i%2]) for i in range(8)]
def add(indices,name):
    v=np.zeros(8); v[indices]=1; S.append(v); names.append(name)
for h in range(4): add([2*h,2*h+1],f'h{h}_total')
for j in range(2): add(list(range(j,8,2)),f'block_type{j}')
add(list(range(8)),'block_total')
for h in range(3):
    for j in range(2): add([2*h+j,2*(h+1)+j],f'pair{h}_type{j}')
    add(list(range(2*h,2*h+4)),f'pair{h}_total')
S=np.array(S); assert len(S)==24
pd.DataFrame(S,index=names).to_csv(R/'aggregation_matrix.csv')
def rank(A): return np.linalg.matrix_rank(A,tol=1e-9)
rankrows=[]
for design,m in [('basic',15),('augmented',24)]:
    A=S[:m]; upper=int(A.sum(0).min())
    for k in range(upper+1):
        bad=0; count=0; witness=None
        for omit in itertools.combinations(range(m),k):
            count+=1
            if rank(np.delete(A,omit,axis=0))<8:
                bad+=1
                if witness is None: witness=list(omit)
        rankrows.append(dict(design=design,erasures=k,patterns=count,rank_deficient=bad,witness=witness))
        if bad: break
pd.DataFrame(rankrows).to_csv(R/'rank_audit.csv',index=False); print('rank',rankrows,flush=True)
Yall=Z@S.T; preds=[]
for j in range(len(S)):
    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,random_state=11).fit(X[:a],Yall[:a,j])
    preds.append(model.predict(X[a:]))
F=np.maximum(np.array(preds).T,0); V=F[:b-a]; F=F[b-a:]; truth=Z[b:]
scale=np.maximum(np.sqrt(np.mean((V-Yall[a:b])**2,axis=0)),1)
cov=np.cov((V-Yall[a:b]).T); cov=.7*cov+.3*np.diag(np.diag(cov))+np.eye(len(S))
# all fit parameters frozen from chronological validation
def solve(A,y,s,method,C):
    if method=='ols': return np.maximum(np.linalg.lstsq(A,y,rcond=None)[0],0)
    if method=='mint_shrink':
        L=np.linalg.cholesky(C); return np.maximum(np.linalg.lstsq(np.linalg.solve(L,A),np.linalg.solve(L,y),rcond=None)[0],0)
    W=A/s[:,None]; v=y/s
    z=np.linalg.lstsq(W,v,rcond=None)[0]
    if method=='huber':
        for _ in range(30):
            r=W@z-v; w=np.sqrt(np.minimum(1.,1.345/np.maximum(np.abs(r),1e-9)))
            nxt=np.linalg.lstsq(W*w[:,None],v*w,rcond=None)[0]
            if np.linalg.norm(nxt-z)<1e-6*(1+np.linalg.norm(z)): z=nxt; break
            z=nxt
    return np.maximum(z,0)
rows=[]
for design,m in [('basic',15),('augmented',24)]:
    for missing,corrupt in [(0,0),(1,0),(2,0),(3,0),(4,0),(0,1),(1,1),(2,1),(0,2),(2,2)]:
        for seed in (11,23,37):
            rng=np.random.default_rng(seed); obs=[]
            for i,ff in enumerate(F):
                ix=rng.permutation(m); keep=np.sort(ix[missing:]); A=S[keep]; y=ff[keep].copy()
                for j in ix[missing:missing+corrupt]:
                    pos=np.searchsorted(keep,j); y[pos]+=rng.choice([-1.,1.])*8*scale[j]
                if rank(A)<8: continue
                for method in ('ols','wls','mint_shrink','huber'):
                    zz=solve(A,y,scale[keep],method,cov[np.ix_(keep,keep)])
                    e=zz-truth[i]; obs.append((method,np.abs(e).mean(),np.mean(e**2),abs(e.sum())))
            o=pd.DataFrame(obs,columns=['method','mae','mse','total_absolute_error'])
            for method,g in o.groupby('method'):
                rows.append(dict(design=design,missing=missing,corrupt=corrupt,seed=seed,method=method,n_test=len(F),n_identifiable=len(g),coverage=len(g)/len(F),mae=g.mae.mean(),rmse=np.sqrt(g.mse.mean()),total_mae=g.total_absolute_error.mean()))
        pd.DataFrame(rows).to_csv(R/'trials.csv',index=False); print(design,missing,corrupt,'complete',flush=True)
pd.DataFrame(rows).groupby(['design','missing','corrupt','method']).mean(numeric_only=True).to_csv(R/'summary.csv')
(R/'metadata.json').write_text(json.dumps(dict(raw_rows=len(raw),blocks=n,train=a,validation=b-a,test=n-b,train_end=str(times[a-1]),validation_end=str(times[b-1]),test_start=str(times[b]),test_end=str(times[-1]),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),sklearn=sklearn.__version__,base_bottom_mae=float(np.abs(F[:,:8]-truth).mean()),base_bottom_rmse=float(np.sqrt(np.mean((F[:,:8]-truth)**2))),rank_audit=rankrows,scenario='artificial prediction-stream erasures and signed 8-validation-RMSE corruptions, not measured outages'),indent=2))
np.savez_compressed(R/'frozen_forecasts.npz',F=F,truth=truth,scale=scale,cov=cov,S=S)
print('COMPLETE',len(rows),flush=True)
