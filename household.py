from pathlib import Path
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='2'
import numpy as np,pandas as pd,urllib.request,zipfile,io,hashlib,itertools,json
from sklearn.ensemble import HistGradientBoostingRegressor
P=Path(__file__).resolve().parent; D=P/'data'; R=P/'results'
f=D/'household_power.zip'
if not f.exists():
    with urllib.request.urlopen('https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip',timeout=60) as u: f.write_bytes(u.read())
with zipfile.ZipFile(f) as z:
    name=next(n for n in z.namelist() if n.endswith('household_power_consumption.txt'))
    raw=pd.read_csv(z.open(name),sep=';',na_values='?',usecols=['Date','Time','Global_active_power','Sub_metering_1','Sub_metering_2','Sub_metering_3'],low_memory=False)
idx=pd.to_datetime(raw.Date+' '+raw.Time,format='%d/%m/%Y %H:%M:%S')
metered=raw[['Sub_metering_1','Sub_metering_2','Sub_metering_3']].sum(axis=1,min_count=3)
total=raw.Global_active_power*1000/60
Z=pd.DataFrame({'metered':metered.to_numpy(),'total':total.to_numpy()},index=idx).sort_index()
# Require complete 60-minute hours. Use hourly aggregate nonnegative remainder, Wh.
Y=Z.resample('h').sum(min_count=60); Y['unmetered']=Y.total-Y.metered
Y.loc[Y.unmetered<0,['metered','unmetered']]=np.nan
Y=Y[['metered','unmetered']]
X=[]; B=[]; times=[]
for t in pd.date_range(Y.index.min().normalize(),Y.index.max(),freq='4h'):
    i=pd.date_range(t,periods=4,freq='h'); a=Y.reindex(i).to_numpy(); b=Y.reindex(i-pd.Timedelta(days=1)).to_numpy(); c=Y.reindex(i-pd.Timedelta(days=7)).to_numpy()
    if not np.isfinite(np.r_[a.ravel(),b.ravel(),c.ravel()]).all(): continue
    X.append(np.r_[b.ravel(),c.ravel(),np.sin(2*np.pi*t.hour/24),np.cos(2*np.pi*t.hour/24),np.sin(2*np.pi*t.dayofweek/7),np.cos(2*np.pi*t.dayofweek/7),np.sin(2*np.pi*t.dayofyear/365.25),np.cos(2*np.pi*t.dayofyear/365.25),(t-Y.index.min()).days]); B.append(a.ravel()); times.append(t)
X=np.array(X); B=np.array(B); n=len(B); a=int(.6*n); b=int(.8*n)
S=pd.read_csv(R/'aggregation_matrix.csv',index_col=0).to_numpy(); YA=B@S.T
preds=[]
for j in range(len(S)):
    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,random_state=11).fit(X[:a],YA[:a,j])
    preds.append(model.predict(X[a:]))
F=np.maximum(np.array(preds).T,0); V=F[:b-a]; F=F[b-a:]; truth=B[b:]
scale=np.maximum(np.sqrt(np.mean((V-YA[a:b])**2,axis=0)),1); cov=np.cov((V-YA[a:b]).T); cov=.7*cov+.3*np.diag(np.diag(cov))+np.eye(len(S))
np.savez_compressed(R/'household_forecasts.npz',F=F,truth=truth,scale=scale,cov=cov,S=S)
meta=dict(raw_rows=len(raw),blocks=n,train=a,validation=b-a,test=n-b,test_start=str(times[b]),test_end=str(times[-1]),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),units='Wh',target='hourly submetered energy plus residual active energy',base_bottom_mae=float(np.abs(F[:,:8]-truth).mean()))
(R/'household_metadata.json').write_text(json.dumps(meta,indent=2)); print(meta,flush=True)
