from pathlib import Path
import json,numpy as np,pandas as pd
F=Path(__file__).resolve().parent;R=F.parent;Y=R/'ACN_Project/year';raw=R/'ACN_Project/extracts/701-6167-7018-7922-21928'
mean=pd.read_parquet(Y/'pred_mean.parquet').reset_index(drop=True);mean['departure']=(mean['last']-mean.pred)/mean.pred.clip(lower=1)
mean['bin']=pd.cut(mean.departure,[-np.inf,-.2,.2,np.inf],labels=['below','near','above'],include_lowest=True)
mean['future_offset']=mean.target-mean.pred;mean['last_offset']=mean['last']-mean.pred;mean['smoothing_gain']=(mean['last']-mean.target).abs()-mean.err
mean['toward']=((mean.target-mean['last'])*mean.last_offset<0).astype(float)
rows=[]
for label,g in mean.groupby('bin',observed=True):
 rows.append(dict(bin=label,tests=g.id.nunique(),windows=len(g),**g.groupby('id')[['last_offset','future_offset','smoothing_gain','toward']].mean().mean().to_dict()))
pd.DataFrame(rows).to_csv(F/'departures.csv',index=False)
strata=[]
for model in ['persistence','mean','forest','transformer']:
 g=pd.read_parquet(Y/f'pred_{model}.parquet').reset_index(drop=True)
 assert mean[['id','t_anchor']].equals(g[['id','t_anchor']]);g['scaled']=g.err/mean.pred.clip(lower=1)
 for axis,key in [('asn',g.asn),('month',g.date.str[:7]),('phase',np.where(g.t_anchor<5,'early','later')),('overall',['all']*len(g))]:
    for k,h in g.groupby(key):strata.append(dict(model=model,axis=axis,level=k,tests=h.id.nunique(),windows=len(h),**h.groupby('id')[['err','scaled']].mean().mean().to_dict()))
pd.DataFrame(strata).to_csv(F/'strata.csv',index=False)
byid={k:v for k,v in mean.groupby('id')};rows=[]
for p in sorted(raw.glob('2025-1[12]*')):
 for line in p.open():
    d=json.loads(json.loads(line)['payload'])['Download'];uid=d['UUID']
    if uid not in byid:continue
    s=d['ServerMeasurements'];t=np.array([float(z['TCPInfo']['ElapsedTime']) for z in s])/1e6;b=np.array([float(z['TCPInfo']['BytesAcked']) for z in s])*8e-6
    keep=np.r_[np.diff(t)>0,True];t,b=t[keep],b[keep]
    for g in byid[uid].itertuples():
     i=np.searchsorted(t,g.t_anchor);assert t[i]==g.t_anchor
     ix=np.arange(i,-1,-2)[::-1];tt,bb=t[ix],b[ix];bound=t[i]-1
     if tt[0]>bound or np.any(np.diff(tt)[tt[1:]>bound]>1):continue
     pred=[g.last,g.pred,(bb[-1]-bb[-2])/(tt[-1]-tt[-2]),bb[-1]-np.interp(bound,tt,bb)]
     rows.append((uid,g.t_anchor,g.target,*pred))
g=pd.DataFrame(rows,columns=['id','anchor','target','full_last','full_mean','thin_last','thin_mean']);g.to_parquet(F/'thin_origins.parquet')
pd.DataFrame([dict(method=k,tests=g.id.nunique(),windows=len(g),mae=(g[k]-g.target).abs().groupby(g.id).mean().mean()) for k in g.columns[3:]]).to_csv(F/'thinning.csv',index=False)
