from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.linear_model import LinearRegression
F=Path(__file__).resolve().parent;R=F.parent;D=R/'ACN_Project/extracts/701-6167-7018-7922-21928'
def traces(p):
 for line in p.open():
    row=json.loads(line);d=json.loads(row['payload'])['Download'];s=d['ServerMeasurements']
    t=np.array([float(v['TCPInfo']['ElapsedTime']) for v in s])*1e-6;b=np.array([float(v['TCPInfo']['BytesAcked']) for v in s])*8e-6
    if np.any(np.diff(t)<0) or np.any(np.diff(b)<0):continue
    keep=np.r_[np.diff(t)>0,True];t=t[keep];b=b[keep]
    if len(t)<2 or b[-1]<=b[0]:continue
    yield d['UUID'],row['asn'],t-t[0],b-b[0]
def inputs(t,b):
 i=np.flatnonzero(t>=2);a=t[i]
 # a-1 is strictly before a, and a is an actual retained measurement.
 return i,np.stack([np.diff(b)[i-1]/np.diff(t)[i-1],b[i]-np.interp(a-1,t,b),b[i]/a],axis=1)
train=[]
for p in sorted(D.glob('2025-0[1-8]*')):
 for uid,asn,t,b in traces(p):
    if asn==6167:continue
    i,x=inputs(t,b);ok=t[i]+1<=t[-1]
    if ok.any():train.append(np.column_stack([x[ok],np.interp(t[i[ok]]+1,t,b)-b[i[ok]]]))
a=np.concatenate(train);a=a[np.random.default_rng(0).choice(len(a),min(len(a),30000),replace=False)];model=LinearRegression().fit(a[:,:3],a[:,3]);del train
rows=[]
for p in sorted(D.glob('*.jsonl')):
 month=int(p.stem[5:7])
 if month not in [9,11,12]:continue
 for uid,asn,t,b in traces(p):
    if month==9 and asn==6167:continue
    i,x=inputs(t,b);fc=model.predict(x) if len(i) else np.array([]);den=np.maximum(x[:,2],1e-8)
    stab=abs(x[:,1]-x[:,2])/den;fdev=abs(fc-x[:,2])/den
    for family,grid in [('fixed',[3,5,7]),('stable',[.03,.08,.15]),('forecast',[.03,.08,.15])]:
     for v in grid:
      mask=t[i]>=v if family=='fixed' else (stab<=v) if family=='stable' else (stab<=v)&(fdev<=v)
      hit=i[mask];j=hit[0] if len(hit) else len(t)-1
      ref=b[-1]/t[-1];err=abs(b[j]/t[j]-ref)
      rows.append((p.stem,uid,asn,family,v,t[-1]-t[j],(t[-1]-t[j])/t[-1],err,err/ref,j==len(t)-1))
g=pd.DataFrame(rows,columns=['date','id','asn','family','setting','seconds_saved','fraction_saved','ae','relative_error','never'])
g.to_parquet(F/'policy_tests.parquet');g['split']=np.where(g.date.str[5:7]=='09','development','test')
res=g.groupby(['split','family','setting']).agg(tests=('id','size'),seconds=('seconds_saved','mean'),fraction=('fraction_saved','mean'),mae=('ae','mean'),relative=('relative_error','mean'),p90=('relative_error',lambda v:v.quantile(.9)),never=('never','sum')).reset_index()
res['chosen']=False
for family,h in res[res.split=='development'].groupby('family'):
 valid=h[h.relative<=.05];v=(valid.sort_values('seconds',ascending=False) if len(valid) else h.sort_values('relative')).iloc[0].setting
 res.loc[(res.family==family)&(res.setting==v),'chosen']=True
res.to_csv(F/'policies.csv',index=False)
