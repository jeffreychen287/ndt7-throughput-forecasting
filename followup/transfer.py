"""Replicate seed-zero frozen download fit, check reference predictions, then transfer."""
import json,sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd,torch
F=Path(__file__).resolve().parent;R=F.parent
sys.path.insert(0,str(R/'ACN_Project'))
from year_windows import features,clean_snapshots,OUT
from dataset import load_envelopes
from collect import ROOT,sample_dates
from ndtpred import models as M
torch.set_num_threads(3)
ds=sorted((OUT/'cache').glob('*/meta.parquet'));assert len(ds)==60
meta=pd.concat([pd.read_parquet(p).assign(date=p.parent.name) for p in ds],ignore_index=True)
x=np.concatenate([np.load(p.parent/'x.npy')[:,-4:] for p in ds]);y=np.concatenate([np.load(p.parent/'y.npy')[:,1] for p in ds])
month=pd.to_datetime(meta.date).dt.month;seen=meta.asn!=6167
rng=np.random.default_rng(0);tr=rng.choice(np.flatnonzero(seen&(month<=8)),30000,replace=False);va=rng.choice(np.flatnonzero(seen&(month==9)),8000,replace=False);te=np.flatnonzero(month>=11)
models={};replay={}
for name in ['forest','transformer']:
 model=M.RFModel(features='rate',seed=0) if name=='forest' else M.TransformerModel(features='rate',seed=0,epochs=12,patience=3)
 model.fit(x[tr],meta.iloc[tr],y[tr],x[va],meta.iloc[va],y[va]);models[name]=model
 saved=pd.read_parquet(OUT/f'pred_{name}.parquet')
 assert meta.iloc[te][['id','t_anchor']].reset_index(drop=True).equals(saved[['id','t_anchor']].reset_index(drop=True))
 restored=model.predict(x[te],meta.iloc[te]);np.testing.assert_allclose(restored,saved.pred,rtol=1e-5,atol=.002)
 replay[name]=float(abs(restored-saved.pred).max())
(F/'upload_fit_check.json').write_text(json.dumps(replay,indent=2))
dates=[str(d) for m in [11,12] for d in sample_dates(m)]
src=ROOT/'extracts/upload-701-6167-7018-7922-21928'
allids=set();cov=[];exclusions=[];rows=[];X=[];Y=[]
for date in dates:
 p=src/(date+'.jsonl')
 if not p.exists():raise SystemExit('Collection not yet complete: '+date)
 # Schema adapter only: preserve the receiver-counter values and raw envelopes on disk.
 with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'input.jsonl'
    with path.open('w') as out:
     for line in p.open():
      row=json.loads(line);u=json.loads(row['payload'])['Upload'];uid=u['UUID'];assert uid not in allids;allids.add(uid)
      for s in u['ServerMeasurements']:
       tcp=s['TCPInfo'];tcp['BytesAcked']=tcp.pop('BytesReceived')
      row['payload']={'Download':u};out.write(json.dumps(row)+'\n')
    raw=load_envelopes([path])
 for asn,g in raw.groupby('asn'):
    tests,exc,_=clean_snapshots(g);start=len(rows);usable=0
    for uid,ts in tests.items():
     t,b=ts.t,ts.bytes_acked;before=len(rows)
     for i in np.flatnonzero((t>=t[0]+2)&(t+2<=t[-1])):
      a=t[i]
      if np.any(np.diff(t)[(t[1:]>a-2)&(t[:-1]<a+2)]>1):continue
      hist,m,last=features(t,b,ts.bytes_retrans,ts.rtt_ms,ts.rttvar_ms,i)
      X.append(hist[-4:]);Y.append((np.interp(a+1,t,b)-b[i])*8e-6)
      rows.append((date,asn,uid,a,m,last))
     usable+=len(rows)>before
    cov.append((date,asn,g.id.nunique(),len(tests),usable,len(rows)-start))
    for z in exc.itertuples():
     if z.reason not in ['kept','input_tests']:exclusions.append((date,asn,z.reason,z.count))
    exclusions.append((date,asn,'clean_no_common_origin',len(tests)-usable))
coverage=pd.DataFrame(cov,columns=['date','asn','downloaded','clean','usable','windows']);coverage.to_csv(F/'upload_counts.csv',index=False)
pd.DataFrame(exclusions,columns=['date','asn','reason','tests']).to_csv(F/'upload_exclusions.csv',index=False)
u=pd.DataFrame(rows,columns=['date','asn','id','t_anchor','rtt_min_sofar','last']);xx=np.array(X,dtype='f4');u['target']=np.array(Y,dtype='f4');u['mean']=M.trailing_mean(xx);u['persistence']=u['last']
for n,model in models.items():u[n]=model.predict(xx,u)
u.to_parquet(F/'upload_predictions.parquet')
down=pd.read_parquet(OUT/'pred_mean.parquet')[['date','asn','id','t_anchor','target','pred']].rename(columns={'pred':'mean'})
for n in ['forest','transformer','persistence']:
 d=pd.read_parquet(OUT/f'pred_{n}.parquet')
 assert down[['date','asn','id','t_anchor']].equals(d[['date','asn','id','t_anchor']])
 down[n]=d.pred
scores=[]
for direction,g in [('download',down),('upload',u)]:
 for n in ['mean','persistence','forest','transformer']:
    g[n+'_ae']=(g[n]-g.target).abs()
 errcols=[n+'_ae' for n in ['mean','persistence','forest','transformer']]
 for axis,groups in [('all',[('all',g)]),('asn',g.groupby('asn')),('date',g.groupby('date')),('date_asn',g.groupby(['date','asn']))]:
    for k,h in groups:
     score=h.groupby('id')[errcols].mean().mean().to_dict()
     scores.append(dict(direction=direction,axis=axis,group=str(k),tests=h.id.nunique(),windows=len(h),**score))
pd.DataFrame(scores).to_csv(F/'transfer_scores.csv',index=False)
