from pathlib import Path
import sys,resource,time
import numpy as np,pandas as pd,torch
F=Path(__file__).resolve().parent;R=F.parent;sys.path.insert(0,str(R/'ndt-predict'))
from ndtpred import models as M
torch.set_num_threads(3)
ds=[p.parent for p in sorted((R/'ACN_Project/year/cache').glob('*/audit.json')) if p.parent.name[-2:] in ('01','15')]
meta=pd.concat([pd.read_parquet(d/'meta.parquet').assign(date=d.name) for d in ds],ignore_index=True)
x=np.concatenate([np.load(d/'x.npy')[:,-4:] for d in ds]);y=np.concatenate([np.load(d/'y.npy')[:,1] for d in ds])
month=pd.to_datetime(meta.date).dt.month;seen=meta.asn!=6167;rng=np.random.default_rng(0)
tr=rng.choice(np.flatnonzero(seen&(month<=8)),30000,replace=False);va=rng.choice(np.flatnonzero(seen&(month==9)),8000,replace=False);te=np.flatnonzero(month>=11)
out=[]
for mode in ['masked_rate']:
 z=x.copy();m=meta.copy()
 if mode in ('rtt','masked_rate'):z[:,:,1]=0
 if mode in ('retrans','masked_rate'):z[:,:,2:4]=1;m['rtt_min_sofar']=1
 for name in ['forest','transformer']:
    feats='rate' if mode=='rate' else 'all'
    model=M.RFModel(features=feats,seed=0) if name=='forest' else M.TransformerModel(features=feats,seed=0,epochs=12,patience=3)
    t=time.perf_counter();model.fit(z[tr],m.iloc[tr],y[tr],z[va],m.iloc[va],y[va]);pred=model.predict(z[te],m.iloc[te])
    g=m.iloc[te][['id','date','asn','t_anchor']].copy();g['pred']=pred;g['target']=y[te];g['err']=abs(pred-y[te]);g['cv']=x[te,:,0].std(1)/np.maximum(.1,x[te,:,0].mean(1));g.to_parquet(F/f'{mode}_{name}.parquet')
    for grp,sub in [('all',g),('low',g[g.cv<.25]),('high',g[g.cv>=.25])]:
        out.append(dict(model=name,features=mode,cv=grp,tests=sub.id.nunique(),windows=len(sub),mae=sub.groupby('id').err.mean().mean(),seconds=time.perf_counter()-t,process_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    pd.DataFrame(out).to_csv(F/'matched_control.csv',index=False)
