"""Frozen chronological study. Fit/tune/calibrate on seen ASNs only."""
import json,time
import numpy as np,pandas as pd,torch
from year_windows import OUT
from ndtpred import models as M
from sklearn.metrics import average_precision_score
torch.set_num_threads(3)
dirs=sorted((OUT/'cache').glob('*/audit.json'));assert len(dirs)==60
dates=[p.parent for p in dirs]
tests=pd.concat([pd.read_parquet(d/'tests.parquet').assign(date=d.name) for d in dates])
assert tests.index.is_unique
for a,b in [(8,9),(9,10),(10,11)]:
    assert tests[tests.test_time.dt.month<=a].end_time.max()<tests[tests.test_time.dt.month==b].test_time.min()
meta=pd.concat([pd.read_parquet(d/'meta.parquet').assign(date=d.name) for d in dates],ignore_index=True)
x=np.concatenate([np.load(d/'x.npy') for d in dates]);y=np.concatenate([np.load(d/'y.npy') for d in dates])
m=pd.to_datetime(meta.date).dt.month.to_numpy(); matched=pd.to_datetime(meta.date).dt.day.isin([1,15]).to_numpy()
seen=(meta.asn!=6167).to_numpy()
rows=[];dayrows=[]
def evalrun(label,L,H,seed,mode):
    cohort=matched if label.startswith('matched') else np.ones(len(m),bool)
    train=np.flatnonzero(cohort&seen&(m<=8)); val=np.flatnonzero(cohort&seen&(m==9));cal=np.flatnonzero(cohort&seen&(m==10));test=np.flatnonzero(cohort&(m>=11))
    # Seeded subsets identical across feature variants; all eligible test windows scored.
    rng=np.random.default_rng(seed)
    train=rng.choice(train,min(30000,len(train)),replace=False)
    val=rng.choice(val,min(8000,len(val)),replace=False)
    hi=[.5,1,2].index(H);xx=x[:,-int(4*L):]; yy=y[:,hi]
    def params(i): return xx[i],meta.iloc[i],yy[i]
    predictions={}
    for name in ['persistence','mean','forest','transformer']:
        start=time.perf_counter()
        if name in ['persistence','mean']:
            def predict(i):return meta['last'].to_numpy()[i] if name=='persistence' else M.trailing_mean(xx[i])
        else:
            mdl=M.RFModel(features=mode,seed=seed) if name=='forest' else M.TransformerModel(features=mode,seed=seed,epochs=12,patience=3)
            mdl.fit(*params(train),*params(val))
            def predict(i):return mdl.predict(xx[i],meta.iloc[i])
        pc=predict(cal);p=predict(test); elapsed=time.perf_counter()-start
        q=np.quantile(np.abs(yy[cal]-pc),min(1,np.ceil(.9*(len(cal)+1))/len(cal)),method='higher')
        df=meta.iloc[test][['id','date','asn','last','t_anchor']].copy()
        df['err']=np.abs(p-yy[test]);df['covered']=df.err<=q
        df['drop']=yy[test]<=.8*df['last'];df['score']=1-p/np.maximum(.1,df['last'])
        for grp,g in [('seen',df[df.asn!=6167]),('held',df[df.asn==6167]),('all',df)]:
            means=g.groupby(['date','id']).err.mean()
            rows.append(dict(study=label,L=L,H=H,seed=seed,model=name,group=grp,mae=means.mean(),median=g.err.median(),p90=g.err.quantile(.9),coverage=g.covered.mean(),radius=q,ap=average_precision_score(g['drop'],g.score),prevalence=g['drop'].mean(),tests=len(means),windows=len(g),seconds=elapsed))
            for date,v in means.groupby(level=0):dayrows.append(dict(study=label,L=L,H=H,seed=seed,model=name,group=grp,date=date,total=v.sum(),n=len(v)))
        if label=='primary' and L==H==1 and seed==0:
            df.assign(pred=p,target=yy[test],volatility=xx[test,:,0].std(1)/np.maximum(.1,xx[test,:,0].mean(1))).to_parquet(OUT/f'pred_{name}.parquet')
        pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(dayrows).to_csv(OUT/'days.csv',index=False)
    print(label,L,H,seed,flush=True)
for seed in (0,1,2):
 for label,mode in [('primary','rate'),('matched_rate','rate'),('matched_tcp','all')]:evalrun(label,1,1,seed,mode)
for L in (.5,1,2):
 for H in (.5,1,2):
    if (L,H)!=(1,1):evalrun('primary',L,H,0,'rate')
