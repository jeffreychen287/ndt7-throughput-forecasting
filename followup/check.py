from pathlib import Path
import numpy as np,pandas as pd,json
F=Path(__file__).resolve().parent
annual=pd.read_csv(F.parent/'ACN_Project/year/metrics.csv')
rows=[]
for model in ['forest','transformer']:
 ref=pd.read_parquet(F/f'masked_rate_{model}.parquet')
 for mode in ['masked_rate','rtt','retrans','both','rate']:
    g=pd.read_parquet(F/f'{mode}_{model}.parquet')
    assert g[['date','asn','id','t_anchor','target','cv']].equals(ref[['date','asn','id','t_anchor','target','cv']])
    if mode in ['both','rate']:
        study='matched_tcp' if mode=='both' else 'matched_rate'
        expected=annual.query("model==@model and study==@study and group=='all' and seed==0").iloc[0].mae
        assert abs(g.groupby('id').err.mean().mean()-expected)<.0001
    for group,mask in [('all',g.cv>=0),('low',g.cv<.25),('high',g.cv>=.25)]:
        h=g[mask];base=ref[mask]
        val=h.groupby('id').err.mean().mean();delta=val-base.groupby('id').err.mean().mean()
        rows.append((model,mode,group,len(h),h.id.nunique(),val,delta))
pd.DataFrame(rows,columns=['model','input_set','volatility','windows','tests','mae','delta_vs_fixed_width_rate']).to_csv(F/'incremental.csv',index=False)
p=pd.read_parquet(F/'policy_tests.parquet')
assert (p.seconds_saved>=0).all() and (p.loc[p.never,['ae','relative_error','seconds_saved']]==0).all().all()
assert not ((p.date.str[5:7]=='09')&(p.asn==6167)).any()
for _,g in p.groupby(['date','id']): assert len(g)==9
r=json.load(open(F/'upload_estimates.json'));assert len(r)==60
print('Matched keys, targets, annual reproduction, policy fallback, nine policies per test, and upload dry-run date counts verified.')
