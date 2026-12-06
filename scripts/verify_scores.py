"""Audit saved primary predictions and paired scoring denominators independently."""
import json
from pathlib import Path
import numpy as np,pandas as pd
Y=Path(__file__).resolve().parents[1]/'ACN_Project/year'
metrics=pd.read_csv(Y/'metrics.csv')
primary=metrics.query("study=='primary' and L==1 and H==1 and seed==0")
ref=None
for model in ['persistence','mean','forest','transformer']:
 g=pd.read_parquet(Y/f'pred_{model}.parquet')
 key=pd.MultiIndex.from_frame(g[['id','t_anchor']]);assert key.is_unique
 if ref is None:ref=key
 else:assert ref.equals(key)
 for group,subset in [('all',g),('seen',g[g.asn!=6167]),('held',g[g.asn==6167])]:
    row=primary.query('model==@model and group==@group').iloc[0]
    assert len(subset)==row.windows and subset.id.nunique()==row.tests
    error=np.abs(subset.target.to_numpy(dtype=float)-subset.pred.to_numpy(dtype=float))
    mae=pd.Series(error).groupby(subset.id.to_numpy()).mean().mean()
    np.testing.assert_allclose(mae,row.mae,rtol=1e-6)
 assert set(pd.to_datetime(g.date).dt.month)=={11,12}
match=metrics[metrics.study.str.startswith('matched')]
for keys,pair in match.groupby(['seed','model','group']):
 assert len(pair)==2 and pair.tests.nunique()==pair.windows.nunique()==1
 if keys[1] in ['persistence','mean']:assert pair.mae.nunique()==1
assert len(metrics)==17*4*3
print('Passed 12 independent primary MAE/denominator checks, all primary origin keys, matched counts and baseline parity, 204 metric rows.')
