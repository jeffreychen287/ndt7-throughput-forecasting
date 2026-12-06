import hashlib,json
from pathlib import Path
import pandas as pd,numpy as np
F=Path(__file__).resolve().parent;R=F.parent
j=list(json.loads((R/'ACN_Project/budget_ledger.json').read_text())['jobs'].values());total=0;rows=[]
for entry in sorted((e for e in j if e['tag'].startswith('upload-')),key=lambda e:e['date']):
 assert entry['state']=='complete'
 path=R/'ACN_Project/extracts'/entry['tag']/(entry['date']+'.jsonl')
 assert entry['output_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
 cap=entry['reserved_bytes'];b=entry['billed_bytes'];assert b<=cap<=21500907520-total
 total+=b
 rows.append(dict(date=entry['date'],job=entry['job_id'],estimate=entry['estimated_bytes'],cap=cap,billed=b,cumulative_upload=total,remaining=21500907520-total))
assert len(rows)==10 and sum(e['billed_bytes'] for e in j)==178499092480+total
pd.DataFrame(rows).to_csv(F/'upload_billing.csv',index=False)
g=pd.read_parquet(F/'upload_predictions.parquet');c=pd.read_csv(F/'upload_counts.csv')
assert len(c)==50 and len(g)==c.windows.sum() and g.id.nunique()==c.usable.sum() and c.downloaded.sum()<=10000
assert np.isfinite(g[['target','mean','persistence','forest','transformer']]).all().all() and not g.duplicated(['id','t_anchor']).any()
errors=pd.DataFrame({n:abs(g[n]-g.target) for n in ['mean','persistence','forest','transformer']}).groupby([g.date,g.id]).mean()
dates=errors.groupby(level=0).sum();counts=errors.groupby(level=0).size().to_numpy()
i=np.random.default_rng(2025).integers(0,10,(5000,10));rows=[]
for name in ['forest','transformer']:
 for base in ['mean','persistence']:
    diff=(dates[base]-dates[name]).to_numpy()
    lo,hi=np.quantile(diff[i].sum(1)/counts[i].sum(1),[.025,.975])
    rows.append(dict(model=name,baseline=base,reduction=diff.sum()/counts.sum(),lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(F/'upload_paired.csv',index=False)
print('Billed',total,'remaining',21500907520-total)
print(c.groupby('asn').sum(numeric_only=True));print(pd.read_csv(F/'upload_exclusions.csv').groupby('reason').tests.sum())
print(pd.read_csv(F/'transfer_scores.csv').query("axis=='all'").to_string(index=False));print(rows)
