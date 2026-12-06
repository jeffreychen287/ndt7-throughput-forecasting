"""Build exact-duration labels and causal features at observed snapshot times."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from collect import ROOT,sample_dates
from dataset import load_envelopes
import sys
sys.path.insert(0,str(ROOT.parent/'ndt-predict'))
from ndtpred.clean import clean_snapshots
OUT=ROOT/'year'
SOURCE=ROOT/'extracts/701-6167-7018-7922-21928'
def features(t,b,r,rtt,rv,i):
    # Explicitly slice every channel at the decision timestamp before interpolation.
    t,b,r,rtt,rv=[v[:i+1] for v in (t,b,r,rtt,rv)]
    grid=t[-1]+np.arange(-8,1)*.25
    db=np.diff(np.interp(grid,t,b)); dr=np.diff(np.interp(grid,t,r))
    last=np.searchsorted(t,grid[1:],side='right')-1
    X=np.stack([db*32e-6,dr/np.maximum(db+dr,1),rtt[last],rv[last],grid[1:]-t[last]],axis=1)
    finite=rtt[np.isfinite(rtt)]
    return X,finite.min() if len(finite) else np.nan,(b[-1]-b[-2])*8e-6/(t[-1]-t[-2])
def build(path):
    raw=load_envelopes([path]); info=raw.drop_duplicates('id').set_index('id')
    assert info.groupby('asn').size().to_dict()=={n:200 for n in [701,6167,7018,7922,21928]}
    assert (info.end_time>=info.test_time).all()
    for c in ['bytes_acked','tcp_elapsed_us','rtt_us','rttvar_us','bytes_retrans']:
        assert (raw[c].dropna()>=0).all()
    tests,exc,spacing=clean_snapshots(raw)
    X=[];Y=[];rows=[]
    for uid,ts in tests.items():
        t,b=ts.t,ts.bytes_acked
        for i in np.flatnonzero((t>=t[0]+2)&(t+2<=t[-1])):
            a=t[i]
            if np.any(np.diff(t)[(t[1:]>a-2)&(t[:-1]<a+2)]>1): continue
            x,m,last=features(t,b,ts.bytes_retrans,ts.rtt_ms,ts.rttvar_ms,i)
            h=np.array([.5,1,2]);Y.append((np.interp(a+h,t,b)-b[i])*8e-6/h)
            X.append(x);rows.append((uid,ts.asn,a,m,last))
    d=OUT/'cache'/path.stem;d.mkdir(exist_ok=True)
    np.save(d/'x.npy',np.array(X,dtype='f4'));np.save(d/'y.npy',np.array(Y,dtype='f4'))
    pd.DataFrame(rows,columns=['id','asn','t_anchor','rtt_min_sofar','last']).to_parquet(d/'meta.parquet')
    info[['asn','test_time','end_time','server_site']].to_parquet(d/'tests.parquet')
    (d/'audit.json').write_text(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),tests=len(info),clean=len(tests),usable=len(set(row[0] for row in rows)),windows=len(rows),snapshots=len(raw),exclusions=dict(zip(exc.reason,exc['count'])),gaps=int((spacing.dt_s>1).sum()))))
if __name__=='__main__':
    for month in range(1,13):
        for day in sample_dates(month):
            p=SOURCE/f'{day}.jsonl'
            while not p.exists():time.sleep(2)
            if not (OUT/'cache'/str(day)/'audit.json').exists():build(p)
            print(day,flush=True)
