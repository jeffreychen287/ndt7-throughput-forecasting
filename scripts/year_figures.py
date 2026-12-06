from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];Y=R/'ACN_Project/year';F=R/'final';F.mkdir(exist_ok=True)
m=pd.read_csv(Y/'metrics.csv');d=pd.read_csv(Y/'days.csv')
names={'persistence':'Last interval','mean':'Trailing mean','forest':'Random forest','transformer':'Transformer'}
def primary(frame):return frame.query("L==1 and H==1 and seed==0 and study=='primary'")
p=primary(m);day=primary(d)
def boot(g,b):
 v=g.set_index('date').sort_index();w=b.set_index('date').sort_index()
 assert v.index.equals(w.index) and np.array_equal(v.n,w.n)
 i=np.random.default_rng(2025).integers(0,len(v),(5000,len(v)))
 diff=(v.total.to_numpy()-w.total.to_numpy())[i].sum(1)/v.n.to_numpy()[i].sum(1)
 return np.quantile(diff,[.025,.975])
stats=[]
for group in ['seen','held','all']:
 for name in names:
    g=day.query('group==@group and model==@name');b=day.query("group==@group and model=='mean'")
    lo,hi=boot(g,b)
    stats.append([group,name,(g.total.sum()-b.total.sum())/g.n.sum(),lo,hi])
pd.DataFrame(stats,columns=['group','model','delta_vs_mean','lo','hi']).to_csv(F/'paired_day_intervals.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
def finish(fig,name):
 fig.tight_layout();fig.savefig(F/(name+'.png'),bbox_inches='tight');plt.close(fig)
a=pd.DataFrame([dict(date=f.parent.name,**json.loads(f.read_text())) for f in sorted((Y/'cache').glob('*/audit.json'))])
fig,ax=plt.subplots(figsize=(7.6,2.5));ax.plot(pd.to_datetime(a.date),100*a.usable/a.tests,'o-',ms=3,color='#14786f');ax.set(ylabel='Tests with usable origins (%)',xlabel='Sample date in 2025');ax.grid(axis='y',alpha=.2);finish(fig,'eligibility')
fig,ax=plt.subplots(figsize=(7.6,2.8))
for i,g in enumerate(['seen','held']):
 v=p[p.group==g].set_index('model').loc[list(names)]
 ax.barh(np.arange(4)+.34*i,v.mae,.33,label=['Four training networks','Held-out AS6167'][i],color=['#177e75','#e69b52'][i])
ax.set_yticks(np.arange(4)+.17,list(names.values()));ax.invert_yaxis();ax.set_xlabel('Test-balanced MAE (Mbps)');ax.legend();finish(fig,'models')
s=m.query("study=='primary' and group=='all' and seed==0")
fig,axes=plt.subplots(1,2,figsize=(7.2,2.85))
for ax,name in zip(axes,['mean','transformer']):
 grid=s[s.model==name].pivot(index='L',columns='H',values='mae')
 ax.imshow(grid,cmap='Blues',vmin=0,vmax=s.mae.max());ax.set_xticks(range(3),grid.columns);ax.set_yticks(range(3),grid.index);ax.set(xlabel='Horizon (s)',ylabel='History (s)',title=names[name])
 for i in range(3):
  for j in range(3):ax.text(j,i,f'{grid.iloc[i,j]:.1f}',ha='center',va='center')
finish(fig,'horizons')
matched=m.query("study.str.startswith('matched') and L==1 and H==1",engine='python')
pivot=matched.pivot(index=['seed','model','group'],columns='study',values='mae').reset_index()
pivot['change']=pivot.matched_tcp-pivot.matched_rate;pivot.to_csv(F/'matched_tcp.csv',index=False)
intervals=[]
for (model,group),sub in d.query("seed==0 and L==1 and H==1 and study.str.startswith('matched')",engine='python').groupby(['model','group']):
 lo,hi=boot(sub[sub.study=='matched_tcp'],sub[sub.study=='matched_rate']);intervals.append((model,group,lo,hi))
pd.DataFrame(intervals,columns=['model','group','lo','hi']).to_csv(F/'tcp_day_intervals.csv',index=False)
parts=[]
for name in names:
 df=pd.read_parquet(Y/f'pred_{name}.parquet')
 for key,grp in [('elapsed',np.where(df.t_anchor<5,'<5 s','5 s or later')),('history CV',np.where(df.volatility<.25,'<0.25','0.25 or greater'))]:
  for label,g in df.groupby(grp):parts.append([name,key,label,len(g),g.groupby('id').err.mean().mean()])
pd.DataFrame(parts,columns=['model','axis','group','windows','mae']).to_csv(F/'phase_volatility.csv',index=False)
a.drop(columns='exclusions').to_csv(F/'daily_audit.csv',index=False)
gran=[]
for f in sorted((Y/'cache').glob('2025-1[12]-*/audit.json')):
 meta=pd.read_parquet(f.parent/'meta.parquet');xx=np.load(f.parent/'x.npy');yy=np.load(f.parent/'y.npy')[:,1]
 for label,pr in [('observed interval',meta['last']),('last 0.25s',xx[:,-1,0]),('last 0.5s',xx[:,-2:,0].mean(1))]:
    gran.extend((label,v) for v in np.abs(yy-pr).groupby(meta.id).mean()) if isinstance(pr,pd.Series) else gran.extend((label,v) for v in pd.Series(np.abs(yy-pr)).groupby(meta.id).mean())
pd.DataFrame(gran,columns=['history','mae']).groupby('history').mean().to_csv(F/'history_resolution.csv')
counts=[]
for path in sorted((Y/'cache').glob('*/meta.parquet')):
    meta=pd.read_parquet(path);tests=pd.read_parquet(path.parent/'tests.parquet')
    for asn,g in meta.groupby('asn'):
        counts.append(dict(date=path.parent.name,asn=asn,downloaded=int((tests.asn==asn).sum()),usable=g.id.nunique(),windows=len(g)))
pd.DataFrame(counts).to_csv(F/'network_date_audit.csv',index=False)
