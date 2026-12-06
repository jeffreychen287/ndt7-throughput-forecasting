from pathlib import Path
import pandas as pd,numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
F=Path(__file__).resolve().parent;R=F.parent
plt.rcParams.update({'font.size':11,'figure.dpi':180,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):fig.tight_layout();fig.savefig(F/(name+'.png'),bbox_inches='tight');plt.close(fig)
g=pd.read_parquet(R/'ACN_Project/year/pred_mean.parquet');g=g[g.date=='2025-11-01']
uid=g.id.min();s=g[g.id==uid].sort_values('t_anchor');s.to_csv(F/'trace.csv',index=False)
fig,ax=plt.subplots(figsize=(6.4,2.8))
for k,label,c in [('last','Latest measured interval','#b75e21'),('pred','Past 1 s mean','#076c63'),('target','Next 1 s mean','#323c55')]:ax.plot(s.t_anchor,s[k],'.-',label=label,color=c)
ax.set(xlabel='Decision time (seconds into download)',ylabel='Throughput (Mbps)');ax.legend(fontsize=8);save(fig,'trace')
d=pd.read_csv(F/'departures.csv');fig,ax=plt.subplots(figsize=(6.4,2.8));i=np.arange(3)
ax.bar(i-.19,d.last_offset,.38,label='Latest interval',color='#bc783c');ax.bar(i+.19,d.future_offset,.38,label='Next 1 s mean',color='#14796e');ax.axhline(0,color='black',lw=.6);ax.set_xticks(i,['>20% below','Within 20%','>20% above']);ax.set(xlabel='Latest rate relative to trailing mean',ylabel='Offset from mean (Mbps)');ax.legend(fontsize=8);save(fig,'explanation')
p=pd.read_csv(F/'policies.csv').query("split=='test'");fig,ax=plt.subplots(figsize=(6.4,3))
for k,g in p.groupby('family'):
 g=g.sort_values('seconds');ax.plot(g.seconds,100*g.relative,'o-',label=k);z=g[g.chosen];ax.scatter(z.seconds,100*z.relative,facecolors='none',edgecolors='black',s=130)
ax.set(xlabel='Mean seconds saved per test',ylabel='Mean relative error (%)');ax.legend(fontsize=8);save(fig,'decision')
