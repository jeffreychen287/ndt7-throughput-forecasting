import numpy as np,pandas as pd
from year_windows import features
from ndtpred.models import seq_features,global_features
t=np.array([0,.3,.7,.95,1.25,1.5,1.87,2.22,2.5,2.83,3.1])
i=7
channels=[t,np.cumsum(10**5*(1+np.arange(len(t)))),np.arange(len(t))*10.,t+1,t+2]
def inputs(v):
 x,m,last=features(*v,i)
 meta=pd.DataFrame([dict(rtt_min_sofar=m,t_anchor=v[0][i])])
 arrays=[x,np.array([m,last])]
 for mode in ['all','rate']:
    arrays.extend([seq_features(x[None],meta,mode),global_features(x[None],meta,mode)])
 return arrays
a=inputs(channels)
for v in [[q[:i+1] for q in channels],[np.r_[q[:i+1],100*q[i+1:]+10] for q in channels]]:
 for original,changed in zip(a,inputs(v)):np.testing.assert_array_equal(original,changed)
assert a[0][-1,0]==np.float64((channels[1][i]-np.interp(t[i]-.25,t[:i+1],channels[1][:i+1]))*32e-6)
print('Boundary, prefix truncation, future perturbation, metadata, both feature encoders and persistence passed.')
