"""Convergence, matched shams and repeat stimulation in an independent 1D fixed-ECS reduction."""
from pathlib import Path
import itertools
import pandas as pd
import numpy as np
from pulse_extended import run,metrics
P=Path(__file__).parent
base=dict(dx=.4,dt=.1,T=1500.,adapt_tau=115.,adapt_threshold=.55,restore=.015,reservoir=.005,latch=True,mt_mode=0)
rows=[]
for o,(dx,dt) in itertools.product([1.,.4],[(.4,.1),(.4,.05),(.2,.05)]):
    kw={**base,'oxygen':o,'dx':dx,'dt':dt}
    sham=run(**kw,stim=False,pert=.1)
    for stim,r in [(False,sham),(True,run(**kw))]:
        m=metrics(r,dx);tr=r[9];late=tr[tr[:,0]>=1300];arr=r[1];near=(np.arange(len(arr))*dx>=3.)&(np.arange(len(arr))*dx<=17.)
        ordered=bool(np.all(np.isfinite(arr[near])) and np.all(np.diff(arr[near])>0))
        err=np.max(np.abs(r[5]-sham[5]));rows.append(dict(**kw,stim=stim,**m,ordered=ordered,matched_sham_max_ion_difference=err,late_max_activation=late[:,12].max(),late_max_ke=late[:,13].max(),late_max_voltage=late[:,14].max()))
        print('convergence',o,dx,dt,stim,m['speed'],m['recovered'],err,ordered,flush=True)
pd.DataFrame(rows).to_csv(P/'convergence_and_shams.csv',index=False)
rows=[]
for o,second in itertools.product([1.,.4],[-1.,120.,240.,360.,480.,600.,900.,1200.]):
    kw={**base,'oxygen':o,'second':second,'T':max(1500.,second+900.)}
    r=run(**kw);m=metrics(r,kw['dx']);a=r[1];rep=r[2];a2=r[3];x=np.arange(len(a))*kw['dx'];src=np.abs(x-1.5)<=1.2;mid=(x>=3)&(x<=17)
    src_recovered=bool(second>=0 and np.all(np.isfinite(rep[src])) and np.max(rep[src])<second)
    ordered=bool(np.all(np.isfinite(a2[mid])) and np.all(np.diff(a2[mid])>0))
    confirmed=bool(src_recovered and ordered and np.isfinite(m['speed2']))
    rows.append(dict(**kw,**m,src_recovered=src_recovered,second_ordered=ordered,second_recruited=np.mean(np.isfinite(a2)),second_confirmed=confirmed))
    print('second',o,second,src_recovered,ordered,m['speed2'],flush=True)
pd.DataFrame(rows).to_csv(P/'paired_pulses.csv',index=False)
