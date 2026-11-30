"""Conditional structural versus synaptic attenuation and oxygen intervention.
These experiments do not identify the physiological observation law.
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from pulse_extended import run,metrics
P=Path(__file__).parent
base=dict(dx=.4,dt=.1,T=3000.,adapt_tau=115.,adapt_threshold=.55,restore=.015,reservoir=.005,latch=True,mt_coupling=0.)
rows=[]; traces=[]
for o,tau,cond in itertools.product([1.,.4],[180.,1260.],['intact','structural','synaptic','combined','structural_null']):
    mtmode=0 if cond in ['intact','synaptic'] else 1
    exp=0. if cond=='structural_null' else 1.5
    syn=.25 if cond in ['synaptic','combined'] else 0.
    kw={**base,'oxygen':o,'mt_tau':tau,'mt_mode':mtmode,'exponent':exp,'syn_gain':syn,'syn_tau':180.}
    r=run(**kw);m=metrics(r,kw['dx']);tr=r[9];t=tr[:,0];obs=tr[:,9];idx=np.nanargmin(obs);nadir=obs[idx];rep=r[2][int(round(10/kw['dx']))];later=np.where((np.arange(len(t))>idx)&(obs>=nadir+.5*(1-nadir)))[0]
    t50=t[later[0]]-t[idx] if len(later) and nadir<.999 else np.nan
    e_rep=np.interp(rep,t,obs);rows.append(dict(condition=cond,**kw,**m,nadir=nadir,local_repolarization=rep,envelope_at_repolarization=e_rep,t50=t50)); traces.extend(dict(condition=cond,oxygen=o,mt_tau=tau,time=row[0],vm=row[2],ke=row[4],mt=row[7],syn=row[8],envelope=row[9]) for row in tr[::5]); print(o,tau,cond,m['speed'],nadir,e_rep,t50,flush=True)
pd.DataFrame(rows).to_csv(P/'observation_falsification.csv',index=False);pd.DataFrame(traces).to_csv(P/'observation_traces.csv.gz',index=False)
