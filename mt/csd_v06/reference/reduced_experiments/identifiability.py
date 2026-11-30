"""Construct an observationally equivalent synaptic attenuation mechanism."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from pulse_extended import run
rows=[]
for oxygen,tau in itertools.product([1.,.4],[180.,1260.]):
    kw=dict(dx=.4,dt=.1,T=3000.,adapt_tau=115.,adapt_threshold=.55,restore=.015,reservoir=.005,latch=True,mt_coupling=0.,oxygen=oxygen,mt_tau=tau,exponent=1.,syn_tau=tau)
    mt=run(**kw,mt_mode=1,syn_gain=0.)
    syn=run(**kw,mt_mode=0,syn_gain=.25)
    rows.append(dict(oxygen=oxygen,tau=tau,max_envelope_difference=np.max(np.abs(mt[9][:,9]-syn[9][:,9])),max_voltage_difference=np.max(np.abs(mt[9][:,2]-syn[9][:,2])),max_arrival_difference=np.max(np.abs(mt[1]-syn[1]))))
print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv(Path(__file__).parent/'identifiability.csv',index=False)
