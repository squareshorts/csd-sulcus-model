from pathlib import Path
import pandas as pd,numpy as np
from pulse_extended import run,metrics
rows=[]
for dx,dt in [(.2,.025),(.1,.0125)]:
    # explicit dt reduced approximately as dx^2 for spatial refinement
    kw=dict(dx=dx,dt=dt,T=650.,adapt_tau=115.,adapt_threshold=.55,restore=.015,reservoir=.005,latch=True,mt_mode=0)
    r=run(**kw);m=metrics(r,dx);x=np.arange(len(r[1]))*dx;ix=(x>=3)&(x<=17);row=dict(**kw,**m,ordered=bool(np.all(np.isfinite(r[1][ix])) and np.all(np.diff(r[1][ix])>0)));rows.append(row);print(dx,dt,m['speed'],m['recruited'],m['recovered'],flush=True)
    pd.DataFrame(rows).to_csv(Path(__file__).parent/'fine_grid.csv',index=False)
