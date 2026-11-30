import itertools, csv, time
from pathlib import Path
import numpy as np
from pulse_extended import run,metrics
P=Path(__file__).parent
rows=[]; start=time.time()
for a,th,r,reservoir,o in itertools.product([60.,115.,180.],[.55,.7],[0.,.005,.015],[0.,.002,.005],[1.,.4]):
    kw=dict(adapt_tau=a,adapt_threshold=th,restore=r,reservoir=reservoir,oxygen=o,dx=.4,dt=.1,T=1500.,latch=True,mt_tau=180 if o==1 else 1260)
    result=run(**kw); m=metrics(result,.4);tr=result[9];last=tr[tr[:,0]>=1300];stable=(len(last)>0 and np.max(last[:,12])<.05 and np.max(last[:,13])<6 and np.max(last[:,14])<-60 and np.max(last[:,15])<2.)
    row=dict(**kw,**m,stable=stable);rows.append(row)
    if stable and m['recruited']==1:print('PASS',a,th,r,reservoir,o,m['speed'],m['t_rep17'],m['final_max_ion_deviation'],flush=True)
with open(P/'extended_screen.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('seconds',time.time()-start)
