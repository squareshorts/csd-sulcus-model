from pathlib import Path
import numpy as np, pandas as pd
root=Path(__file__).resolve().parent
for file,folder,count in [('compression_raw/all_runs.csv','compression_raw',30),('sources.csv','raw',9)]:
 d=pd.read_csv(root/file)
 assert len(d)==count and d.name.is_unique and (d.status=='ok').all()
 assert d.max_mass_balance_relative_error.max()<5e-14
 for row in d.itertuples():
  with np.load(root/folder/(row.name+'.npz')) as z:
   a=z['arrivals'];r=z['recovery']
   if row.sham:
    assert not np.isfinite(a).any()
    continue
   assert np.isfinite(a).all() and np.isfinite(r).all() and (r>=a).all()
   assert row.ordered_interp
   t=z['full_probe_times'];v=z['full_probe_voltage']
   assert v.shape==(len(t),5)
   times=[]
   for j in [1,3]:
    k=int(round(a[z['probes'][j]]/row.dt))
    x,y=v[k-1:k+1,j]
    assert x< -28<=y
    times.append(t[k-1]+(-28-x)/(y-x)*row.dt)
   assert abs(times[1]-times[0]-row.transit_interp)<1e-8
 print(count,'runs verified')
 if count==30:
  for reg,b in d.groupby('regime'):
   ref=b[(~b.sham)&(b['mode']=='intact')].speed_interp.item()
   s=b[b['mode']=='dynamic']
   np.testing.assert_allclose(s.slowing_pct,100*(1-s.speed_interp/ref),atol=1e-10)
 else:
  q=d.set_index('name').transit_interp
  for u,v in [('cal','original'),('pump','pump'),('total','total')]:
   print(v,q[u+'_intact']-q[v+'_dipole_only'])
e=pd.read_csv(root/'population_electrodes.csv')
assert len(e)==120
print(e.min_141.agg(['min','max']))
