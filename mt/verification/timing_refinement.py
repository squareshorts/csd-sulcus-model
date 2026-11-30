"""Verify native-step transit times and compare strong feedback across meshes."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'csd_v06/results/v07'

def native_transit(row):
    with np.load(R/(row['name']+'.npz')) as a:
        t=a['full_probe_times']; v=a['full_probe_voltage']; first=[]
        for j in (1,2,3,4):
            ix=np.flatnonzero((t[1:]>=.5)&(v[:-1,j]<-28)&(v[1:,j]>=-28))+1
            assert len(ix), (row['name'],j)
            k=ix[0]; first.append(t[k-1]+(t[k]-t[k-1])*(-28-v[k-1,j])/(v[k,j]-v[k-1,j]))
        assert np.all(np.diff(first)>0),row['name']
        transit=first[2]-first[0]
        assert abs(transit-row.transit_interp)<1e-8,row['name']
        return transit

def main():
    p=pd.read_csv(R/'priority.csv'); c=pd.read_csv(R/'paired_refinement.csv'); f=pd.read_csv(R/'timing_refinement.csv')
    assert len(f)==10 and f.status.eq('ok').all() and f.ordered_interp.all()
    assert set(zip(f.nx,f.ny,f.delay))=={(nx,ny,d) for nx,ny in [(33,41),(45,61)] for d in [0,5,10,15,30]}
    rows=[]
    for nx,ny in [(23,21),(33,41),(45,61)]:
        if nx==23:
            ref=p[p['mode']=='intact'].iloc[0]; cases=p[(p['mode']=='dynamic')&(p.strength==4)]
        else:
            ref=c[(c.nx==nx)&(c.ny==ny)&(c.dt==.05)&(c['mode']=='intact')].iloc[0]; cases=f[(f.nx==nx)&(f.ny==ny)]
        reference=native_transit(ref)
        for _,r in cases.iterrows():
            for key in ['nx','ny','dt','depth','sigma','depth_scale','oxygen','gain','distance_norm','sham','D','restore','reservoir','adapt','duration','k_depol']:
                assert r[key]==ref[key],(r['name'],key)
            transit=native_transit(r)
            rows.append(dict(nx=nx,ny=ny,dt=r["dt"],delay=r.delay,strength=r.strength,duration=r.duration,transit_s=transit,intact_transit_s=reference,delta_s=transit-reference,slowing_pct=100*(1-reference/transit),recruited=r.recruited,recovered=r.recovered,max_mass_balance_relative_error=r.max_mass_balance_relative_error))
    d=pd.DataFrame(rows).sort_values(['nx','delay']);d.to_csv(ROOT/'verification/timing_refinement_pairs.csv',index=False)
    print(d.to_string(index=False));print(d.pivot(index='nx',columns='delay',values='slowing_pct').to_string());print('Refined recruitment and recovery ranges:',f.recruited.min(),f.recruited.max(),f.recovered.min(),f.recovered.max());print('Refined maximum ion residual:',f.max_mass_balance_relative_error.max())
if __name__=='__main__':main()
