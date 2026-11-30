"""Reproduce additional elapsed-time and coherence sensitivity measurements.
All inputs are archived numerical arrays or tables. No simulations are modified.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'csd_v06/results/v07'
OUT=ROOT/'verification'

def main():
    p=pd.read_csv(R/'priority.csv'); rows=[]
    for _,row in p.iterrows():
        with np.load(R/(row['name']+'.npz')) as a:
            t=a['times']; m=a['traces'][:,2,0]; at=a['arrivals'][a['probes'][2]]
            assert np.isfinite(at) and at+264<=t[-1]
            rows.append(dict(name=row['name'],mode=row['mode'],strength=row.strength,delay=row.delay,oxygen=row.oxygen,k_depol=row.k_depol,median_mt_at_arrival=row.median_mt_at_arrival,fundal_arrival_s=at,fundal_m_at_local10=np.interp(at+10,t,m),fundal_m_at_local264=np.interp(at+264,t,m),fundal_min_m=m.min()))
    d=pd.DataFrame(rows); d.to_csv(OUT/'fundal_elapsed_integrity.csv',index=False)
    a=d[d['mode']=='dipole_only'].set_index(['oxygen','k_depol']); expected=[(.832,1,.1),(.450,.4,.1),(.763,1,.25),(.231,.4,.25)]
    for val,o,k in expected: assert abs(a.loc[(o,k),'fundal_m_at_local264']-val)<.0005
    a=d[d['mode']=='dynamic'].set_index(['strength','delay']); assert np.allclose(a.loc[[(1,5),(4,5),(4,10)],'fundal_m_at_local10'],[.090,.090,.266],atol=.0005); assert np.allclose(a.loc[[(1,5),(4,5)],'median_mt_at_arrival'],1.)
    for delay in (15,30): assert np.allclose(a.xs(delay,level='delay').fundal_m_at_local10,1.)
    # Two mixing limits for equal-weight, fixed-input sources. The coherent limit
    # assumes in-phase dipoles and real nonnegative gain, without phase shifts.
    b=pd.read_csv(R/'morphology_bridge.csv'); s=json.loads((R/'bridge_summary.json').read_text()); c=pd.read_csv(R/'area_constrained_cable.csv'); g=float(c.loc[c.freq==10,'dipole_ratio'].min()); assert np.isclose(g,s['gmin']); assert np.isclose(b.surface_fraction.max(),s['max_surface_fraction'])
    for scope in ('local','surface'):
        f=b[scope+'_fraction'];
        for label,gain in [('silent',0.),('minimum',g),('median',s['gmedian']),('maximum',s['gmax'])]:
            b[scope+'_coherent_'+label]=1-f*(1-gain)
            np.testing.assert_allclose(b[scope+'_'+label],np.sqrt(1-f+f*gain**2))
    b.to_csv(OUT/'coherence_sensitivity.csv',index=False)
    coherent=dict(exact_peak_local_fraction=.916,exact_peak_local_amplitude=1-.916*(1-g),exact_peak_local_floor=1-.916,sampled_peak_local_fraction=float(b.local_fraction.max()),sampled_local_minimum=float(b.local_coherent_minimum.min()),sampled_local_floor=float(b.local_coherent_silent.min()),sampled_surface_minimum=float(b.surface_coherent_minimum.min()),sampled_surface_floor=float(b.surface_coherent_silent.min()),independent_peak_local_amplitude=float(np.sqrt(1-.916+.916*g*g)),independent_sampled_surface_minimum=float(b.surface_minimum.min()))
    assert abs(coherent['sampled_local_minimum']-.108)<.0005 and abs(coherent['sampled_surface_minimum']-.565)<.0005
    (OUT/'coherence_summary.json').write_text(json.dumps(coherent,indent=2)+'\n')
    # Pair interpolated transit times by the complete matching condition.
    old=pd.read_csv(ROOT/'csd_v06/results/v06/coupling.csv'); q=pd.read_csv(R/'archived_interpolated.csv'); q=q[q.stage=='coupling']; m=old.merge(q[['name','transit_linear']],on='name',validate='one_to_one'); keys=['depth_scale','gain','distance_norm','oxygen']; x=m.pivot(index=keys,columns='mode',values='transit_linear'); x['dipole_delta_s']=x.dipole_only-x.intact; x['transport_delta_s']=x.dynamic-x.intact; x=x.reset_index(); x.to_csv(OUT/'coupling_transit_seconds.csv',index=False)
    expected=[((0,1.5,True,1),-.028,.120),((.25,1.5,True,.4),-.055,.045),((.25,0,True,1),0.,.161),((.25,1.5,False,1),-.330,-.147),((.25,3,True,1),-.092,.077),((.5,1.5,True,1),-.153,1.714)]
    for key,v,w in expected:
        row=x.set_index(keys).loc[key]; assert abs(row.dipole_delta_s-v)<.00051 and abs(row.transport_delta_s-w)<.00051,(key,row)
    refinement=pd.read_csv(R/'paired_refinement.csv'); assert set(refinement.duration)=={250.,300.}; assert refinement.ordered_interp.all(); assert refinement.recruited.min()>.966 and refinement.recovered.min()>.405
    mx=max(pd.read_csv(R/(stage+'.csv')).max_mass_balance_relative_error.max() for stage in ['priority','paired_refinement','doubled_restriction']); assert mx<5.3e-14
    print('Verified local +10 s and +264 s integrity, coherent/independent mixing, interpolated Table 2, refinement durations, and ion balance.'); print(json.dumps(coherent,indent=2)); print(x.to_string(index=False));print('Maximum new-run mass-balance residual:',mx)
if __name__=='__main__':main()
