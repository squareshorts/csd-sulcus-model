"""Homogeneous reduction transcribed from the public legacy solver.
Source: squareshorts/csd-sulcus-model commit
4996a1065f65c7b9dc7f758561a2fbeadc3ca34d,
src/csd_sulcus/surface_mechanistic.py, blob bc2af89e211e9cc36164973a7cf713259849ec4a.
No surface transport, field, or v0.4.1 MT dynamics in this audit.
"""
import math, csv
from pathlib import Path
import numpy as np
from numba import njit

REST=np.array([3.5,145.,112.,140.,18.,7.,0.,0.])
LO=np.array([1.,20.,20.,20.,2.,2.]); HI=np.array([80.,170.,170.,160.,80.,80.])

@njit
def sigmoid(x):return 1./(1.+math.exp(-max(-60.,min(60.,x))))

@njit
def current(q,o):
    ke,ne,ce,ki,ni,ci,a,s=q
    pk,pn,pc=1.+1.25*a,.035+1.55*a,.45+.18*a
    v=26.64*math.log((pk*ke+pn*ne+pc*ci)/(pk*ki+pn*ni+pc*ce))
    v=max(-95.,min(35.,v))
    ik=(.14+.34*a)*(v-26.64*math.log(ke/ki))
    ina=(.035+.46*a)*(v-26.64*math.log(ne/ni))
    ic=(.06+.14*a)*(v+26.64*math.log(ce/ci))
    pump=1.25*ni**3/(ni**3+14.**3)*ke**2/(ke**2+4.2**2)*o
    return v,ik,ina,ic,pump

@njit
def simulate(o,mode,pert,dt=.05,duration=1500.):
    q=REST.copy();q[0]+=pert;q[3]-=.25*pert
    v0,ik0,ina0,ic0,p0=current(REST,1.)
    s0=sigmoid((3.5-8.5)/1.35+(v0+58.)/6.5)
    first=np.nan; max_k=q[0]; max_a=q[6]; clip_count=0; vprev=v0
    for i in range(int(round(duration/dt))+1):
        t=i*dt
        if t>=.5 and vprev>=-28. and np.isnan(first):first=t
        if i==int(round(duration/dt)):break
        v,ik,ina,ic,pump=current(q,o)
        alpha=max(.08,.2*(1.-.34*q[7])); beta=1.-alpha
        f=np.array([.038*(ik-ik0)-.022*(pump-p0),.038*(ina-ina0)+.033*(pump-p0),-.038*(ic-ic0)])
        q[:3]+=dt*f/alpha;q[3:6]-=dt*f/beta
        target=sigmoid((q[0]-8.5)/1.35+(v+58.)/6.5)
        if q[0]>=8.5:target=max(target,.55)
        if mode==1:target=max(0.,(target-s0)/(1.-s0))
        if mode==2:
            z=max(0.,min(1.,(q[0]-4.)/3.));target*=z*z*(3.-2.*z)
        q[6]=max(0.,min(1.5,q[6]+dt*(target-q[6])/4.5))
        osm=max((q[3]+q[4]+q[5]-165.)/165.,0.)
        drive=5.*osm/(osm+.06)+.2*q[6]; st=1.1*drive/(1.+drive)
        q[7]=max(0.,min(1.1,q[7]+dt*(st-q[7])/(12. if st>=q[7] else 28.)))
        for k in range(6):
            if q[k]<LO[k] or q[k]>HI[k]:clip_count+=1
            q[k]=max(LO[k],min(HI[k],q[k]))
        max_k=max(max_k,q[0]);max_a=max(max_a,q[6]);vprev=v
    return first,q,max_k,max_a,clip_count,vprev,s0

if __name__=='__main__':
    rows=[]
    for o in (1.,.4):
        for mode in (0,1,2):
            for pert in (0.,.01,.1,.5):
                first,q,mk,ma,cc,v,s0=simulate(o,mode,pert)
                rows.append(dict(oxygen=o,mode=['legacy','anchored_sigmoid','K_gate_4_to_7'][mode],initial_K_perturbation_mM=pert,first_crossing_s=first,final_K_e=q[0],final_Na_e=q[1],final_Cl_e=q[2],final_K_i=q[3],final_Na_i=q[4],final_Cl_i=q[5],final_theta=q[6],final_swelling=q[7],final_V_m=v,max_K_e=mk,max_theta=ma,clipped_updates=cc,nominal_rest_target=s0))
    path=Path(__file__).parent/'homogeneous_audit.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    for r in rows:print(r['oxygen'],r['mode'],r['initial_K_perturbation_mM'],round(r['first_crossing_s'],2),round(r['final_K_e'],4),round(r['final_theta'],6),r['clipped_updates'])
