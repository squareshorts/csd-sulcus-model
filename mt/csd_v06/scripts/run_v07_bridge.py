"""Morphology-constrained dendritic transfer coupled to local SD arrival.
Published beading coverage is an imaging-field fraction, not a source fraction.
The equal-source-variance mapping and membrane-area conservation are hypotheses.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import itertools,json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from run_v06_cable import transfer,FREQ
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'results/v07';out.mkdir(exist_ok=True)

def constant_area_shape(diam,period,b):
    # Radius = R*s*(1+b cos(2*pi*z/period)); solve area per period = intact area.
    t=(np.arange(4096)+.5)*2*np.pi/4096; shape=1+b*np.cos(t)
    slope=-diam/2*b*2*np.pi/period*np.sin(t)
    def area(s):return np.mean(s*shape*np.sqrt(1+(s*slope)**2))
    s=brentq(lambda s:area(s)-1.,.001,1.001,xtol=1e-13)
    return s*(1-b),s*(1+b),s*s*(1+b*b/2),area(s)

def fraction(age):
    return np.interp(age,[0.,40.,220.],[0.,.916,0.],left=0.,right=0.)

def main():
    rows=[]
    for L,diam,Ra,Rm,drive in itertools.product((400.,800.),(1.,2.,3.),(100.,200.),(10000.,30000.),('distal','proximal','distributed')):
        kw=dict(L=L,diam=diam,Ra=Ra,Rm=Rm,drive=drive,independent=True)
        p0,v0,_,_=transfer(**kw)
        for period,b in itertools.product((5.,10.,20.),(.2,.4,.6,.8,.9,.95)):
            neck,bead,vol,area=constant_area_shape(diam,period,b)
            if vol<1 or bead<=1:continue # require swelling and a bulge
            p,v,bal,ident=transfer(**kw,period=period,neck=neck,bead=bead)
            for j,f in enumerate(FREQ):
                g=abs(p[j]/p0[j]);rows.append(dict(L=L,diam=diam,Ra=Ra,Rm=Rm,drive=drive,period=period,amplitude=b,neck=neck,bead=bead,volume_ratio=vol,surface_ratio=area,freq=f,dipole_ratio=g,soma_ratio=abs(v[j]/v0[j]),current_balance=bal,dipole_identity=ident,mixture_at_peak=np.sqrt(1-.916+.916*g*g)))
    a=pd.DataFrame(rows);a.to_csv(out/'area_constrained_cable.csv',index=False);ten=a[a.freq==10];gmin=ten.dipole_ratio.min();gmed=ten.dipole_ratio.median();gmax=ten.dipole_ratio.max()
    # Map the imaging time course to each cortical vertex using its recorded arrival time.
    c=pd.read_csv(ROOT/'results/v06/controls.csv');r=c[(c.oxygen==1)&(~c.sham)&(c['mode']=='dipole_only')].iloc[0]
    with np.load(ROOT/'results/v06'/(r['name']+'.npz')) as z:
        t=z['times'];m=z['traces'][:,2,0];arr=z['arrivals'];i=z['probes'][2];v=z['vertices'];faces=z['faces'];ar=np.linalg.norm(np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]]),axis=1)/2;w=np.bincount(faces.flatten(),weights=np.repeat(ar/3,3),minlength=len(v));w/=w.sum();f_local=fraction(t-arr[i]);f_surface=fraction(t[:,None]-arr[None,:])@w
        loc_rec=z['recovery'][i];mt_proxy=z['envelope'];age=t-arr[i]
        d=pd.DataFrame(dict(t=t,local_age=age,local_fraction=f_local,surface_fraction=f_surface,local_m=m,surface_m_proxy=mt_proxy))
        for name,g in [('silent',0.),('minimum',gmin),('median',gmed),('maximum',gmax)]:
            d['local_'+name]=np.sqrt(1-f_local+f_local*g*g);d['surface_'+name]=np.sqrt(1-f_surface+f_surface*g*g)
        d.to_csv(out/'morphology_bridge.csv',index=False)
        summary=dict(cable_scenarios_10hz=len(ten),neck_min=ten.neck.min(),neck_max=ten.neck.max(),volume_min=ten.volume_ratio.min(),volume_max=ten.volume_ratio.max(),gmin=gmin,gmedian=gmed,gmax=gmax,min_mixed_peak=ten.mixture_at_peak.min(),silent_bound=np.sqrt(1-.916),min_surface_mixture=d.surface_minimum.min(),max_surface_fraction=f_surface.max(),surface_silent_bound=d.surface_silent.min(),local_repolarization_s=loc_rec,local_age_repolarization_s=loc_rec-arr[i],local_m_at_repolarization=float(np.interp(loc_rec,t,m)),local_mixture_min_at_repolarization=float(np.interp(loc_rec,t,d.local_minimum)),local_m_at_morphology_recovery=float(np.interp(arr[i]+220,t,m)),max_balance=ten.current_balance.max(),max_identity=ten.dipole_identity.max())
        (out/'bridge_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
