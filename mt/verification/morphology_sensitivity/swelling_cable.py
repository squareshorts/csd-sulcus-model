"""Area-preserving passive dendritic cable sensitivity at 10 Hz.
Peak diameter ratios 1.20, 1.41, 1.66 are hypothetical values informed
by Sword et al. (2024), not measured peak/neck pairs.
Requires numpy >= 2.0, scipy, pandas. Run with --refine for full refinement.
"""
import numpy as np, scipy.linalg as la, scipy.optimize as so, itertools
import pandas as pd
from numpy.polynomial.legendre import leggauss
COLUMNS = ["L", "d", "Ra", "Rm", "ell", "b", "c", "min_radius", "max_radius", "volume", "loc", "gain", "coherent"]
xg,wg=leggauss(3)
def integral_on_intervals(f,lo,hi):
    lo,hi=np.asarray(lo),np.asarray(hi)
    a=(lo+hi)/2; h=(hi-lo)/2
    return h*np.sum(f(a[...,None]+h[...,None]*xg)*wg,axis=-1)
def shape_c(a0,b,ell):
    z=np.linspace(0,ell,4097)
    k=2*np.pi/ell
    co=np.cos(k*z); si=np.sin(k*z)
    return so.brentq(lambda c: np.trapezoid(c*(1+b*co)*np.sqrt(1+(a0*c*b*k*si)**2),z)/ell-1, .1,1.01)
def cable_gains(L,d,Ra,Rm,b,ell,c,dx=.25,f=10):
    a0=d/2
    n=int(round(L/dx))
    edges=np.linspace(0,L,n+1); z=(edges[1:]+edges[:-1])/2
    k=2*np.pi/ell
    def a(s): return a0*c*(1+b*np.cos(k*s))
    def ap(s): return -a0*c*b*k*np.sin(k*s)
    area=2*np.pi*integral_on_intervals(lambda s:a(s)*np.sqrt(1+ap(s)**2),edges[:-1],edges[1:])*1e-8
    y=np.r_[4*np.pi*10**2*1e-8,area]*(1/Rm+1j*2*np.pi*f*1e-6)
    z=np.r_[0,z]
    res=Ra/np.pi*integral_on_intervals(lambda s:1/a(s)**2,z[:-1],z[1:])*1e4
    g=1/res
    diag=y+np.r_[g,0]+np.r_[0,g]
    ab=np.zeros((3,n+1),complex)
    ab[0,1:]=-g; ab[1]=diag; ab[2,:-1]=-g
    h=la.solve_banded((1,1),ab,y*z)-z
    locs=[(z>=.8*L)&(z>0),(z>=.1*L)&(z<=.3*L),z>0]
    return np.array([np.sqrt(np.mean(np.abs(h[mask])**2)) for mask in locs]), np.array([np.abs(np.mean(h[mask])) for mask in locs])
def sweep(dx=.25):
    data=[]
    controls={}
    for d,ell,b in itertools.product([1,2,3],[5,10,20],[.2,.4,.6,.8,.9,.95]):
        c=shape_c(d/2,b,ell)
        vol=c*c*(1+b*b/2); mx=c*(1+b); mn=c*(1-b)
        if vol<=1 or mx<=1:continue
        for L,Ra,Rm in itertools.product([400,800],[100,200],[10000,30000]):
            key=(L,d,Ra,Rm)
            if key not in controls: controls[key]=cable_gains(L,d,Ra,Rm,0,ell,1,dx)
            rms,coh=cable_gains(L,d,Ra,Rm,b,ell,c,dx)
            rms0,coh0=controls[key]
            for i,loc in enumerate(['distal','proximal','uniform']):
                data.append([L,d,Ra,Rm,ell,b,c,mn,mx,vol,loc,rms[i]/rms0[i],coh[i]/coh0[i]])
    return pd.DataFrame(data,columns=COLUMNS)

from scipy.optimize import brentq
def endpoint_cases(dx=.25):
    data=[]
    for d,ell in itertools.product([1,2,3],[5,10,20]):
        for m in [1.2,1.41,1.66]:
            def mx(b):return shape_c(d/2,b,ell)*(1+b)
            bs=np.linspace(0,.999,101)
            for lo,hi in zip(bs[:-1],bs[1:]):
                if (mx(lo)-m)*(mx(hi)-m)>0:continue
                b=brentq(lambda b:mx(b)-m,lo,hi)
                c=shape_c(d/2,b,ell)
                v=c*c*(1+b*b/2)
                if v<=1:continue
                for L,Ra,Rm in itertools.product([400,800],[100,200],[10000,30000]):
                    rms,coh=cable_gains(L,d,Ra,Rm,b,ell,c,dx)
                    rms0,coh0=cable_gains(L,d,Ra,Rm,0,ell,1,dx)
                    for i,loc in enumerate(['distal','proximal','uniform']):
                        data.append([L,d,Ra,Rm,ell,b,c,c*(1-b),m,v,loc,rms[i]/rms0[i],coh[i]/coh0[i]])
    return pd.DataFrame(data,columns=COLUMNS)

if __name__ == "__main__":
    import pathlib
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true", help="Repeat all endpoint cases at 0.125 um and compare gains.")
    args = parser.parse_args()
    out = pathlib.Path(__file__).resolve().parent
    df = sweep()
    ep = endpoint_cases()
    assert len(df) == 1008 and len(ep) == 504
    assert ep.groupby('max_radius').size().eq(168).all()
    assert ep.gain.ge(0).all() and ep.volume.gt(1).all()
    assert np.allclose(ep.c*(1+ep.b),ep.max_radius,rtol=0,atol=1e-9)
    summary=ep.groupby('max_radius').gain.agg(['count','min','median','max'])
    for f,name in [(0.916,'local'),(0.446,'surface')]:
        summary[name+'_minimum_rms']=np.sqrt(1-f+f*summary['min']**2)
    ep.to_csv(out/'swelling_scenarios.csv',index=False)
    summary.to_csv(out/'summary.csv')
    df.to_csv(out/'baseline_scenarios.csv',index=False)
    print(df.gain.agg(['count','min','median','max']))
    print(summary)
    if args.refine:
        fine=endpoint_cases(dx=.125)
        keys=['L','d','Ra','Rm','ell','max_radius','loc']
        merged=ep.merge(fine,on=keys,suffixes=('_coarse','_fine'),validate='one_to_one')
        assert len(merged)==len(ep)
        merged['absolute_gain_difference']=abs(merged.gain_coarse-merged.gain_fine)
        merged['relative_gain_difference']=merged.absolute_gain_difference/merged.gain_fine
        merged[keys+['gain_coarse','gain_fine','absolute_gain_difference','relative_gain_difference']].to_csv(out/'spatial_refinement.csv',index=False)
        print('Maximum absolute gain difference:',merged.absolute_gain_difference.max())
        print('Maximum relative gain difference:',merged.relative_gain_difference.max())
