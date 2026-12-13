"""Physiological envelope and extracellular forward calculation for CSD v0.7.3.
Run: python forward_and_constraints.py (numpy, scipy, pandas). Inputs are the
504 and 1008 area-preserving cable scenarios in the accompanying CSVs.
Point-current Green function in an infinite uniform conductor; no feedback
from the extracellular readout to cable membrane currents. No fitted ECoG.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from numpy.polynomial.legendre import leggauss
ROOT=Path(__file__).resolve().parent
GP,GW=leggauss(3)
# Positions: electrode above tip by h, either aligned or offset laterally by h.
GAPS=np.array([100.,250.,500.,1000.,2000.,5000.,50000.]) # micrometres
LOCS=['distal','proximal','uniform']
READOUTS=[('dipole',0.)]+[(orient,h) for orient in ['axial','oblique'] for h in GAPS]

def integrate(f,a,b):
    a,b=np.asarray(a),np.asarray(b)
    mid=(a+b)/2; half=(b-a)/2
    return half*np.sum(f(mid[...,None]+half[...,None]*GP)*GW,axis=-1)

def transfer(L,d,Ra,Rm,ell,b,c,dx,check=False):
    n=round(L/dx); edges=np.linspace(0,L,n+1); z=(edges[1:]+edges[:-1])/2
    a0=d/2; k=2*np.pi/ell
    def radius(s): return a0*c*(1+b*np.cos(k*s))
    def deriv(s): return -a0*c*b*k*np.sin(k*s)
    # cm-based electrical units (admittance in S, resistance in ohms).
    areas=2*np.pi*integrate(lambda s:radius(s)*np.sqrt(1+deriv(s)**2),edges[:-1],edges[1:])*1e-8
    y=np.r_[4*np.pi*10**2*1e-8,areas]*(1/Rm+1j*2*np.pi*10*1e-6)
    z=np.r_[0,z]
    r=Ra/np.pi*integrate(lambda s:1/radius(s)**2,z[:-1],z[1:])*1e4; g=1/r
    ab=np.zeros((3,n+1),complex); ab[0,1:]=-g; ab[1]=y+np.r_[g,0]+np.r_[0,g];ab[2,:-1]=-g
    # The multiplicative 1/(4*pi*sigma) and um->m conversion cancel in ratios.
    # Center the weights to avoid cancellation (sum I_m=0); for distant
    # electrodes, stable algebraic expression for 1/r(z)-1/r(0).
    weights=[z]
    for orient,h in READOUTS[1:]:
        x=0. if orient=='axial' else h
        ze=L+h; rr=np.sqrt(x*x+(ze-z)**2); r0=np.hypot(x,ze)
        weights.append(z*(2*ze-z)/(rr*r0*(rr+r0)))
    W=np.column_stack(weights)
    # Current balance implies potential = W^T (Y V - I_syn).
    # Reciprocity with complex symmetric A gives h = A^-1 Y W - W.
    H=solve_banded((1,1),ab,y[:,None]*W)-W
    masks=[(z>=.8*L)&(z>0),(z>=.1*L)&(z<=.3*L),z>0]
    out=np.array([np.sqrt(np.mean(np.abs(H[mask])**2,axis=0)) for mask in masks])
    if check:
        # Direct unit injection and independent lead-field comparison.
        inds=[n//4,n//2,n]
        I=np.zeros((n+1,len(inds)),complex);I[inds,np.arange(len(inds))]=1e-12
        V=solve_banded((1,1),ab,I); Im=y[:,None]*V-I
        assert np.max(abs(Im.sum(axis=0)))<1e-18
        direct=W.T@Im; indirect=H[inds,:].T*1e-12
        np.testing.assert_allclose(direct,indirect,rtol=3e-7,atol=1e-29)
    return out

def forward_sweep(df,dx):
    keys=['L','d','Ra','Rm','ell','b','c','max_radius']; ctr={}; rows=[]; idxs={name:i for i,name in enumerate(LOCS)}
    for i,(key,sub) in enumerate(df.groupby(keys,sort=False)):
        L,d,Ra,Rm,ell,b,c,bead=key
        ctrl_key=(L,d,Ra,Rm)
        if ctrl_key not in ctr:ctr[ctrl_key]=transfer(L,d,Ra,Rm,ell,0.,1.,dx,check=True)
        gain=transfer(L,d,Ra,Rm,ell,b,c,dx,check=(i%25==0))/ctr[ctrl_key]
        for row in sub.itertuples(index=False):
            j=idxs[row.loc]
            for q,(orient,h) in enumerate(READOUTS):
                rows.append((*key,row.loc,orient,h,dx,row.gain,gain[j,q]))
    return pd.DataFrame(rows,columns=keys+['loc','readout','gap_um','dx_um','archived_dipole_gain','gain'])

def constraints():
    # From Appendix A. h,j in [0,1]; max w<1.1. Compare the total
    # model tortuosity increase with experimental peak increments 20-30%.
    # These are sensitivity envelopes, not matched local trajectories.
    rows=[]
    for lb in [1.6,1.6*(1+.0875+.025)]:
        for w in [0.,.25,.5,.75,1.,1.1]:
            for m in [0.,.09,.266,.477,1.]:
                for g in [0.,1.,2.,4.]:
                    ar=1-.34*w
                    lr=1+.28*w+.1*g*(1-m)/lb
                    cond=1-.2*g*(1-m)
                    rows.append((lb,w,m,g,ar,lr,ar/lr**2,ar**2/lr**2,cond))
    x=pd.DataFrame(rows,columns=['lambda_b','w','m','g','alpha_ratio','lambda_ratio','D_ratio_in_model','flux_prefactor_ratio_in_model','conductivity_multiplier'])
    x.to_csv(ROOT/'transport_sensitivity.csv',index=False)
    y=[]
    for lb in [1.6,1.6*(1+.0875+.025)]:
        for w in [0.,.25,.5,.75,1.,1.1]:
            for m in [0.,.09,.266,.477]:
                for observed in [.20,.25,.30]:
                    remaining=observed-.28*w
                    raw=lb*remaining/(.1*(1-m))
                    y.append((lb,w,m,observed,raw,remaining>=0))
    pd.DataFrame(y,columns=['lambda_b','w','m','observed_fractional_total_tortuosity_increase','g_max','swelling_alone_within_envelope']).to_csv(ROOT/'tortuosity_budget.csv',index=False)
    return x

def main():
    import sys
    a=pd.read_csv(ROOT/'swelling_scenarios.csv'); b=pd.read_csv(ROOT/'baseline_scenarios.csv')
    assert len(a)==504 and len(b)==1008
    results=[]; details=[]
    for name,df in [('diameter_constrained',a),('broad',b)]:
        coarse=forward_sweep(df,.25); fine=forward_sweep(df,.125)
        key=['L','d','Ra','Rm','ell','b','c','max_radius','loc','readout','gap_um']
        c=coarse.merge(fine,on=key,suffixes=('_coarse','_fine'),validate='one_to_one')
        assert len(c)==len(df)*len(READOUTS)
        dip=c[c.readout=='dipole'];np.testing.assert_allclose(dip.gain_coarse,dip.archived_dipole_gain_coarse,rtol=3e-7,atol=1e-9)
        c['abs_mesh_delta']=abs(c.gain_coarse-c.gain_fine); c['family']=name
        c['group']=c.max_radius.round(2).astype(str) if name=='diameter_constrained' else 'all'
        results.append(c)
    d=pd.concat(results,ignore_index=True)
    group=['family','group','readout','gap_um']
    s=d.groupby(group).agg(n=('gain_fine','size'),min_gain=('gain_fine','min'),median_gain=('gain_fine','median'),max_gain=('gain_fine','max'),max_mesh_delta=('abs_mesh_delta','max')).reset_index()
    s['minimum_local_rms_peak']=np.sqrt(1-.916+.916*s.min_gain**2)
    s['minimum_uniform_surface_rms_peak']=np.sqrt(1-.446+.446*s.min_gain**2)
    s['max_uniform_synaptic_rms_gain_for_local_A_le_0p2']=.2/s.minimum_local_rms_peak
    s['max_uniform_synaptic_power_fraction_for_local_A_le_0p2']=s.max_uniform_synaptic_rms_gain_for_local_A_le_0p2**2
    # Far-field checks, ratio should approach dipole gain, not be identical at finite distance.
    far=d[d.gap_um==50000].merge(d[d.readout=='dipole'],on=['family','L','d','Ra','Rm','ell','b','c','max_radius','loc'],suffixes=('_far','_dip'),validate='many_to_one')
    far_err=abs(far.gain_fine_far-far.gain_fine_dip).max()
    assert far_err<.015,far_err
    d.to_csv(ROOT/'forward_scenarios.csv',index=False);s.to_csv(ROOT/'forward_summary.csv',index=False)
    constraints()
    print('max mesh gain difference:',d.abs_mesh_delta.max());print('50 mm far-field max absolute gain deviation:',far_err)
    print(s[(s.gap_um.isin([0,100,500,2000]))].to_string(index=False))
    print('\nLocal peak envelope across all finite electrode positions per family and diameter scenario:')
    print(s[(s.gap_um>0)&(s.gap_um<=5000)].groupby(['family','group']).agg(min_gain=('min_gain','min'),max_gain=('max_gain','max'),min_local_rms=('minimum_local_rms_peak','min')).to_string())
if __name__=='__main__':main()
