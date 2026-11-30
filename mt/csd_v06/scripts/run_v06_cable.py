"""Passive apical cable forward model; morphology and synaptic input vary independently.
No microtubule-to-conductivity or microtubule-to-radius law is assumed.
"""
from pathlib import Path
import csv,itertools
import numpy as np
from scipy.linalg import solve_banded
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/v06'; OUT.mkdir(exist_ok=True)
FREQ=np.array([0.,1.,4.,10.,20.,40.,80.])

def transfer(*,L=600.,diam=2.,Ra=150.,Rm=20000.,Cm=1.,soma_d=20.,period=10.,neck=1.,bead=1.,spacing=.25,drive='distal',independent=False):
    """Complex dipole/current transfer (um), and soma voltage/current (MOhm).
    Cable finite volumes, central compartment currents, sphere soma. Units are SI internally.
    Neck/bead are radius ratios relative to intact cylinder; period is um.
    Synaptic currents are prescribed, small-signal and coherent, with fixed total amplitude.
    """
    n=round(L/spacing); dz=L/n; z=(np.arange(n)+.5)*dz
    def radius(x):return diam/2*(neck+(bead-neck)*(.5+.5*np.cos(2*np.pi*x/period)))
    def derivative(x):return -diam/2*(bead-neck)*np.pi/period*np.sin(2*np.pi*x/period)
    # Three-point Gauss quadrature on each interval: accurate for smooth periodic morphology.
    gp=np.array([-.7745966692414834,0,.7745966692414834]);gw=np.array([5/9,8/9,5/9])
    def integral(f,a,b):
        x=(a[...,None]+b[...,None])/2+(b-a)[...,None]*gp/2
        return (b-a)/2*np.sum(f(x)*gw,axis=-1)
    a=np.arange(n)*dz;b=a+dz
    area=integral(lambda x:2*np.pi*radius(x)*np.sqrt(1+derivative(x)**2),a,b)*1e-12
    soma_area=np.pi*soma_d**2*1e-12
    area=np.r_[soma_area,area]
    # Soma is a lumped isopotential node at z=0, connected via half of first dendritic compartment.
    za=np.r_[0.,z[:-1]];zb=z
    res=Ra*.01*1e6*integral(lambda x:1/(np.pi*radius(x)**2),za,zb)  # ohms
    g=1/res
    axial_diag=np.r_[g,0.]+np.r_[0.,g]
    if drive=='distal':u=(z>=.8*L).astype(float)
    elif drive=='proximal':u=((z>=.1*L)&(z<.3*L)).astype(float)
    elif drive=='distributed':u=np.ones(n)
    else:raise ValueError(drive)
    # Density per unit cable length, deliberately independent of surface area.
    I=np.r_[0.,u/u.sum()]*1e-12
    pos=np.r_[0.,z]
    p=[];vs=[];balance=[];identity=[];prms=[];vrms=[];adjoint_error=[];weights=np.r_[0.,u/u.sum()]
    soma_unit=np.zeros(n+1);soma_unit[0]=1.
    for f in FREQ:
        ym=area*(1/(Rm*1e-4)+1j*2*np.pi*f*Cm*.01)
        ab=np.zeros((3,n+1),complex);ab[0,1:]=-g;ab[1]=axial_diag+ym;ab[2,:-1]=-g
        V,h,hs=solve_banded((1,1),ab,np.column_stack([I,ym*pos,soma_unit])).T;membrane=ym*V-I
        h=h-pos
        prms.append(np.sqrt(weights@np.abs(h)**2));vrms.append(np.sqrt(weights@np.abs(hs)**2)/1e6)
        adjoint_error.append(abs(h@I-pos@membrane)/max(abs(pos@membrane),1e-30))
        P=pos@membrane
        # Conservation of current and independent axial-current representation.
        axial=np.sum(np.diff(pos)*g*(V[:-1]-V[1:]))
        balance.append(abs(np.sum(membrane))/1e-12);identity.append(abs(P-axial)/max(abs(P),1e-30))
        p.append(P/1e-12);vs.append(V[0]/1e-12/1e6)
    if independent:return np.array(prms),np.array(vrms),max(balance),max(identity+adjoint_error)
    return np.array(p),np.array(vs),max(balance),max(identity+adjoint_error)

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--independent',action='store_true');args=parser.parse_args()
    independent=args.independent
    # Broad sensitivity grid. Parameter ranges are scenario assumptions, not fitted SD morphometry.
    rows=[]; conv=[]
    for L,diam,Ra,Rm,drive in itertools.product((400.,800.),(1.,2.,3.),(100.,200.),(10000.,30000.),('distal','proximal','distributed')):
        kw=dict(L=L,diam=diam,Ra=Ra,Rm=Rm,drive=drive,independent=independent)
        p0,v0,b0,i0=transfer(**kw)
        for period,neck,bead in itertools.product((5.,10.,20.),(.05,.1,.15,.2,.4,.6,.8,1.),(1.25,1.5,2.)):
            p,v,b,i=transfer(**kw,period=period,neck=neck,bead=bead)
            # Compare amplitude-matched scalar suppression at 10 Hz. Phase is not altered by real input gain.
            idx=3;ratio=np.abs(p/p0);gain=ratio[idx]
            # This remains an amplitude match when gain>1 (facilitation rather than suppression).
            for k,f in enumerate(FREQ):
                rows.append(dict(**kw,period=period,neck=neck,bead=bead,freq=f,dipole_ratio=ratio[k],soma_ratio=abs(v[k]/v0[k]),phase_shift_deg=np.nan if independent else np.angle(p[k]/p0[k],deg=True),scalar_matched_gain=gain,scalar_residual_ratio=ratio[k]-gain,control_dipole_abs=abs(p0[k]),control_soma_abs=abs(v0[k]),current_balance=max(b,b0),dipole_identity=max(i,i0)))
    for spacing in (1.,.5,.25,.125):
        for neck,bead in ((1.,1.),(.4,1.5),(.2,2.),(.05,2.)):
            p,v,b,i=transfer(spacing=spacing,neck=neck,bead=bead,independent=independent)
            for k,f in enumerate(FREQ):conv.append(dict(spacing=spacing,neck=neck,bead=bead,freq=f,dipole_abs=abs(p[k]),soma_abs=abs(v[k]),phase_deg=np.angle(p[k],deg=True),current_balance=b,dipole_identity=i))
    for name,data in [('cable_sweep',rows),('cable_convergence',conv)]:
        with (OUT/(name+('_independent' if independent else '')+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print('scenario count:',len(rows)//len(FREQ),'max current balance',max(r['current_balance'] for r in rows),'max identity residual',max(r['dipole_identity'] for r in rows))
if __name__=='__main__':main()
