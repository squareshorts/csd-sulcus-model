"""One-dimensional fixed-ECS reduction of published ionic model.
No atlas, no cortical geometry/dipole claim. Concentrations mM, distances mm, time s.
Uses source GHK, membrane currents, pump and screened electric field, with candidate
rest-gating, channel availability and gradient-restoring exchange. No concentration clipping.
"""
import numpy as np, math
from numba import njit
from pathlib import Path
REST=np.array([3.5,145.,112.,140.,18.,7.])
@njit
def sig(x): return 1/(1+math.exp(-max(-60.,min(60.,x))))
@njit
def current(q,a,o):
    ke,ne,ce,ki,ni,ci=q
    pk,pn,pc=1+1.25*a,.035+1.55*a,.45+.18*a
    v=26.64*math.log((pk*ke+pn*ne+pc*ci)/(pk*ki+pn*ni+pc*ce))
    ik=(.14+.34*a)*(v-26.64*math.log(ke/ki))
    ina=(.035+.46*a)*(v-26.64*math.log(ne/ni))
    ic=(.06+.14*a)*(v+26.64*math.log(ce/ci))
    pump=1.25*ni**3/(ni**3+14**3)*ke**2/(ke**2+4.2**2)*o
    return v,ik,ina,ic,pump
@njit
def run(dx=.25,dt=.05,L=20.,T=600.,oxygen=1.,gate=2,adapt_tau=60.,adapt_threshold=.55,release_tau=100.,restore=.025,D=.010,stim=True,field=True,pert=.0,second=-1.,stim_radius=1.2,memscale=1.,delay=0.,depol=.25,mt_tau=180.,mt_mode=1,exponent=1.5,syn_tau=180.,syn_gain=0.,latch=False,reservoir=0.,initial_m=1.,mt_coupling=0.,fold_depth=0.,kernel_length=4.,kernel_gain=1.5,strip_width=1.):
    n=int(round(L/dx))+1; steps=int(round(T/dt)); alpha=.2; beta=.8
    q=np.empty((n,6)); f=np.empty_like(q); q[:,:]=REST
    theta=np.zeros(n); h=np.zeros(n); m=np.full(n,initial_m); s=np.ones(n); latched=np.zeros(n,dtype=np.bool_); V=np.zeros(n); charge=np.zeros(n); phi=np.zeros(n); tr=np.zeros((n,3)); pump=np.zeros(n)
    v0,ik0,in0,ic0,p0=current(REST,0.,1.); target0=sig((REST[0]-8.5)/1.35+(v0+58)/6.5)
    arr=np.full(n,np.nan); rep=np.full(n,np.nan); arr2=np.full(n,np.nan); minm=np.full(n,initial_m); last_active=np.full(n,-1.); peak=np.full(n,v0); minc=1e9; maxc=-1e9; first=-1.; valid=True; triggered=False; nsave=int(T/1.)+2; traces=np.full((nsave,16),np.nan); ksave=0; stride=max(1,int(round(1./dt)))
    # cell-centered Neumann tridiagonal field operator
    # Optional 1D arclength folded strip. Tangent angle varies smoothly across fold;
    # geometry and kernel discretization are illustrative, not the 2D FE solver.
    angles=np.zeros(n); kernel=np.zeros((n,n)); drive_field=np.zeros(n)
    if fold_depth>0:
        for i in range(n):
            u=(i*dx-L/2)/2.;angles[i]=math.atan(fold_depth*u*math.exp(-.5*u*u)/2.)
        for i in range(n):
            for j in range(n):
                d=abs(i-j)*dx
                if d>0 and d<=12.:kernel[i,j]=math.exp(-d/kernel_length)*.5*(1-math.cos(angles[i]-angles[j]))
            norm=kernel[i].sum()
            if norm>1e-12:kernel[i]/=norm
    coef=1.8*D/dx**2; c=np.empty(n); denom=np.empty(n)
    denom[0]=.65+coef;c[0]=-coef/denom[0]
    for i in range(1,n):
        denom[i]=.65+(coef if i==n-1 else 2*coef)+coef*c[i-1];c[i]=0. if i==n-1 else -coef/denom[i]
    for i in range(n):q[i,0]+=pert*math.cos(i*1.73);q[i,3]-=.25*pert*math.cos(i*1.73)
    for step in range(steps+1):
        t=step*dt
        if (step==0 and stim) or (second>=0 and step==int(round(second/dt))):
            for i in range(n):
                if abs(i*dx-1.5)<=stim_radius:
                    q[i,0]=max(q[i,0],22.);q[i,1]=min(q[i,1],135.);theta[i]=max(theta[i],.92)
        for i in range(n):
            if np.min(q[i])<=0 or np.max(q[i])>=250.:valid=False;break
            # Smooth continuous inactivation with a narrow transition, no hard target floor after inactivation
            z=max(0.,min(1.,(h[i]-adapt_threshold)/.20));avail=1-z*z*(3-2*z)
            a=theta[i]*avail
            v,ik,ina,ic,p=current(q[i],a,oxygen); V[i]=v;peak[i]=max(peak[i],v)
            if t>=.5 and v>=-28:
                if np.isnan(arr[i]):arr[i]=t
                elif not np.isnan(rep[i]) and second>=0 and t>=second and np.isnan(arr2[i]):arr2[i]=t
            if not np.isnan(arr[i]) and np.isnan(rep[i]) and v<=-60 and q[i,0]<=6 and theta[i]<=.25:rep[i]=t
            if v>=-28:last_active[i]=t
            # membrane exchange, baseline-subtracted as published; candidate restoring exchange
            dp=p-p0
            f[i,0]=.038*memscale*(ik-ik0)-.022*dp
            f[i,1]=.038*memscale*(ina-in0)+.033*dp
            f[i,2]=-.038*memscale*(ic-ic0)
            for j in range(3):
                f[i,j]-=alpha*beta*restore*oxygen*((q[i,j]-REST[j])-(q[i,j+3]-REST[j+3]))
            charge[i]=(q[i,0]-3.5)+(q[i,1]-145)-(q[i,2]-112)
            # Match the published normalized kernel of membrane current weighted by area.
            drive_field[i]=(ik-ik0+ina-in0+ic-ic0+dp)*(1-mt_coupling+mt_coupling*m[i])*dx*strip_width
        if not valid:break
        if step%stride==0:
            mid=min(n-1,int(round(10/dx))); src=min(n-1,int(round(1.5/dx))); dst=min(n-1,int(round(17/dx)))
            traces[ksave]=np.array([t,V[src],V[mid],V[dst],q[mid,0],theta[mid],h[mid],m[mid],s[mid],m[mid]**exponent*s[mid],np.mean(m),np.mean(m**exponent*s),np.max(theta),np.max(q[:,0]),np.max(V),np.max(np.abs(q-REST))]);ksave+=1
        if step==steps:break
        # screened electric potential and conservative edge transport (constant ECS)
        if field:
            rhs=.084*charge
            if fold_depth>0:rhs-=kernel_gain*(kernel@drive_field)
            phi[0]=rhs[0]/denom[0]
            for i in range(1,n):phi[i]=(rhs[i]+coef*phi[i-1])/denom[i]
            for i in range(n-2,-1,-1):phi[i]-=c[i]*phi[i+1]
        else:phi[:]=0.
        tr[:,:]=0.
        for i in range(n-1):
            for j in range(3):
                ds=1. if j==0 else (.82 if j==1 else 1.08);z=1. if j<2 else -1.
                flux=D*ds/dx**2*(q[i,j]-q[i+1,j]+.5*5/26.64*z*.5*(q[i,j]+q[i+1,j])*(phi[i]-phi[i+1]))
                tr[i,j]-=flux;tr[i+1,j]+=flux
        for i in range(n):
            for j in range(3):
                q[i,j]+=dt*(tr[i,j]+f[i,j]/alpha-reservoir*oxygen*(q[i,j]-REST[j]));q[i,j+3]+=dt*(-f[i,j]/beta-reservoir*oxygen*(q[i,j+3]-REST[j+3]))
            target=sig((q[i,0]-8.5)/1.35+(V[i]+58)/6.5)
            if q[i,0]>=8.5:target=max(.55,target)
            if gate==1:target=max(0.,(target-target0)/(1-target0))
            elif gate==2:
                z=max(0.,min(1.,(q[i,0]-4)/3));target*=z*z*(3-2*z)
            z=max(0.,min(1.,(h[i]-adapt_threshold)/.2));avail=1-z*z*(3-2*z)
            dtheta=(target*avail-theta[i])/4.5
            theta[i]+=dt*dtheta
            # Recruitment is driven by intrinsic activation; slow release during low activity.
            if adapt_tau>0:
                if latch:
                    if h[i]>=adapt_threshold and theta[i]>.25:latched[i]=True
                    if latched[i] and theta[i]<=.25 and V[i]<=-60. and q[i,0]<=6.:latched[i]=False
                if latched[i]:h[i]+=dt*(1-h[i])/12.
                elif theta[i]>.25:h[i]+=dt*(1-h[i])/adapt_tau
                else:h[i]-=dt*h[i]/release_tau
            # MT/synaptic variables are observations only; no feedback in this reduction.
            drive=max(0.,(dtheta-.01)/.083)**2 if t>=delay else 0.
            mt_drive=0. if mt_mode==0 else (theta[i] if mt_mode==2 else drive)
            m[i]+=dt*((1-m[i])/mt_tau-depol*mt_drive*m[i]);m[i]=max(0.,min(1.,m[i]));minm[i]=min(minm[i],m[i])
            s[i]+=dt*((1-s[i])/syn_tau-syn_gain*drive*s[i]);s[i]=max(0.,min(1.,s[i]))
            for j in range(6):minc=min(minc,q[i,j]);maxc=max(maxc,q[i,j])
    return valid,arr,rep,arr2,peak,q,theta,h,minm,traces[:ksave],minc,maxc

def metrics(res,dx):
    valid,arr,rep,arr2,peak,q,theta,h,minm,traces,minc,maxc=res
    # central 5-15 mm, ordered arrivals; propagation only if both probes crossed
    ix=np.rint(np.array([5.,10.,15.,17.])/dx).astype(int); aa=arr[ix]; rr=rep[ix]; bb=arr2[ix]
    speed=60*((ix[2]-ix[0])*dx)/(aa[2]-aa[0]) if np.all(np.isfinite(aa)) and np.all(np.diff(aa)>0) else np.nan
    speed2=60*((ix[2]-ix[0])*dx)/(bb[2]-bb[0]) if np.all(np.isfinite(bb)) and np.all(np.diff(bb)>0) else np.nan
    return dict(valid=valid,recruited=np.mean(np.isfinite(arr)),recovered=np.mean(np.isfinite(rep)),speed=speed,speed2=speed2,t5=aa[0],t10=aa[1],t15=aa[2],t17=aa[3],t_rep10=rr[1],t_rep17=rr[3],final_max_ke=q[:,0].max(),min_peak_v=peak.min(),final_max_v=traces[-1,14],final_max_ion_deviation=traces[-1,15],final_max_theta=theta.max(),min_ion=minc,max_ion=maxc,median_mt_nadir=np.median(minm),mid_ecog_nadir=np.nanmin(traces[:,9]) if len(traces) else np.nan)
if __name__=='__main__':
    import itertools,csv,time
    rows=[];start=__import__('time').time()
    for a,th,r in itertools.product([30.,60.,100.,160.,240.],[.35,.55,.7],[.0,.005,.015,.035,.07]):
        res=run(adapt_tau=a,adapt_threshold=th,restore=r,T=650.,dt=.1,dx=.4)
        row=dict(adapt_tau=a,threshold=th,restore=r,**metrics(res,.4));rows.append(row)
        if row['recruited']>.9 and row['recovered']>.8:print(row,flush=True)
    with open(Path(__file__).parent/'screen.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('seconds',time.time()-start)
