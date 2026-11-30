"""Recompute paired transit measurements from archived traces; native samples checked separately."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.integrate import quad
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/v07';OUT.mkdir(exist_ok=True)
def arrivals(t,v,kind='linear'):
    ans=[]
    for j in (1,3):
        k=np.flatnonzero((v[:-1,j]<-28)&(v[1:,j]>=-28))
        if not k.size:ans.append(np.nan);continue
        i=k[0];a,b=t[i:i+2];u,w=v[i:i+2,j]
        if kind=='linear': ans.append(a+(b-a)*(-28-u)/(w-u))
        else:
            s=slice(max(0,i-1),min(len(t),i+3)); f=PchipInterpolator(t[s],v[s,j]+28); ans.append(brentq(f,a,b))
    return np.array(ans)
def main():
    rows=[]
    for stage in ('geometry','grid','timing','coupling','controls'):
        d=pd.read_csv(ROOT/'results/v06'/(stage+'.csv'))
        for _,r in d.iterrows():
            if r.sham:continue
            with np.load(ROOT/'results/v06'/(r['name']+'.npz')) as z:
                t=z['times'];v=z['traces'][:,:,4];a=z['arrivals'][z['probes'][[1,3]]];l=arrivals(t,v);c=arrivals(t,v,'pchip');
                assert np.isfinite(l).all() and np.isfinite(c).all()
                length=quad(lambda y:np.sqrt(1+(r.depth*y/r.sigma**2*np.exp(-.5*(y/r.sigma)**2))**2),-2.5,2.5)[0]
                row=dict(stage=stage,name=r['name'],nx=r.nx,ny=r.ny,dt=r['dt'],depth=r.depth,sigma=r.sigma,mode=r['mode'],oxygen=r.oxygen,delay=r.delay,transit_grid=a[1]-a[0],transit_linear=l[1]-l[0],transit_pchip=c[1]-c[0],speed_linear=60*length/(l[1]-l[0]),grid_bracket_violation=max(0.,np.max(l-a),np.max(a-r['dt']-l)))
                rows.append(row)
    d=pd.DataFrame(rows);d.to_csv(OUT/'archived_interpolated.csv',index=False)
    g=d[d.stage=='geometry'];p=g.pivot(index=['depth','sigma'],columns='mode',values=['transit_grid','transit_linear','transit_pchip','speed_linear']);out=pd.DataFrame(index=p.index)
    for meth in ['transit_grid','transit_linear','transit_pchip']:
        for mode in ['dipole_only','no_dipole']:out[meth+'_'+mode]=p[meth][mode]-p[meth]['intact']
    out['speed_intact']=p['speed_linear']['intact'];out.to_csv(OUT/'geometry_interpolated_pairs.csv')
    g=d[d.stage=='grid'];p=g.pivot(index=['nx','ny','dt'],columns='mode',values=['transit_grid','transit_linear','transit_pchip','speed_linear']);out=pd.DataFrame(index=p.index)
    for meth in ['transit_grid','transit_linear','transit_pchip']:
        for mode in ['dipole_only','no_dipole']:out[meth+'_'+mode]=p[meth][mode]-p[meth]['intact']
    out['speed_intact']=p['speed_linear']['intact'];out.to_csv(OUT/'grid_interpolated_pairs.csv')
    print(pd.read_csv(OUT/'geometry_interpolated_pairs.csv').to_string(index=False));print(pd.read_csv(OUT/'grid_interpolated_pairs.csv').to_string(index=False));print('max native crossing bracket discrepancy from coarser archive',d.grid_bracket_violation.max())
if __name__=='__main__':main()
