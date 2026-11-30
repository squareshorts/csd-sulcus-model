"""Conditional source amplitude versus integration footprint and beading duration."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
R = ROOT/'csd_v06/results'

def main():
    c = pd.read_csv(R/'v06/controls.csv')
    row = c[(c.oxygen==1)&(~c.sham)&(c['mode']=='dipole_only')].iloc[0]
    gain = pd.read_csv(R/'v07/area_constrained_cable.csv').query('freq == 10').dipole_ratio.min()
    with np.load(R/'v06'/(row['name']+'.npz')) as z:
        arrivals, v, faces = z['arrivals'], z['vertices'], z['faces']
        area = np.linalg.norm(np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]]),axis=1)/2
        weights = np.bincount(faces.ravel(),weights=np.repeat(area/3,3),minlength=len(v))
        assert np.isfinite(arrivals).all()
        # Retain the original output sampling until its last time, then extend if necessary.
        t = z['times']
        if t[-1] < arrivals.max()+440:
            t = np.r_[t,np.arange(t[-1]+.5,arrivals.max()+440+.5,.5)]
        age = t[:,None]-arrivals[None,:]
        rows=[]
        for duration in (220.,440.):
            f = np.interp(age,[0,40,duration],[0,.916,0],left=0,right=0)
            for width in (2.,5.,10.):
                w=weights*(np.abs(v[:,1])<=width/2+1e-10)
                assert w.sum()>0
                frac=f@(w/w.sum()); peak=float(frac.max())
                rows.append(dict(beading_end_s=duration,strip_width_mm=width,area_mm2=w.sum(),peak_occupancy=peak,independent_floor=np.sqrt(1-peak),coherent_floor=1-peak,independent_min=np.sqrt(1-peak+peak*gain**2),coherent_min=1-peak*(1-gain)))
    d=pd.DataFrame(rows); d.to_csv(ROOT/'verification/footprint_sensitivity.csv',index=False)
    b=d[(d.beading_end_s==220)&(d.strip_width_mm==10)].iloc[0]
    assert abs(b.peak_occupancy-.446)<.0005 and abs(b.independent_min-.744)<.0005 and abs(b.coherent_min-.565)<.0005
    print(d.to_string(index=False))
if __name__=='__main__': main()
