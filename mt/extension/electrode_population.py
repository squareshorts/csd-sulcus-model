"""Lead-field weighted population calculations on the archived wave.
Use the supplied exact native arrival steps or --npz with the v0.7.3 archive.
Homogeneous, infinite, fixed-conductivity point-dipole approximation.
"""
import argparse,itertools
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def mesh():
    xx,yy=np.meshgrid(np.arange(23.),np.linspace(-5,5,21),indexing='ij')
    z=-2.4*np.exp(-.5*(yy/1.5)**2)
    v=np.column_stack((xx.ravel(),yy.ravel(),z.ravel()))
    f=[]
    for i in range(22):
        for j in range(20):
            a=i*21+j;b=a+1;c=a+21;d=c+1
            f.extend([(a,c,d),(a,d,b)])
    return v,np.array(f)

def main():
    p=argparse.ArgumentParser();p.add_argument('--npz',type=Path);args=p.parse_args()
    v,faces=mesh();a=np.loadtxt(ROOT/'arrival_steps.txt',delimiter=',').ravel()*.05
    if args.npz:
        with np.load(args.npz) as x:
            np.testing.assert_array_equal(a,x['arrivals']);np.testing.assert_allclose(v,x['vertices'],atol=1e-12);np.testing.assert_array_equal(faces,x['faces'])
    assert len(a)==483 and np.isfinite(a).all()
    area=np.linalg.norm(np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]]),axis=1)/2
    w=np.bincount(faces.ravel(),weights=np.repeat(area/3,3),minlength=len(v))
    np.testing.assert_allclose(w.sum(),252.35100224782767,atol=1e-10)
    t=np.arange(0,1500.01,.5)
    age=t[:,None]-a
    f=np.interp(age,[0,40,220],[0,.916,0],left=0,right=0)
    base=f@(w/w.sum());print('uniform peak',base.max())
    np.testing.assert_allclose(base.max(),.4462493947373566,rtol=0,atol=1e-12)
    slope=2.4*v[:,1]/1.5**2*np.exp(-.5*(v[:,1]/1.5)**2)
    n=np.column_stack((np.zeros(len(v)),-slope,np.ones(len(v))))
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    # Prescribed source depth 0.4 or 0.8 mm measured inward along local normal.
    # Electrode coordinates in mm above z=0, at fixed x and transverse location.
    summary=pd.read_csv(ROOT/'forward_summary.csv')
    gain={float(r.group):r.min_gain for r in summary[(summary.family=='diameter_constrained')&(summary.readout=='dipole')].itertuples()}
    gain['broad']=float(summary[(summary.family=='broad')&(summary.readout=='dipole')].min_gain.iloc[0])
    rows=[]
    for x,y,h,depth in itertools.product([5.,11.,17.],[-4.,-2.5,0.,2.5,4.],[.5,1.,2.,5.],[.4,.8]):
        src=v-depth*n;r=np.array([x,y,h])-src;dist=np.linalg.norm(r,axis=1)
        lead=np.sum(n*r,axis=1)/dist**3
        power=w*lead**2;power/=power.sum()
        occ=f@power;k=np.argmax(occ);peak=occ[k]
        rows.append(dict(x_mm=x,y_mm=y,electrode_height_mm=h,source_depth_mm=depth,min_distance_mm=dist.min(),peak_weighted_occupancy=peak,peak_time_s=t[k],silent_floor=np.sqrt(1-peak),min_120=np.sqrt(1-peak+peak*gain[1.2]**2),min_141=np.sqrt(1-peak+peak*gain[1.41]**2),min_166=np.sqrt(1-peak+peak*gain[1.66]**2),min_broad=np.sqrt(1-peak+peak*gain['broad']**2)))
    df=pd.DataFrame(rows);assert len(df)==120;assert df.peak_weighted_occupancy.max()<=.916
    df.to_csv(ROOT/'population_electrodes.csv',index=False)
    print(df[['peak_weighted_occupancy','silent_floor','min_120','min_141','min_166','min_broad']].agg(['min','median','max']).to_string())
    print(df.groupby('electrode_height_mm')[['peak_weighted_occupancy','min_141','min_broad']].agg(['min','max']).to_string())
if __name__=='__main__':main()
