"""Full solver compression sensitivity.
Targeted sensitivity using the original v0.7.3 solver, not a new reduced model.
Run from an environment with the tagged repository's dependencies installed:
python compression.py PATH_TO_REPOSITORY [--workers 4] [--refined]
All files are written to a separate output directory. The two volume gains are
anchored to the archived peak swelling state; actual minimum ECS fractions are
outcomes, not fixed to the target by construction.
"""
from pathlib import Path
import sys, os, argparse, itertools, importlib.util, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
WPEAK=.8686320300159017
REGIMES={'reference':(.34,.08),'half_ecs':(.5/WPEAK,.05),'three_tenths_ecs':(.7/WPEAK,.05)}

def task(job):
    root,out,case,c=job
    path=root/'mt/csd_v06/scripts/run_v07.py'
    spec=importlib.util.spec_from_file_location('run_v07_source',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    # The driver creates its existing results directory on import, but it
    # writes all new NPZs below the reassigned OUT path.
    mod.OUT=out
    factory=mod.MechanisticSurfaceParams
    a,amin=REGIMES[case]
    def params(**kwargs):
        return replace(factory(**kwargs),ecs_swelling_volume_fraction_gain=a,ecs_volume_fraction_min=amin)
    mod.MechanisticSurfaceParams=params
    c=c.copy(); c['name']=case+'_'+c['name']
    row=mod.run(c);row.update(regime=case,volume_gain=a,volume_floor=amin)
    if row['status']=='ok':
        with np.load(out/(row['name']+'.npz')) as z:
            m=z['traces'][:,2,0]; w=z['traces'][:,2,3]
            ab=.181;lb=1.78;g=c['strength'] if c['mode']=='dynamic' else 0.
            alpha=np.clip(ab*(1-a*w),amin,ab)
            lam=lb*(1+.28*w)+.1*g*(1-m)
            row.update(fundal_min_alpha_ratio=float(alpha.min()/ab),fundal_peak_lambda_ratio=float(lam.max()/lb))
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--refined',action='store_true');p.add_argument('--out',type=Path,default=ROOT/'compression_raw');args=p.parse_args()
    repo=args.repo.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    base=dict(nx=23,ny=21,dt=.05,depth=2.4,sigma=1.5,depth_scale=.25,oxygen=1.,mode='intact',delay=15.,gain=1.5,distance_norm=True,sham=False,D=.015,restore=.005,reservoir=.003,adapt=115.,duration=500.,interval=None,strength=1.,k_depol=.25)
    def make(**kw):
        c=base|kw;c['name']=f"{c['nx']}x{c['ny']}_dt{c['dt']}_mode{c['mode']}_sham{c['sham']}_g{c['strength']}_delay{c['delay']}"
        return c
    conditions=[make(sham=True),make()]+[make(mode='dynamic',strength=g,delay=d) for g,d in itertools.product((0.,1.,2.),(0.,15.))]
    # Strongest original setting retained as a stress test; no fitted g.
    conditions += [make(mode='dynamic',strength=4.,delay=d) for d in (0.,15.)]
    if args.refined:
        conditions += [make(nx=33,ny=41,sham=True),make(nx=33,ny=41)]+[make(nx=33,ny=41,mode='dynamic',strength=g,delay=d) for g,d in itertools.product((1.,2.),(0.,15.))]
    jobs=[(repo,out,case,c) for case,c in itertools.product(REGIMES,conditions)]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(task,job) for job in jobs]):
            row=f.result();rows.append(row);pd.DataFrame(rows).to_csv(out/'all_runs.csv',index=False)
            print({k:row.get(k) for k in ['regime','name','status','recruited','recovered','speed_interp','fundal_min_alpha_ratio','fundal_peak_lambda_ratio','error']},flush=True)
    d=pd.DataFrame(rows); intact=d[(d['mode']=='intact')&(~d.sham)].set_index(['regime','nx','ny','dt'])
    d['slowing_pct']=np.nan
    for i,row in d.iterrows():
        if row['status']=='ok' and not row.sham and row['mode']=='dynamic':
            control=intact.loc[(row.regime,row.nx,row.ny,row["dt"])]
            if control['status']=='ok' and np.isfinite(row.speed_interp) and np.isfinite(control.speed_interp):d.loc[i,'slowing_pct']=100*(1-row.speed_interp/control.speed_interp)
    d.to_csv(out/'all_runs.csv',index=False)
    print('Interpret only with matched stable shams, ordered crossing, recovery, ion balance and realized extracellular fractions. Do not select only successful runs.')
if __name__=='__main__':main()
