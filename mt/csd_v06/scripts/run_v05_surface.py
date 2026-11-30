"""Travelling-pulse experiments on the original triangulated surface operators."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,json,time,itertools,argparse,csv
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.sparse.csgraph import dijkstra
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import MechanisticSurfaceParams,run_mechanistic_surface_simulation,_auto_dt
from csd_sulcus.surface_ops import build_surface_operators
from csd_sulcus.surface_model import build_surface_fields
from csd_sulcus.microtubules import MicrotubuleDynamics
OUT=ROOT/'results/v05';OUT.mkdir(parents=True,exist_ok=True)

def cases(stage):
    base=dict(nx=32,ny=16,depth=2.4,oxygen=1.,duration=1100.,dt=.10,conserve=True,swelling=True,mode='intact',sham=False,dipole=True,quadrature=True,source=True,interval=None,adapt=115.,restore=.015,reservoir=.005,D=.010,stim_radius=1.2,gate_low=4.,gate_high=7.,gain=1.5,depth_scale=1.,delay=0.,distance_norm=False,diagnostics=False)
    def mk(name,**kw):return dict(name=name,**(base|kw))
    if stage=='pilot':
        return [mk(f'{g}_{"sham" if sham else "stim"}_{"conservative" if c else "inherited"}',depth=d,sham=sham,conserve=c) for (g,d),sham,c in itertools.product([('flat',0.),('fold',2.4)],(True,False),(True,False))]
    if stage=='screen':
        return [mk(f'screen_D{D}_r{r}_rad{rad}',D=D,restore=r,stim_radius=rad,reservoir=.003,duration=850.) for D,r,rad in [(D,r,1.2) for D,r in itertools.product((.01,.02,.03,.04),(.005,.015))]+[(.01,.005,2.),(.02,.005,2.),(.01,.015,2.),(.02,.015,2.)]]
    if stage=='screen2':
        return [mk(f'screen2_depth{d}_adapt{a}_dip{dip}',depth_scale=d,adapt=a,dipole=dip,D=.015,restore=.005,reservoir=.003,duration=850.) for d,a,dip in [(1.,115.,False),(1.,220.,True),(1.,220.,False),(.5,115.,True),(.5,115.,False),(.25,115.,True),(.25,115.,False),(0.,115.,True),(0.,115.,False),(.5,220.,True)]]
    viable=dict(depth_scale=.25,D=.015,restore=.005,reservoir=.003,duration=1500.,diagnostics=True)
    def v(name,**kw):return mk(name,**(viable|kw))
    if stage=='target':
        pairs=[(1.,'intact'),(.4,'intact'),(1.,'dipole_only'),(.4,'dipole_only'),
               (1.,'uncoupled'),(1.,'no_dipole'),(1.,'injured_dipole'),(.4,'injured_dipole'),
               (1.,'dynamic'),(1.,'stabilized')]
        return ([v(f'target_o{o}_{mode}',oxygen=o,mode=mode) for o,mode in pairs]
                + [v(f'target_o{o}_sham',oxygen=o,sham=True) for o in (1.,.4)]
                + [v(f'target_delayed_{d}',mode='dipole_only',delay=d) for d in (5.,15.,30.)])
    if stage=='targetpair':
        return [v(f'targetpair_o{o}_{mode}_{interval}',oxygen=o,mode=mode,interval=interval,duration=interval+1000) for o,mode,interval in itertools.product((1.,.4),('intact','dipole_only'),(600.,1000.))]
    if stage=='recurrent_single_controls':
        return [v(f'single_d0_o{o}_{mode}',depth_scale=0.,oxygen=o,mode=mode,duration=1600.,diagnostics=False) for o,mode in itertools.product((1.,.4),('intact','dipole_only'))]
    if stage=='recurrent_robustness':
        return [v(f'repeat_d{d}_o{o}_{mode}',depth_scale=d,oxygen=o,mode=mode,interval=600.,duration=1600.,diagnostics=False) for d,o,mode in itertools.product((0.,.125),(1.,.4),('intact','dipole_only'))]
    if stage=='targetgrid':
        return [v(f'targetgrid_{nx}x{ny}_{dt}_{mode}_q{q}_n{dn}',nx=nx,ny=ny,dt=dt,mode=mode,quadrature=q,distance_norm=dn,duration=1000.,diagnostics=False) for nx,ny,dt,mode,q,dn in [(32,16,.05,'intact',True,False),(32,16,.05,'dipole_only',True,False),(52,24,.05,'intact',True,False),(52,24,.05,'no_dipole',True,False),(52,24,.05,'dipole_only',True,False),(32,16,.1,'intact',True,True),(32,16,.1,'dipole_only',True,True),(32,16,.1,'injured_dipole',True,True),(32,16,.1,'intact',False,False)]]
    raise ValueError(stage)

def evaluate(c):
    start=time.monotonic();row=dict(c);name=c['name']
    try:
        mesh=generate_folded_strip_mesh(nx=c['nx'],ny=c['ny'],length_mm=22,width_mm=10,fold_depth_mm=c['depth'],fold_sigma_mm=1.5)
        xy=mesh.vertices[:,:2];targets=[(11,-4),(11,-2.5),(11,0),(11,2.5),(11,4)]
        verts=tuple(int(np.argmin(np.sum((xy-np.array(x))**2,axis=1))) for x in targets)
        mode=c['mode'];mt=MicrotubuleDynamics(drive_mode='wavefront',alpha_sigma=0.,c_m=0.)
        if mode in ('intact','no_dipole'):mt=replace(mt,k_depol=0.)
        elif mode=='dynamic':mt=replace(mt,alpha_sigma=.2,c_m=.1)
        elif mode=='dipole_only':pass
        elif mode=='injured':mt=replace(mt,initial_integrity=.5,alpha_sigma=.2,c_m=.1)
        elif mode=='injured_dipole':mt=replace(mt,initial_integrity=.5)
        elif mode=='uncoupled':mt=replace(mt,alpha_d=0.)
        elif mode=='stabilized':mt=replace(mt,k_depol=.05,alpha_sigma=.2,c_m=.1)
        else:raise ValueError(mode)
        p=MechanisticSurfaceParams(final_t_end=c['duration'],microtubules=mt,oxygen_clamp=c['oxygen'],D0=c['D'],depth_decay=1.10*c['depth_scale'],ecs_depth_volume_fraction_loss=.28*c['depth_scale'],ecs_depth_tortuosity_gain=.35*c['depth_scale'],ecs_thickness_volume_fraction_loss=.10*c['depth_scale'],ecs_thickness_tortuosity_gain=.10*c['depth_scale'],thickness_transport_gain=.20*c['depth_scale'],stim_radius_mm=c['stim_radius'],dipole_field_gain=c['gain'],pulse_gate_low=c['gate_low'],pulse_gate_high=c['gate_high'],pulse_mt_delay_s=c['delay'],dipole_distance_normalization=c['distance_norm'],pulse_diagnostics=c['diagnostics'],pulse_recovery=True,pulse_adapt_tau=c['adapt'],pulse_restore_rate=c['restore'],pulse_reservoir_rate=c['reservoir'],pulse_strict=True,pulse_conserve_amount=c['conserve'],dipole_quadrature=c['quadrature'],dipole_source_scaling=c['source'],enable_dipole_alignment=c['dipole'] and mode!='no_dipole',second_stimulus_s=c['interval'])
        if not c['swelling']:p=replace(p,ecs_swelling_volume_fraction_gain=0.,ecs_swelling_tortuosity_gain=0.)
        if c['sham']:p=replace(p,stimulus_k_e=p.k_e_rest,stimulus_na_e_drop=0.,stimulus_theta=0.,pulse_perturbation_mM=.1)
        dp,dn,*_=build_surface_fields(mesh,p);ops=build_surface_operators(mesh,dp,dn);dt=min(c['dt'],_auto_dt(ops,p));p=replace(p,dt=dt)
        out=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=verts[0],trace_vertices=verts,track_recovery=True)
        mtout=out.microtubule_readout;rec=out.recovery_readout;arr=out.arrival_times;rr=rec.recovery_times_s;arr2=rec.recurrent_arrival_times_s
        i=np.array(verts);a=arr[i];b=arr2[i];dist=dijkstra(ops.graph,indices=verts[1]);length=dist[verts[-2]]
        def speed(t):return float(60*length/(t[-2]-t[1])) if np.all(np.isfinite(t)) and np.all(np.diff(t)>0) else np.nan
        w=ops.lumped_mass/ops.lumped_mass.sum();final=np.stack([out.potassium_e,out.sodium_e,out.chloride_e,out.potassium_i,out.sodium_i,out.chloride_i],axis=1);base=np.array([3.5,145,112,140,18,7]);tr=mtout.traces;env=mtout.ecog_envelope;tt=mtout.times_s;mid=tr[:,2];nadir=int(np.argmin(env));local=np.power(mid[:,0],mt.eta_d)
        recovered_after=bool(np.isfinite(rr[verts[0]]) and c['interval'] and rr[verts[0]]<c['interval']);second=speed(b) if recovered_after and np.all(b>=c['interval']) else np.nan
        row.update(status='ok',vertices=len(xy),dt_used=dt,recruited=float(w@np.isfinite(arr)),recovered=float(w@np.isfinite(rr)),ordered=bool(np.all(np.diff(a)>0)),speed=speed(a),speed2=second,recurrence_fraction=float(w@np.isfinite(arr2)),source_recovered_before_second=recovered_after,arrivals=a.tolist(),repolarization=rr[i].tolist(),recurrent=b.tolist(),min_env=float(env[nadir]),nadir_s=float(tt[nadir]),end_env=float(env[-1]),mid_env_at_repol=float(np.interp(rr[verts[2]],tt,local)) if np.isfinite(rr[verts[2]]) else np.nan,median_m_nadir=float(np.median(rec.minimum_mt_integrity[np.isfinite(arr)])) if np.any(np.isfinite(arr)) else np.nan,final_max_ke=float(out.potassium_e.max()),final_max_vm=float(out.membrane_voltage_mv.max()),final_max_theta=float(out.activation.max()),final_max_ion_deviation=float(np.max(np.abs(final-base))),late_max_ke=float(np.max(tr[tt>=tt[-1]-100,:,5])),late_max_vm=float(np.max(tr[tt>=tt[-1]-100,:,4])))
        if out.pulse_diagnostic_summary:row.update(out.pulse_diagnostic_summary)
        stride=max(1,round(1./dt));sel=np.union1d(np.arange(0,len(tt),stride),[len(tt)-1,nadir]);np.savez_compressed(OUT/(name+'.npz'),times=tt[sel],traces=tr[sel],envelope=env[sel],arrivals=arr,recovery=rr,recurrent=arr2,vertices=mesh.vertices,faces=mesh.faces,final_ions=final,final_mt=mtout.final_integrity)
    except Exception as e:
        row.update(status='error',error=repr(e))
    row['runtime_s']=round(time.monotonic()-start,2)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='pilot');p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int);args=p.parse_args();cs=cases(args.stage);cs=cs[:args.limit] if args.limit else cs;path=OUT/(args.stage+'.jsonl');rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool,open(path,'w') as f:
        futures=[pool.submit(evaluate,c) for c in cs]
        for fut in as_completed(futures):
            r=fut.result();rows.append(r);f.write(json.dumps(r)+'\n');f.flush();print({k:r.get(k) for k in ('name','status','recruited','recovered','speed','speed2','final_max_ke','final_max_ion_deviation','error','runtime_s')},flush=True)
    keys=list(dict.fromkeys(k for r in rows for k in r));
    with open(OUT/(args.stage+'.csv'),'w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
