"""Fixed-probe substep measurement and structural-feedback strength by delay study."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,time,csv,argparse,itertools
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.integrate import quad
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import MechanisticSurfaceParams,run_mechanistic_surface_simulation
from csd_sulcus.microtubules import MicrotubuleDynamics
OUT=ROOT/'results/v07';OUT.mkdir(exist_ok=True)
def task_list(stage):
    base=dict(nx=23,ny=21,dt=.05,depth=2.4,sigma=1.5,depth_scale=.25,oxygen=1.,mode='intact',delay=15.,gain=1.5,distance_norm=True,sham=False,D=.015,restore=.005,reservoir=.003,adapt=115.,duration=500.,interval=None,strength=1.,k_depol=.25)
    def mk(**kw):
        c=base|kw;c['name']='_'.join(f'{k}{c[k]}' for k in ['nx','ny','dt','depth','sigma','depth_scale','oxygen','mode','delay','gain','distance_norm','sham','D','restore','reservoir','adapt','interval','strength','k_depol']);
        if c['duration']!=500.: c['name']+=f'_t{c["duration"]}'
        return c
    if stage=='priority':
        return [mk(mode='intact')] + [mk(mode='dynamic',strength=g,delay=d) for g,d in itertools.product((0.,1.,2.,4.),(0.,5.,10.,15.,30.))] + [mk(mode='dipole_only',oxygen=o,k_depol=k) for o,k in itertools.product((1.,.4),(.025,.05,.10,.25))]
    if stage=='paired_refinement':
        return [mk(nx=nx,ny=ny,dt=dt,mode=m,delay=15.,duration=250.) for nx,ny,dt in [(33,41,.05),(33,41,.025),(45,61,.05)] for m in ('intact','dipole_only')] + [mk(depth=3.,sigma=1.1,mode=m,duration=300.) for m in ('intact','dipole_only','no_dipole')]
    if stage=='timing_refinement':
        return [mk(nx=nx,ny=ny,mode='dynamic',strength=4.,delay=d,duration=250.) for nx,ny in [(33,41),(45,61)] for d in (0.,5.,10.,15.,30.)]
    if stage=='grid':
        return [mk(nx=nx,ny=ny,mode=mode) for nx,ny in [(23,21),(33,41),(45,61)] for mode in ('intact','dipole_only','no_dipole')]+[mk(nx=33,ny=41,mode=m,dt=.025) for m in ('intact','dipole_only')]
    if stage=='timing':
        return [mk(mode=m,delay=d) for d,m in itertools.product((0.,5.,30.),('dipole_only','dynamic'))]
    if stage=='doubled_restriction':
        return [mk(depth_scale=.5,mode='intact')] + [mk(depth_scale=.5,mode='dynamic',strength=g,delay=d) for g,d in itertools.product((2.,4.),(0.,15.,30.))]
    if stage=='controls':
        return [mk(nx=23,ny=21,mode=m,oxygen=o,sham=sh,duration=1500.) for o,m,sh in [(1.,'intact',True),(.4,'intact',True),(.4,'intact',False),(.4,'dipole_only',False),(1.,'dipole_only',False),(1.,'intact',False),(1.,'uncoupled',False)]]
    if stage=='coupling':
        return [mk(mode=m,depth_scale=d,gain=g,distance_norm=dn,oxygen=o) for d,g,dn,o in [(0.,1.5,True,1.),(.25,1.5,False,1.),(.25,0.,True,1.),(.25,3.,True,1.),(.25,1.5,True,.4),(.5,1.5,True,1.)] for m in ('intact','dipole_only','dynamic')]
    if stage=='recurrent':
        return [mk(mode=m,depth_scale=0.,oxygen=o,duration=1600.,interval=600.,nx=23,ny=21) for o,m in itertools.product((1.,.4),('intact','dipole_only','dynamic','uncoupled'))]
    raise ValueError(stage)
def run(c):
    start=time.monotonic();r=c.copy()
    try:
        mesh=generate_folded_strip_mesh(nx=c['nx'],ny=c['ny'],length_mm=22.,width_mm=10.,fold_depth_mm=c['depth'],fold_sigma_mm=c['sigma'])
        xy=mesh.vertices[:,:2];loc=[(11,-4),(11,-2.5),(11,0),(11,2.5),(11,4)]
        ii=np.array([np.argmin(np.sum((xy-np.asarray(x))**2,axis=1)) for x in loc]);assert np.max(np.abs(xy[ii]-np.array(loc)))<1e-10
        rdist=np.linalg.norm(mesh.vertices-mesh.vertices[ii[0]],axis=1)
        z=np.clip((rdist-.8)/.9,0,1);profile=1-z*z*(3-2*z)
        mode=c['mode'];mt=MicrotubuleDynamics(drive_mode='wavefront',alpha_sigma=0.,c_m=0.,k_depol=c['k_depol'])
        if mode in ('intact','no_dipole'):mt=replace(mt,k_depol=0.)
        elif mode=='dynamic':mt=replace(mt,alpha_sigma=.2*c['strength'],c_m=.1*c['strength'])
        elif mode=='uncoupled':mt=replace(mt,alpha_d=0.)
        elif mode=='injured_dipole':mt=replace(mt,initial_integrity=.5)
        elif mode!='dipole_only':raise ValueError(mode)
        d=c['depth_scale']
        p=MechanisticSurfaceParams(final_t_end=c['duration'],dt=c['dt'],microtubules=mt,oxygen_clamp=c['oxygen'],D0=c['D'],depth_decay=1.1*d,ecs_depth_volume_fraction_loss=.28*d,ecs_depth_tortuosity_gain=.35*d,ecs_thickness_volume_fraction_loss=.10*d,ecs_thickness_tortuosity_gain=.10*d,thickness_transport_gain=.20*d,dipole_field_gain=c['gain'],pulse_mt_delay_s=c['delay'],dipole_distance_normalization=c['distance_norm'],pulse_diagnostics=True,pulse_recovery=True,pulse_adapt_tau=c['adapt'],pulse_restore_rate=c['restore'],pulse_reservoir_rate=c['reservoir'],pulse_strict=True,pulse_conserve_amount=True,dipole_quadrature=True,dipole_source_scaling=True,enable_dipole_alignment=mode!='no_dipole',second_stimulus_s=c['interval'])
        if c['sham']:p=replace(p,stimulus_k_e=p.k_e_rest,stimulus_na_e_drop=0.,stimulus_theta=0.,pulse_perturbation_mM=.1)
        o=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=int(ii[0]),trace_vertices=tuple(ii),track_recovery=True,stimulus_profile=profile)
        a=o.arrival_times;rec=o.recovery_readout;rr=rec.recovery_times_s;b=rec.recurrent_arrival_times_s;w=o.operators.lumped_mass/o.operators.lumped_mass.sum()
        # Exact geodesic along x=11 on the Gaussian extrusion. Across-bank distance is grid independent.
        length=quad(lambda y:np.sqrt(1+(c['depth']*y/c['sigma']**2*np.exp(-.5*(y/c['sigma'])**2))**2),-2.5,2.5,epsabs=1e-12)[0]
        def speed(arr):
            t=arr[ii];return 60*length/(t[3]-t[1]) if np.all(np.isfinite(t)) and np.all(np.diff(t)>0) else np.nan
        mtout=o.microtubule_readout;tt=mtout.times_s;env=mtout.ecog_envelope;tr=mtout.traces;final=np.stack([o.potassium_e,o.sodium_e,o.chloride_e,o.potassium_i,o.sodium_i,o.chloride_i],axis=1)
        second=speed(b) if c['interval'] is not None and np.isfinite(rr[ii[0]]) and rr[ii[0]]<c['interval'] and np.all(b[ii]>=c['interval']) else np.nan
        r.update(status='ok',recruited=float(w@np.isfinite(a)),recovered=float(w@np.isfinite(rr)),speed=speed(a),speed2=second,arrivals=a[ii].tolist(),repolarization=rr[ii].tolist(),recurrent=b[ii].tolist(),recurrence_fraction=float(w@np.isfinite(b)),min_env=float(env.min()),end_env=float(env[-1]),final_max_ion_deviation=float(np.max(np.abs(final-[3.5,145,112,140,18,7]))),stimulus_area=float(o.operators.lumped_mass@profile),**o.pulse_diagnostic_summary)
        # Native time coordinates and voltage samples bracket the first eligible crossing.
        sub=np.full(len(ii),np.nan); brackets=[]
        for j,at in enumerate(a[ii]):
            if not np.isfinite(at): continue
            k=int(round(at/c['dt'])); v0,v1=tr[k-1:k+1,j,4] if k else (np.nan,tr[0,j,4])
            if k>0 and v0 < p.arrival_voltage_threshold_mv <= v1:
                sub[j]=tt[k-1]+(tt[k]-tt[k-1])*(p.arrival_voltage_threshold_mv-v0)/(v1-v0)
            brackets.append([j,k,float(v0),float(v1)])
        transit=float(sub[3]-sub[1]) if np.isfinite(sub[[1,3]]).all() and sub[3]>sub[1] else np.nan
        ordered=np.all(np.isfinite(sub[1:])) and np.all(np.diff(sub[1:])>0)
        at=a[ii[2]]
        r.update(interpolated_arrivals=sub.tolist(),crossing_brackets=brackets,transit_interp=transit,speed_interp=60*length/transit if ordered and transit>0 else np.nan,ordered_interp=bool(ordered),fundal_m_at_local240=float(np.interp(at+240,tt,tr[:,2,0])) if np.isfinite(at) and at+240<=tt[-1] else np.nan,fundal_m_at_stim240=float(np.interp(240,tt,tr[:,2,0])),fundal_min_m=float(tr[:,2,0].min()))
        stride=max(1,round(.5/c['dt']));sel=np.union1d(np.arange(0,len(tt),stride),[len(tt)-1,np.argmin(env)]);np.savez_compressed(OUT/(c['name']+'.npz'),times=tt[sel],traces=tr[sel],envelope=env[sel],arrivals=a,recovery=rr,recurrent=b,vertices=mesh.vertices,faces=mesh.faces,final_ions=final,final_mt=mtout.final_integrity,probes=ii,stimulus_profile=profile,full_probe_times=tt,full_probe_voltage=tr[:,:,4])
    except Exception as e:r.update(status='error',error=repr(e))
    r['runtime_s']=round(time.monotonic()-start,2);return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--limit',type=int);args=p.parse_args();path=OUT/(args.stage+'.jsonl');rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else [];done={r['name'] for r in rows};cs=[c for c in task_list(args.stage) if c['name'] not in done];cs=cs[:args.limit] if args.limit else cs
    with ProcessPoolExecutor(max_workers=args.workers) as pool,path.open('a') as f:
        for future in as_completed([pool.submit(run,c) for c in cs]):
            r=future.result();rows.append(r);f.write(json.dumps(r)+'\n');f.flush();print({k:r.get(k) for k in ('name','status','recruited','recovered','speed','speed2','min_env','runtime_s','error')},flush=True)
    keys=list(dict.fromkeys(k for r in rows for k in r));
    with (OUT/(args.stage+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
