"""Re-run the published synthetic geometry panel with matched unstimulated controls."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,csv,json,argparse,time
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import MechanisticSurfaceParams,run_mechanistic_surface_simulation,mechanistic_surface_arrival_speed_mm_min
from run_surface_representative import choose_auto_vertices
OUT=ROOT/'results/v06';OUT.mkdir(exist_ok=True)
def run(task):
    depth,sigma,dip,sham=task;t=time.monotonic()
    mesh=generate_folded_strip_mesh(nx=52,ny=24,length_mm=22.,width_mm=10.,fold_depth_mm=depth,fold_sigma_mm=sigma)
    s,u,v=choose_auto_vertices(mesh);p=MechanisticSurfaceParams(final_t_end=210.,enable_dipole_alignment=dip,enable_vascular_feedback=False)
    if sham:p=replace(p,stimulus_k_e=p.k_e_rest,stimulus_na_e_drop=0.,stimulus_theta=0.)
    o=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=s)
    a=o.arrival_times;w=o.operators.lumped_mass/o.operators.lumped_mass.sum();name=f'legacy_d{depth}_s{sigma}_dip{dip}_sham{sham}'
    row=dict(name=name,depth=depth,sigma=sigma,dipole=dip,sham=sham,dt=o.dt_used,source=a[s],upstream=a[u],downstream=a[v],delay=a[v]-a[u],speed=mechanistic_surface_arrival_speed_mm_min(o,u,v),fraction=float(w@np.isfinite(a)),first=float(np.nanmin(a)) if np.isfinite(a).any() else np.nan,final_max_vm=float(o.membrane_voltage_mv.max()),runtime_s=time.monotonic()-t)
    np.savez_compressed(OUT/(name+'.npz'),arrivals=a,vertices=mesh.vertices,faces=mesh.faces,probes=np.array([s,u,v]))
    return row
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--sham-only',action='store_true');args=p.parse_args()
    geoms=[(0.,1.5)]+[(d,s) for d in (1.2,1.8,2.4,3.0) for s in (1.1,1.5,1.9)]
    tasks=[(d,s,dip,sham) for d,s in geoms for dip in (False,True) for sham in ((True,) if args.sham_only else (False,True))]
    rows=[];path=OUT/'legacy_panel.jsonl'
    if path.exists():
        rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        done={r['name'] for r in rows};tasks=[(d,s,di,sh) for d,s,di,sh in tasks if f'legacy_d{d}_s{s}_dip{di}_sham{sh}' not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool,path.open('a') as f:
        futures=[pool.submit(run,t) for t in tasks]
        for future in as_completed(futures):
            row=future.result();rows.append(row);f.write(json.dumps(row)+'\n');f.flush();print(row,flush=True)
    with (OUT/'legacy_panel.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
