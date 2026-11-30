"""Matched no-stimulus comparison using the published representative model."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,csv
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import MechanisticSurfaceParams,run_mechanistic_surface_simulation,mechanistic_surface_arrival_speed_mm_min
from run_surface_representative import choose_auto_vertices
OUT=ROOT/'results/v05'
def run(task):
    dip,sham=task;mesh=generate_folded_strip_mesh(nx=64,ny=28,length_mm=22.,width_mm=10.,fold_depth_mm=2.4,fold_sigma_mm=1.5)
    s,u,v=choose_auto_vertices(mesh);p=MechanisticSurfaceParams(final_t_end=220.,enable_dipole_alignment=dip)
    if sham:p=replace(p,stimulus_k_e=p.k_e_rest,stimulus_na_e_drop=0.,stimulus_theta=0.)
    o=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=s)
    a=o.arrival_times;w=o.operators.lumped_mass/o.operators.lumped_mass.sum();name=f'legacy_dip{dip}_sham{sham}'
    row=dict(name=name,dipole=dip,sham=sham,dt=o.dt_used,upstream=a[u],downstream=a[v],speed=mechanistic_surface_arrival_speed_mm_min(o,u,v),fraction=float(w@np.isfinite(a)),first=float(np.nanmin(a)) if np.isfinite(a).any() else np.nan,final_max_vm=float(o.membrane_voltage_mv.max()))
    np.savez_compressed(OUT/(name+'.npz'),arrivals=a,vertices=mesh.vertices,faces=mesh.faces)
    print(row,flush=True);return row
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(run,[(d,s) for d in (False,True) for s in (False,True)]))
    with (OUT/'legacy_controls.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
