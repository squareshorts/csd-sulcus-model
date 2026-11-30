"""Empirical microtubule-loss calibration against Kirov et al. (2020)."""
import importlib.util, json, csv
from pathlib import Path
from dataclasses import replace
import numpy as np
spec=importlib.util.spec_from_file_location('runv06',Path(__file__).with_name('run_v06_convergence.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
Original=m.MicrotubuleDynamics
class KirovCalibratedMT(Original):
    def __init__(self,*args,**kwargs):
        kwargs.setdefault('k_depol',0.10)
        super().__init__(*args,**kwargs)
m.MicrotubuleDynamics=KirovCalibratedMT
out=Path('results/v06_calibrated');out.mkdir(parents=True,exist_ok=True);m.OUT=out
configs=[]
configs += [c for c in m.task_list('geometry') if c['mode']=='dipole_only']
configs += [c for c in m.task_list('timing') if c['mode']=='dynamic']
configs += [c for c in m.task_list('controls') if c['mode']=='dipole_only' and not c['sham']]
rows=[]
for c in configs:
    c=c.copy();c['name']=c['name']+'_kdep0.10'
    r=m.run(c);rows.append(r)
    print({k:r.get(k) for k in ['name','status','speed','min_env','median_mt_at_arrival','runtime_s','error']},flush=True)
    if r['status']!='ok': raise RuntimeError(r)
keys=list(dict.fromkeys(k for r in rows for k in r))
with (out/'calibrated_results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
(out/'calibration_summary.json').write_text(json.dumps({'k_depol_s-1':0.10,'empirical_target_microtubule_density_fraction':0.363,'source':'Kirov et al. 2020, Cerebral Cortex 30:5517-5531, doi:10.1093/cercor/bhaa134','runs':len(rows)},indent=2))
