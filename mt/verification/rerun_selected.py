"""Independently rerun decisive simulations without replacing the original outputs.
Usage: python rerun_selected.py /path/to/csd_v06
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib,sys,json,tempfile
import numpy as np
import pandas as pd
root=Path(sys.argv[1]).resolve(); sys.path.insert(0,str(root/'scripts'))
m=importlib.import_module('run_v06_convergence')

def worker(task):
 stage,c,tmp=task;m.OUT=Path(tmp)
 actual=m.run(c);expected=pd.read_csv(root/'results/v06'/f'{stage}.csv').set_index('name').loc[c['name']];assert actual['status']=='ok',actual
 for k in ['speed','recruited','recovered','min_env','end_env','median_mt_at_arrival','final_max_ion_deviation','max_mass_balance_relative_error']:
  np.testing.assert_allclose(actual[k],expected[k],rtol=1e-9,atol=1e-12)
 with np.load(Path(tmp)/(c['name']+'.npz')) as a,np.load(root/'results/v06'/(c['name']+'.npz')) as b:
  for k in ['arrivals','recovery','recurrent','final_ions','final_mt','envelope','traces','times']:
   np.testing.assert_allclose(a[k],b[k],rtol=1e-9,atol=1e-11,equal_nan=True)
 return dict(stage=stage,name=c['name'],speed=actual['speed'],nadir=actual['min_env'],recruited=actual['recruited'],recovered=actual['recovered'],status='matched',runtime_s=actual['runtime_s'])
if __name__=='__main__':
 with tempfile.TemporaryDirectory(prefix='csd_repeat_') as tmp:
  tasks=[('controls',c,tmp) for c in m.task_list('controls') if (c['mode']=='dipole_only' and not c['sham']) or (c['mode']=='intact' and c['oxygen']==1.0 and not c['sham'])]
  tasks += [('timing',c,tmp) for c in m.task_list('timing') if c['mode']=='dynamic' and c['delay'] in (0.,30.)]
  with ProcessPoolExecutor(max_workers=3) as p: rows=list(p.map(worker,tasks))
 (Path(__file__).parent/'selected_reruns.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
