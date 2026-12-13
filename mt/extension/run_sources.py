import os,sys,concurrent.futures as cf
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd
root=Path(sys.argv[1]).resolve()/'mt/csd_v06'
sys.path.insert(0,str(root/'scripts'))
import run_v07 as driver,csd_sulcus.surface_mechanistic as sm
out=Path(__file__).resolve().parent
driver.OUT=out/'raw';driver.OUT.mkdir(exist_ok=True)
src=Path(sm.__file__).read_text()
mark='        electric_potential = _electric_potential('
assert src.count(mark)==1
patch="""
        if variant!='original':
            a=ecs_volume_fraction
            b=1-a
            r=params.pulse_restore_rate*oxygen
            h=(gradient_counterflux(r,a,b,potassium_e,potassium_i,params.k_e_rest,params.k_i_rest)
              +gradient_counterflux(r,a,b,sodium_e,sodium_i,params.na_e_rest,params.na_i_rest)
              -gradient_counterflux(r,a,b,chloride_e,chloride_i,params.cl_e_rest,params.cl_i_rest))
            channel=delta_i_k+delta_i_na+delta_i_cl
            weighted=channel+params.pump_flux_scale/params.membrane_flux_scale*delta_pump
            total=weighted+h/params.membrane_flux_scale
            if variant=='cal':
                mass=phi_operators.lumped_mass
                for j,current in enumerate((net_membrane_current,weighted,total)):
                    v=phi_solver(mass*(dipole_interaction@current))
                    v-=np.average(v,weights=mass)
                    sums[j]+=mass@(v*v)
            else:
                net_membrane_current=scale*(weighted if variant=='pump' else total)
"""
exec(compile(src.replace(mark,patch+mark),sm.__file__,'exec'),sm.__dict__)
driver.run_mechanistic_surface_simulation=sm.run_mechanistic_surface_simulation
def run(job):
    v,m,s=job
    sm.variant=v;sm.scale=s;sm.sums=np.zeros(3)
    c=driver.task_list('priority')[0].copy()
    c.update(name=v+'_'+m,mode='intact' if m=='sham' else m,sham=m=='sham')
    row=driver.run(c)
    print(v,m,s,row.get('speed_interp'),row.get('error'),flush=True)
    assert row['status']=='ok',row
    return row|dict(variant=v,scale=s)
if __name__=='__main__':
    rows=[run(('cal','intact',1.))]
    scale=np.sqrt(sm.sums[0]/sm.sums)
    print(scale,flush=True)
    jobs=[(v,m,s) for v,s in zip(['original','pump','total'],scale) for m in ['dipole_only','intact','sham'] if (v!='original' or m=='dipole_only')]+[('original','no_dipole',1.)]
    with cf.ProcessPoolExecutor(4) as ex:
        for f in cf.as_completed([ex.submit(run,j) for j in jobs]):
            rows.append(f.result());pd.DataFrame(rows).to_csv(out/'sources.csv',index=False)
