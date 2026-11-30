"""Generate quantitative comparisons and figures from completed experiments."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'results/v05';F=P/'figures';F.mkdir(exist_ok=True)

def read(stage):
    f=P/(stage+'.jsonl')
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []

def load(name):return np.load(P/(name+'.npz'))
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=220,bbox_inches='tight');fig.savefig(F/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def tables():
    rows=[]
    for o in (1.,.4):
        d=load(f'target_o{o}_dipole_only');s=load(f'target_o{o}_sham');t=d['times'];e=d['envelope'];i=int(e.argmin());target=(1+e[i])/2;below=np.flatnonzero(e[i:]<target);j=i+below[-1] if len(below) else i
        half=np.interp(target,e[j:j+2],t[j:j+2])-t[i] if j+1<len(t) else np.nan
        rows.append(dict(oxygen=o,envelope_nadir=e[i],nadir_s=t[i],half_recovery_s=half,shared_dipole_law_nadir=.4+.6*e[i],final_envelope=e[-1],max_final_ion_difference_vs_sham=np.abs(d['final_ions']-s['final_ions']).max()))
    with (P/'observation_comparisons.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    rows=[]
    for dip in (False,True):
        a=load(f'legacy_dip{dip}_shamFalse')['arrivals'];b=load(f'legacy_dip{dip}_shamTrue')['arrivals'];valid=np.isfinite(a)&np.isfinite(b);lead=b[valid]-a[valid];rows.append(dict(dipole=dip,paired_vertices=int(valid.sum()),median_stimulus_lead_s=float(np.median(lead)),fraction_stimulus_lead_gt5s=float(np.mean(lead>5)),fraction_stimulus_lead_gt10s=float(np.mean(lead>10)),fraction_stimulus_lead_gt30s=float(np.mean(lead>30)),fraction_sham_first=float(np.mean(lead<0))))
    with (P/'legacy_spatial_comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    rows=[]
    for stage in ('targetpair','recurrent_robustness'):
        allr=read(stage);lookup={(r['depth_scale'],r['oxygen'],r['interval'],r['mode']):r for r in allr if r['status']=='ok'}
        for d,o,i,mode in lookup:
            if mode!='intact' or (d,o,i,'dipole_only') not in lookup:continue
            a=lookup[d,o,i,mode];b=lookup[d,o,i,'dipole_only'];rows.append(dict(stage=stage,depth_restriction=d,oxygen=o,interval_s=i,first_intact=a['speed'],first_MT=b['speed'],second_intact=a['speed2'],second_MT=b['speed2'],second_recruited_intact=a['recurrence_fraction'],second_recruited_MT=b['recurrence_fraction'],first_change_percent=100*(b['speed']/a['speed']-1),second_change_percent=100*(b['speed2']/a['speed2']-1) if np.isfinite(a['speed2']) and np.isfinite(b['speed2']) else np.nan))
    if rows:
        with (P/'paired_comparisons.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def figures():
    fig,axes=plt.subplots(2,2,figsize=(9.5,5.3),sharex=True,sharey=True,layout='constrained')
    for i,dip in enumerate((False,True)):
        for j,sham in enumerate((False,True)):
            a=load(f'legacy_dip{dip}_sham{sham}');v=a['vertices'];tr=tri.Triangulation(v[:,0],v[:,1],a['faces']);im=axes[i,j].tripcolor(tr,a['arrivals'],shading='gouraud',vmin=0,vmax=180,cmap='viridis',rasterized=True);axes[i,j].set_title(f'{"Dipole aligned" if dip else "Dipole disabled"} | {"No stimulus" if sham else "Focal stimulus"}');axes[i,j].set_aspect('equal');axes[i,j].set_xlabel('Longitudinal position (mm)');axes[i,j].set_ylabel('Cross-fold position (mm)')
    fig.colorbar(im,ax=axes,label='First voltage threshold crossing (s)',shrink=.85);save(fig,'legacy_stimulus_and_sham')
    fig,axes=plt.subplots(2,1,figsize=(7.5,6),sharex=True,layout='constrained')
    for o,c,label in [(1.,'#285f9e','Normoxia'),(.4,'#a95f28','40% oxygen')]:
        a=load(f'target_o{o}_dipole_only');t=a['times']/60;env=a['envelope'];local=a['traces'][:,2];axes[0].plot(t,env,color=c,label=f'{label}: structural proxy');axes[0].plot(t,.4+.6*env,color=c,ls='--',label=f'{label}: shared dipole law');axes[1].plot(t,local[:,4],color=c,label=label)
    axes[0].set_ylabel('Normalized electrical proxy');axes[0].set_ylim(0,1.05);axes[0].legend(frameon=False,fontsize=8,ncol=2);axes[1].set_ylabel('Fundal membrane voltage (mV)');axes[1].set_xlabel('Time (min)');axes[1].axhline(-60,ls=':',color='.5');axes[1].legend(frameon=False);save(fig,'electrical_proxy_and_repolarization')
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained');r=read('target');lookup={x['name']:x for x in r};names=['intact','dipole_only','uncoupled','dynamic','stabilized'];labels=['Intact','Dipole only','Uncoupled','Full MT','Stabilized'];vel=[lookup[f'target_o1.0_{x}']['speed'] for x in names];change=100*(np.asarray(vel)/vel[0]-1);axes[0].barh(labels,change,color='#486d91');axes[0].axvline(0,color='.3',lw=.8);axes[0].set_xlabel('First-wave speed change (%)');axes[0].invert_yaxis();axes[0].set_title('Acute MT perturbations');
    cases=[lookup[f'target_delayed_{d}'] for d in (5.,15.,30.)];x=[0,5,15,30];axes[1].plot(x,[lookup['target_o1.0_dipole_only']['median_mt_at_arrival']]+[r['median_mt_at_arrival'] for r in cases],marker='o',label='MT at arrival');axes[1].plot(x,[lookup['target_o1.0_dipole_only']['median_m_nadir']]+[r['median_m_nadir'] for r in cases],marker='s',label='Local minimum');axes[1].set_ylim(0,1.05);axes[1].set_xlabel('MT disassembly delay (s)');axes[1].set_ylabel('Median MT integrity');axes[1].legend(frameon=False);axes[1].set_title('Front timing');save(fig,'mt_interventions_and_timing')

if __name__=='__main__':tables();figures()
