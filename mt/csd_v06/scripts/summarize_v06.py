"""Summarize surface propagation and independent dendritic current-dipole calculations."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/v06';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)

def save(fig,name):
    fig.tight_layout();fig.savefig(FIG/(name+'.png'),dpi=240,bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def pair(frame,index):
    p=frame.pivot(index=index,columns='mode',values='speed').reset_index();p.columns.name=None
    for m in ('dipole_only','dynamic','no_dipole'):
        if m in p:p[m+'_pct']=100*(p[m]/p.intact-1)
    return p

def main():
    legacy=pd.read_csv(OUT/'legacy_panel.csv');a=legacy.pivot(index=['depth','sigma','dipole'],columns='sham',values='downstream').reset_index().rename(columns={False:'stimulated_s',True:'unstimulated_s'});a['advance_s']=a.unstimulated_s-a.stimulated_s;a.to_csv(OUT/'legacy_distal_comparison.csv',index=False)
    s=legacy[legacy.sham];fold=a[a.depth>0]
    fig,ax=plt.subplots(figsize=(7,3.8));
    for dip,g in a.groupby('dipole'):
        x=np.arange(len(g))+(0.12 if dip else -.12);ax.scatter(x,g.advance_s,label='Aligned dipoles' if dip else 'Dipoles disabled',marker='s' if dip else 'o')
    ax.axhline(0,color='0.35',lw=1);ax.set_xticks(np.arange(len(g)),[f'{d:g}/{sig:g}' for d,sig in zip(g.depth,g.sigma)],rotation=55,ha='right');ax.set_xlabel('Fold depth / width parameter (mm)');ax.set_ylabel('Distal arrival advance vs unstimulated (s)');ax.legend(frameon=False);save(fig,'legacy_distal_advance')
    grid=pd.read_csv(OUT/'grid.csv');gp=pair(grid,['nx','ny','dt']);gp.to_csv(OUT/'grid_pairs.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3.8));
    for m,g in grid[grid.dt==.05].groupby('mode'):
        g=g.sort_values('ny');ax.plot(g.nx*g.ny,g.speed,'o-',label=m.replace('_',' '))
    g=grid[(grid.dt==.025)&(grid['mode']=='intact')];ax.scatter(g.nx*g.ny,g.speed,marker='x',label='Half time step');ax.set_xlabel('Mesh vertices');ax.set_ylabel('Cross-fold velocity (mm/min)');ax.legend(frameon=False);save(fig,'fixed_coordinate_convergence')
    coupling=pd.read_csv(OUT/'coupling.csv');cp=pair(coupling,['depth_scale','oxygen','gain','distance_norm']);cp.to_csv(OUT/'coupling_pairs.csv',index=False)
    # Include delayed and immediate disassembly at the identical stimulus and fixed probe coordinates.
    timing=pd.read_csv(OUT/'timing.csv') if (OUT/'timing.csv').exists() else None
    if timing is not None:
        ctl=coupling[(coupling.depth_scale==.25)&(coupling.oxygen==1)&(coupling.gain==1.5)&(coupling.distance_norm==True)]
        # The reference geometry at gain=1.5 is in the grid, while dynamic is also in controls from v05;
        # stage timing includes the new comparison at 15 seconds if it was run.
        intact=grid[(grid.nx==23)&(grid.ny==21)&(grid.dt==.05)&(grid['mode']=='intact')].iloc[0].speed
        t=pd.concat([timing,grid[(grid.nx==23)&(grid.ny==21)&(grid.dt==.05)&(grid['mode']=='dipole_only')]],ignore_index=True)
        t['pct_vs_intact']=100*(t.speed/intact-1);t.to_csv(OUT/'timing_comparison.csv',index=False)
    controls=pd.read_csv(OUT/'controls.csv') if (OUT/'controls.csv').exists() else None
    recs=[];envs=[]
    if controls is not None:
        for o in (1.,.4):
            sham=controls[(controls.oxygen==o)&controls.sham].iloc[0]
            with np.load(OUT/(sham['name']+'.npz')) as z:baseline=z['final_ions']
            for _,row in controls[(controls.oxygen==o)&(~controls.sham)].iterrows():
                with np.load(OUT/(row['name']+'.npz')) as z:
                    dif=z['final_ions']-baseline;tt=z['times'];env=z['envelope'];k=env.argmin();threshold=(1+env[k])/2
                    crossings=np.flatnonzero(env[k:]>=threshold)
                    half=float(np.interp(threshold,env[k+crossings[0]-1:k+crossings[0]+1],tt[k+crossings[0]-1:k+crossings[0]+1])-tt[k]) if len(crossings) and crossings[0]>0 else np.nan
                    recs.append(dict(oxygen=o,mode=row['mode'],max_abs_ion_difference_mM=float(np.max(abs(dif))),mean_abs_ion_difference_mM=float(np.mean(abs(dif))),max_abs_K_e_difference_mM=float(np.max(abs(dif[:,0]))),envelope_nadir=float(env[k]),envelope_half_recovery_s=half))
                    if row['mode']=='dipole_only':envs.append((o,tt,env))
        pd.DataFrame(recs).to_csv(OUT/'oxygen_matched_recovery.csv',index=False)
        fig,ax=plt.subplots(figsize=(7,3.8));
        for o,t,e in envs:ax.plot(t/60,e,label=f'Oxygen fraction {o:g}')
        ax.set_xlabel('Time after stimulus (min)');ax.set_ylabel('Hypothetical structural envelope');ax.set_ylim(0,1.03);ax.legend(frameon=False);save(fig,'structural_proxy_recovery')
    cables=[];cstats=[]
    for name,lab in [('cable_sweep','Coherent'),('cable_sweep_independent','Independent')]:
        x=pd.read_csv(OUT/(name+'.csv'));x['input']=lab;cables.append(x);ten=x[x.freq==10]
        for neck,g in ten.groupby('neck'):
            cstats.append(dict(input=lab,neck=neck,cross_section_fraction=neck**2,n=len(g),minimum=g.dipole_ratio.min(),q05=g.dipole_ratio.quantile(.05),median=g.dipole_ratio.median(),q95=g.dipole_ratio.quantile(.95),maximum=g.dipole_ratio.max(),n_at_most_20pct=int((g.dipole_ratio<=.2).sum()),n_at_most_50pct=int((g.dipole_ratio<=.5).sum()),n_amplified=int((g.dipole_ratio>1).sum())))
    c=pd.DataFrame(cstats);c.to_csv(OUT/'cable_summary_10hz.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4));
    for lab,g in c.groupby('input'):
        ax.plot(g.neck,g['median'],'o-',label=lab);ax.fill_between(g.neck,g.q05,g.q95,alpha=.15)
    ax.axhline(.2,color='0.4',ls=':',label='20% amplitude');ax.axhline(1,color='0.4',ls='--');ax.set_xlabel('Minimum dendritic radius / intact radius');ax.set_ylabel('10-Hz dipole amplitude / intact amplitude');ax.legend(frameon=False);save(fig,'dendritic_attenuation')
    x=cables[0];g=x[x.scalar_matched_gain<=.5];fstats=g.groupby('freq').agg(phase_median=('phase_shift_deg','median'),phase_q05=('phase_shift_deg',lambda a:a.quantile(.05)),phase_q95=('phase_shift_deg',lambda a:a.quantile(.95)),gain_residual_median=('scalar_residual_ratio','median'),gain_residual_q05=('scalar_residual_ratio',lambda a:a.quantile(.05)),gain_residual_q95=('scalar_residual_ratio',lambda a:a.quantile(.95))).reset_index();fstats.to_csv(OUT/'cable_scalar_gain_falsification.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3.8));ax.plot(fstats.freq,fstats.gain_residual_median,'o-');ax.fill_between(fstats.freq,fstats.gain_residual_q05,fstats.gain_residual_q95,alpha=.2);ax.axhline(0,color='0.4',ls='--');ax.set_xlabel('Frequency (Hz)');ax.set_ylabel('Dipole gain minus 10-Hz matched scalar gain');save(fig,'spectral_falsification')
    geom=pd.read_csv(OUT/'geometry.csv') if (OUT/'geometry.csv').exists() else None
    if geom is not None:
        ge=pair(geom,['depth','sigma']);ge.to_csv(OUT/'geometry_pairs.csv',index=False)
        fig,ax=plt.subplots(figsize=(7,3.8));
        for m,g in geom.groupby('mode'):
            g=g.sort_values(['depth','sigma']);ax.plot(range(len(g)),g.speed,'o-',label=m.replace('_',' '))
        ax.set_xticks(np.arange(len(g)),[f'{d:g}/{sig:g}' for d,sig in zip(g.depth,g.sigma)],rotation=55,ha='right');ax.set_xlabel('Fold depth / width parameter (mm)');ax.set_ylabel('Cross-fold velocity (mm/min)');ax.legend(frameon=False);save(fig,'corrected_geometry_panel')
    stats=dict(legacy_shams=len(s),legacy_all_shams_recruited=bool((s.fraction>.9999).all()),legacy_first_sham_s=[float(s['first'].min()),float(s['first'].max())],folded_distal_advance_s=[float(fold.advance_s.min()),float(fold.advance_s.max())],n_folded_config=len(fold),grid_pairs=gp.to_dict(orient='records'),coupling_pairs=cp.to_dict(orient='records'),oxygen_recovery=recs,geometry_pairs=ge.to_dict(orient='records') if geom is not None else [],cable_10hz=c.to_dict(orient='records'))
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=True))
    print('Summary and figures written.')
if __name__=='__main__':main()
