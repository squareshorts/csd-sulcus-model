"""Recompute manuscript measurements directly from completed simulations.
Usage: python verify_results.py /path/to/csd_v06
Requires NumPy, pandas, SciPy and Matplotlib. No simulation is rerun here.
"""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); r=root/'results/v06'; out=Path(__file__).resolve().parent; fig=out/'generated'/'v06';fig.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans','legend.frameon':False})
colors={'intact':'#272727','dipole_only':'#176D85','no_dipole':'#A47443','dynamic':'#A04A36'}
allrows=[]; stats={}
for stage in ['geometry','grid','controls','timing','coupling']:
 d=pd.read_csv(r/(stage+'.csv')); assert (d.status=='ok').all()
 for _,x in d.iterrows():
  with np.load(r/(x['name']+'.npz')) as z:
   a=z['arrivals']; b=z['recovery']; v=z['vertices']; faces=z['faces']; p=z['probes'];
   area=np.linalg.norm(np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]]),axis=1)/2
   w=np.bincount(faces.flatten(),weights=np.repeat(area/3,3),minlength=len(v)); w/=w.sum()
   np.testing.assert_allclose(w@np.isfinite(a),x.recruited,atol=1e-12); np.testing.assert_allclose(w@np.isfinite(b),x.recovered,atol=1e-12)
   assert np.isfinite(z['final_ions']).all()
   if x.sham: assert np.isnan(a).all(); continue
   assert np.isfinite(a).all() and np.isfinite(b).all() and np.all(np.diff(a[p])>0) and np.isnan(z['recurrent']).all()
   D=x.depth; s=x.sigma; length=quad(lambda y:np.sqrt(1+(D*y/s**2*np.exp(-.5*(y/s)**2))**2),-2.5,2.5)[0]
   speed=60*length/(a[p[3]]-a[p[1]])
   np.testing.assert_allclose(speed,x.speed,rtol=1e-12)
   np.testing.assert_allclose(z['envelope'].min(),x.min_env,rtol=1e-12)
   transit_steps=int(round((a[p[3]]-a[p[1]])/x["dt"]))
   allrows.append({'stage':stage,'name':x['name'],'speed':speed,'transit_steps':transit_steps,'recruited':w@np.isfinite(a),'recovered':w@np.isfinite(b),'nadir':z['envelope'].min()})
 stats[stage]={'runs':len(d),'max_amount_residual':d.max_mass_balance_relative_error.max(),'shams':int(d.sham.sum())}
recomputed=pd.DataFrame(allrows);recomputed.to_csv(out/'recomputed_surface.csv',index=False)
g=pd.read_csv(r/'geometry.csv');g['transit_steps']=g.arrivals.apply(lambda v:int(round((json.loads(v)[3]-json.loads(v)[1])/g['dt'].iloc[0])))
p=g.pivot(index=['depth','sigma'],columns='mode',values='speed');pt=g.pivot(index=['depth','sigma'],columns='mode',values='transit_steps');change=pt.dipole_only-pt.intact;no=pt.no_dipole-pt.intact
stats['panel']={'n':len(p),'intact_speed_range':[p.intact.min(),p.intact.max()],'dipole_transit_step_range':[int(change.min()),int(change.max())],'no_dipole_transit_step_range':[int(no.min()),int(no.max())],'flat_speed':p.intact.iloc[0],'max_fold_slowing_pct':100*(1-p.intact.min()/p.intact.iloc[0])}
q=pd.read_csv(r/'grid.csv'); pgrid=q.pivot(index=['nx','ny','dt'],columns='mode',values='speed');stats['grid']=pgrid.reset_index().assign(mt_change_pct=lambda d:100*(d.dipole_only/d.intact-1)).to_dict(orient='records')
c=pd.read_csv(r/'controls.csv');traces={}; recovery=[]
for o in [1.,.4]:
 sham=c[(c.oxygen==o)&c.sham].iloc[0]
 with np.load(r/(sham['name']+'.npz')) as z: baseline=z['final_ions'].copy()
 for _,x in c[(c.oxygen==o)&(~c.sham)].iterrows():
  with np.load(r/(x['name']+'.npz')) as z:
   t=z['times']; e=z['envelope']; k=e.argmin(); target=(1+e[k])/2; ii=np.flatnonzero(e[k:]>=target); half=np.nan
   if len(ii) and ii[0]>0:
    j=k+ii[0];half=np.interp(target,e[j-1:j+1],t[j-1:j+1])-t[k]
   p0=z['probes'][2]; rt=z['recovery'][p0]; local=np.interp(rt,t,z['traces'][:,2,0]);
   recovery.append(dict(oxygen=o,mode=x['mode'],nadir=e[k],half_s=half,local_recovery_time=rt,local_m_at_recovery=local,local_m_power_at_recovery=local**1.5,final_K_difference=np.max(abs(z['final_ions'][:,0]-baseline[:,0])),max_ion_difference=np.max(abs(z['final_ions']-baseline))))
   if x['mode']=='dipole_only':traces[o]=(t.copy(),e.copy(),z['traces'][:,2,:].copy(),rt,z['arrivals'][p0])
stats['recovery']=recovery
npd=lambda row:np.load(r/(row['name']+'.npz'))
with npd(c[(c.oxygen==1)&(~c.sham)&(c['mode']=='intact')].iloc[0]) as a,npd(c[c['mode']=='uncoupled'].iloc[0]) as b:
 assert all(np.array_equal(a[k],b[k],equal_nan=True) for k in ['arrivals','recovery','recurrent','final_ions'])
# Rebuild plots from primary numerical arrays, not pre-existing summary graphics.
f,ax=plt.subplots(1,2,figsize=(9,3.7),layout='constrained');x=np.arange(len(p));
for m in ['intact','dipole_only','no_dipole']:ax[0].plot(x,p[m],'-o',ms=3,label=m.replace('_',' '),color=colors[m]);
ax[0].set_xticks(x,[f'{d:g}/{s:g}' for d,s in p.index],rotation=60,ha='right');ax[0].set(xlabel='Fold depth / width (mm)',ylabel='Cross-fold speed (mm/min)');ax[0].legend(fontsize=8);ax[0].set_title('A  Propagation across geometries',loc='left',fontweight='bold')
ax[1].plot(x,change,'o',color=colors['dipole_only'],label='MT disassembly');ax[1].plot(x,no,'s',mfc='none',color=colors['no_dipole'],label='Dipole disabled');ax[1].axhline(0,lw=.8,color='.5');ax[1].set_xticks(x,[f'{d:g}/{s:g}' for d,s in p.index],rotation=60,ha='right');ax[1].set(xlabel='Fold depth / width (mm)',ylabel='Change in cross-fold transit (steps)');ax[1].set_title('B  Paired transit-time contrast',loc='left',fontweight='bold');ax[1].legend(fontsize=8);f.savefig(fig/'geometry.pdf');plt.close(f)
f,ax=plt.subplots(2,2,figsize=(9,5.5),layout='constrained',sharex='col');
for j,o in enumerate([1.,.4]):
 t,e,tr,rt,at=traces[o];col='#176D85' if o==1 else '#A04A36';t=t/60
 ax[0,j].plot(t,tr[:,4],color=col,lw=1.4);ax[0,j].axvline(rt/60,color='.4',ls='--',lw=1);ax[0,j].axhline(-60,color='.65',ls=':',lw=.8);ax[0,j].set(title=('A  Normoxia' if j==0 else 'B  Low oxygen'),ylabel='Fundal membrane voltage (mV)',xlim=(0,25));
 ax[1,j].plot(t,tr[:,0],label='Local MT integrity',color=col);ax[1,j].plot(t,e,label='Surface structural proxy',color=col,ls='--');ax[1,j].axvline(rt/60,color='.4',ls='--',lw=1);ax[1,j].set(xlabel='Time after stimulus (min)',ylabel='Normalized integrity / proxy',ylim=(0,1.04));ax[1,j].legend(fontsize=8,loc='lower right')
f.savefig(fig/'recovery.pdf');plt.close(f)
# Timing and convergence.
timing=pd.read_csv(r/'timing.csv');timing['transit_steps']=timing.arrivals.apply(lambda v:int(round((json.loads(v)[3]-json.loads(v)[1])/0.05)));base_steps=int(pt.loc[(2.4,1.5),'intact']);timing['change_steps']=timing.transit_steps-base_steps;assert ((timing['mode']=='dynamic')&(timing.delay==15.)).any();stats['timing']=timing[['mode','delay','transit_steps','change_steps','median_mt_at_arrival']].to_dict(orient='records')
coupling=pd.read_csv(r/'coupling.csv');coupling['transit_steps']=coupling.arrivals.apply(lambda v:int(round((json.loads(v)[3]-json.loads(v)[1])/0.05)));cp=coupling.pivot(index=['depth_scale','gain','distance_norm','oxygen'],columns='mode',values='transit_steps');cp['dipole_delta_steps']=cp.dipole_only-cp.intact;cp['transport_delta_steps']=cp.dynamic-cp.intact;cp.reset_index().to_csv(out/'coupling_transit_steps.csv',index=False);stats['coupling_transit_steps']=cp[['dipole_delta_steps','transport_delta_steps']].reset_index().to_dict(orient='records')
f,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained');v=pgrid.reset_index();v=v[v.dt==.05];
for m in ['intact','dipole_only','no_dipole']:ax[0].plot(v.nx*v.ny,v[m],'o-',color=colors[m],label=m.replace('_',' '),ms=4)
ax[0].set(xlabel='Mesh vertices',ylabel='Cross-fold speed (mm/min)');ax[0].set_title('A  Spatial refinement',loc='left',fontweight='bold');ax[0].legend(fontsize=8)
for m,d in timing.groupby('mode'):d=d.sort_values('delay');ax[1].plot(d.delay,d.change_steps,'o-',color=colors[m],label=m.replace('_',' '))
ax[1].axhline(0,color='.5',lw=.8);ax[1].set(xlabel='MT-disassembly delay (s)',ylabel='Change in cross-fold transit (0.05-s steps)');ax[1].set_title('B  Timing and feedback',loc='left',fontweight='bold');ax[1].legend(fontsize=8);f.savefig(fig/'timing.pdf');plt.close(f)
# Passive cable results.
cs=[];f,ax=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
for fname,label,col in [('cable_sweep','Coherent','#176D85'),('cable_sweep_independent','Independent','#A04A36')]:
 d=pd.read_csv(r/(fname+'.csv')); ten=d[d.freq==10]; assert len(ten)==5184
 agg=ten.groupby('neck').dipole_ratio.agg(median='median',q05=lambda v:v.quantile(.05),q95=lambda v:v.quantile(.95));ax[0].plot(agg.index,agg['median'],'o-',label=label,color=col);ax[0].fill_between(agg.index,agg.q05,agg.q95,color=col,alpha=.15)
 cs.append(dict(input=label,n=len(ten),n_below_20=int((ten.dipole_ratio<=.2).sum()),min_neck_ge_02=ten[ten.neck>=.2].dipole_ratio.min(),n_neck_ge_02=int((ten.neck>=.2).sum()),max_balance=ten.current_balance.max(),max_identity=ten.dipole_identity.max()))
 if label=='Coherent':
  strong=d[d.scalar_matched_gain<=.5]; a=strong.groupby('freq').scalar_residual_ratio.agg(median='median',q05=lambda v:v.quantile(.05),q95=lambda v:v.quantile(.95));ax[1].plot(a.index,a['median'],'o-',color=col);ax[1].fill_between(a.index,a.q05,a.q95,color=col,alpha=.15);stats['spectral']={'n':int(len(strong)/7),'median_residual_40Hz':float(a.loc[40,'median']),'median_phase_10Hz':float(strong[strong.freq==10].phase_shift_deg.median())}
ax[0].axhline(.2,color='.45',ls=':',lw=1);ax[0].axhline(1,color='.45',ls='--',lw=1);ax[0].set(xlabel='Minimum radius / intact radius',ylabel='10-Hz dipole amplitude ratio');ax[0].legend(fontsize=8);ax[0].set_title('A  Structural attenuation',loc='left',fontweight='bold');ax[1].axhline(0,color='.45',ls='--',lw=1);ax[1].set(xlabel='Frequency (Hz)',ylabel='Gain minus 10-Hz matched scalar gain');ax[1].set_title('B  Spectral discrimination',loc='left',fontweight='bold');f.savefig(fig/'cable.pdf');plt.close(f)
stats['cable']=cs
# Include the prior paired-pulse sensitivity, keeping it separate from fixed-coordinate analysis.
rr=pd.read_csv(root/'results/v05/recurrent_robustness.csv'); pp=pd.read_csv(root/'results/v05/targetpair.csv'); single=pd.read_csv(root/'results/v05/recurrent_single_controls.csv'); assert single.recurrence_fraction.eq(0).all()
stats['recurrence']={'with_restriction_crossings':int(pd.concat([rr[rr.depth_scale>0],pp]).speed2.notna().sum()),'with_restriction_runs':len(rr[rr.depth_scale>0])+len(pp),'without_restriction_runs':rr[rr.depth_scale==0][['oxygen','mode','speed','speed2']].to_dict(orient='records')}
(out/'verified_metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=True));print(json.dumps(stats['panel'],indent=2));print('All array/table comparisons passed. Figures regenerated in verification/generated/v06; final manuscript figures are unchanged.')
