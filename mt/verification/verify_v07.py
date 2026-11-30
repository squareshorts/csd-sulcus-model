from pathlib import Path
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import argparse
parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); parser.add_argument('--figures',type=Path); args=parser.parse_args(); r=args.root; out=args.figures or r/'verification'/'generated'/'v07'; out.mkdir(parents=True,exist_ok=True); data=r/'csd_v06/results/v07'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8})
blue='#226A9B'; orange='#A65D20'; green='#397A64'; grey='#555555'
def save(fig,name):
    fig.tight_layout(pad=1.15); fig.savefig(out/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)
g=pd.read_csv(data/'geometry_interpolated_pairs.csv'); h=pd.read_csv(data/'grid_interpolated_pairs.csv'); p=pd.read_csv(data/'priority.csv'); c=pd.read_csv(data/'area_constrained_cable.csv'); b=pd.read_csv(data/'morphology_bridge.csv'); s=json.loads((data/'bridge_summary.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(8.8,3.3));
for sigma, gg in g.groupby('sigma'):
    ax[0].plot(gg.depth,gg.speed_intact,'o-',ms=4,label=f'{sigma:g} mm')
ax[0].set(xlabel='Fold depth (mm)',ylabel='Velocity (mm/min)',title='A  Intact propagation'); ax[0].legend(title='Fold width',frameon=False)
for j,(mode,col) in enumerate([('dipole_only',blue),('no_dipole',orange)]):
    ax[1].scatter(g.depth+(g.sigma-1.5)*.16+(j-.5)*.035,g[f'transit_linear_{mode}'],c=col,s=18,label=mode.replace('_',' ')); ax[1].scatter(g.depth+(g.sigma-1.5)*.16+(j-.5)*.035,g[f'transit_pchip_{mode}'],facecolors='none',edgecolors=col,s=38,linewidth=.8)
ax[1].axhline(0,color=grey,lw=.7); ax[1].set(xlabel='Fold depth (mm; width offset)',ylabel='Paired transit difference (s)',title='B  Structural and dipole contrasts'); ax[1].legend(frameon=False,loc='lower left'); save(fig,'geometry')
fig=plt.figure(figsize=(8.8,6.0)); gs=fig.add_gridspec(2,2,height_ratios=[1,0.83]); ax=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])];
for dt,gg in h.groupby('dt'):
    ax[0].plot(gg.nx*gg.ny,gg.transit_linear_dipole_only,'o-',label=f'{dt:g} s, linear',color=blue if dt==.05 else orange); ax[0].scatter(gg.nx*gg.ny,gg.transit_pchip_dipole_only,facecolors='none',edgecolors=blue if dt==.05 else orange,s=45,label=f'{dt:g} s, cubic')
native=pd.read_csv(data/'paired_refinement.csv'); native=native[(native.depth==2.4)&(native.sigma==1.5)]; native=native.pivot(index=['nx','ny','dt'],columns='mode',values='transit_interp').reset_index(); native=pd.concat([native,pd.DataFrame([dict(nx=23,ny=21,dt=.05,dipole_only=float(p[(p['mode']=='dynamic')&(p.strength==0)&(p.delay==15)].transit_interp.iloc[0]),intact=float(p[p['mode']=='intact'].transit_interp.iloc[0]))])],ignore_index=True); ax[0].scatter(native.nx*native.ny,native.dipole_only-native.intact,marker='D',s=22,color=green,label='Native step'); ax[0].axhline(0,color=grey,lw=.7); ax[0].set(xlabel='Mesh vertices',ylabel='Paired transit difference (s)',title='A  Paired refinement'); ax[0].legend(frameon=False,loc='lower right',fontsize=7)
ref=p.loc[p['mode']=='intact','speed_interp'].iloc[0]; z=p[p['mode']=='dynamic'].copy(); z['slowing']=100*(1-z.speed_interp/ref); mat=z.pivot(index='strength',columns='delay',values='slowing').sort_index(); im=ax[1].imshow(mat.values,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-11,vcenter=0,vmax=11)); ax[1].set(xticks=range(len(mat.columns)),xticklabels=[f'{x:g}' for x in mat.columns],yticks=range(len(mat.index)),yticklabels=[f'{x:g}' for x in mat.index],xlabel='Disassembly delay (s)',ylabel='Feedback multiplier',title='B  Structural timing and feedback');
for i in range(len(mat.index)):
    for j in range(len(mat.columns)):
        v=mat.iloc[i,j]; ax[1].text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>7 else 'black')
fig.colorbar(im,ax=ax[1],label='Velocity slowing (%)',ticks=[-10,-5,0,5,10],fraction=.045,pad=.04)
rr=pd.read_csv(r/'verification/timing_refinement_pairs.csv')
for (nx,ny),dd in rr.groupby(['nx','ny']):
    dd=dd.sort_values('delay'); ax[2].plot(dd.delay,dd.slowing_pct,'o-',ms=4,label=f'{nx} x {ny} vertices',color={23:grey,33:blue,45:orange}[nx]);
ax[2].axhline(0,color=grey,lw=.7); ax[2].set(xticks=[0,5,10,15,30],xlabel='Disassembly delay (s)',ylabel='Velocity slowing (%)',title='C  Strongest feedback across mesh resolutions'); ax[2].legend(frameon=False,loc='upper right'); save(fig,'timing')
fig,ax=plt.subplots(1,2,figsize=(8.8,3.55)); c10=c[c.freq==10]; ax[0].scatter(c10.neck,c10.dipole_ratio,s=7,color=blue,alpha=.22,rasterized=True,label='Individual cable'); ax[0].scatter(c10.neck,c10.mixture_at_peak,s=7,color=orange,alpha=.22,rasterized=True,label='Mixed sources'); ax[0].axhline(s['silent_bound'],ls=':',lw=1.1,color=grey,label='Complete-loss floor'); ax[0].set(xlabel='Neck radius / intact radius',ylabel='Amplitude / intact amplitude',title='A  Area-preserving beading',ylim=(0,1.04)); ax[0].legend(frameon=False,loc='lower right')
t=b.t/60; ax[1].plot(t,b.local_minimum,color=orange,label='Local, lowest gain'); ax[1].plot(t,b.local_median,color=orange,ls='--',label='Local, median gain'); ax[1].plot(t,b.surface_minimum,color=blue,label='Surface, lowest gain'); ax[1].plot(t,b.surface_median,color=blue,ls='--',label='Surface, median gain'); ax[1].plot(t,b.local_m,color=green,lw=1.2,label='Local MT integrity'); ax[1].axvline(s['local_repolarization_s']/60,color=grey,ls=':',lw=1,label='Repolarization'); ax[1].set(xlabel='Time after stimulus (min)',ylabel='Relative amplitude or integrity',title='B  Structural recovery and source mixing',xlim=(0,10),ylim=(0,1.04)); ax[1].legend(frameon=False,fontsize=7,loc='lower right'); save(fig,'bridge')
assert len(rr)==15 and set(rr.nx)=={23,33,45}
assert len(p)==29 and (p.status=='ok').all() and (p.recruited==1).all() and (p.recovered==1).all()
assert len(mat)==4 and len(mat.columns)==5 and len(c10)==1008
assert np.allclose(c10.mixture_at_peak,np.sqrt(1-.916+.916*c10.dipole_ratio**2))
assert np.allclose(b.local_minimum,np.sqrt(1-b.local_fraction+b.local_fraction*s['gmin']**2)); assert np.allclose(b.surface_minimum,np.sqrt(1-b.surface_fraction+b.surface_fraction*s['gmin']**2)); assert np.allclose(b.local_median,np.sqrt(1-b.local_fraction+b.local_fraction*s['gmedian']**2))
assert (c.surface_ratio-1).abs().max()<1e-10
assert c.volume_ratio.min()>1
for table in [p,pd.read_csv(data/'paired_refinement.csv'),pd.read_csv(data/'doubled_restriction.csv'),pd.read_csv(data/'timing_refinement.csv')]:
    for _,row in table.iterrows():
        with np.load(data/(row['name']+'.npz')) as a:
            t=a['full_probe_times']; v=a['full_probe_voltage']; times=[]
            for j in (1,3):
                ix=np.flatnonzero((t[1:]>=.5)&(v[:-1,j]<-28)&(v[1:,j]>=-28))+1; assert len(ix)>0
                k=ix[0]; times.append(t[k-1]+(t[k]-t[k-1])*(-28-v[k-1,j])/(v[k,j]-v[k-1,j]))
            assert abs(times[1]-times[0]-row.transit_interp)<1e-8, row['name']
print('Verified 29 primary simulations, 20 feedback-delay combinations, 10 refined transport conditions and 1008 area-preserving 10-Hz configurations.');print(mat.to_string()); print('Native data files:',len(list(data.glob('*.npz'))))
