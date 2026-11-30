"""Unit and integration checks for the optional travelling-pulse model."""
from dataclasses import replace,fields
from pathlib import Path
from types import ModuleType
import sys
import numpy as np
import pytest
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_model import build_surface_fields
from csd_sulcus.surface_ops import build_surface_operators
from csd_sulcus.surface_mechanistic import (MechanisticSurfaceParams,run_mechanistic_surface_simulation,_build_dipole_interaction_matrix,_ion_transport_rhs)
from csd_sulcus.microtubules import MicrotubuleDynamics


def test_amount_transport_conserves_each_species():
    mesh=generate_folded_strip_mesh(nx=9,ny=7)
    p=MechanisticSurfaceParams(pulse_recovery=True)
    dp,dt,_,_,alpha,_=build_surface_fields(mesh,p)
    ops=build_surface_operators(mesh,dp,dt)
    q=3.5+np.cos(mesh.vertices[:,0]);phi=np.sin(mesh.vertices[:,1]);
    for valence in (1.,-1.):
        rhs=_ion_transport_rhs(q,valence,1.,ops,dp,dt,phi,p,volume_fraction=alpha)
        assert abs(ops.lumped_mass @ (alpha*rhs))<1e-12


def test_quadrature_kernel_is_constant_preserving_and_flat_null():
    p=MechanisticSurfaceParams(dipole_quadrature=True)
    for depth in (0.,2.4):
        mesh=generate_folded_strip_mesh(nx=9,ny=7,fold_depth_mm=depth)
        dp,dn,*_=build_surface_fields(mesh,p);ops=build_surface_operators(mesh,dp,dn)
        k=_build_dipole_interaction_matrix(ops,p)
        if depth==0:assert k.nnz==0
        else:
            sums=np.asarray(k.sum(axis=1)).ravel();np.testing.assert_allclose(sums[sums>0],1.,atol=1e-14)
            absolute=_build_dipole_interaction_matrix(ops,replace(p,dipole_distance_normalization=True))
            assert (np.asarray(absolute.sum(axis=1)).ravel()<=1+1e-14).all()


def test_perturbed_sham_and_amount_balance():
    mesh=generate_folded_strip_mesh(nx=7,ny=6,length_mm=4.,width_mm=3.,fold_depth_mm=1.)
    p=MechanisticSurfaceParams(pulse_recovery=True,pulse_strict=True,pulse_conserve_amount=True,pulse_diagnostics=True,pulse_perturbation_mM=.1,stimulus_k_e=3.5,stimulus_theta=0.,stimulus_na_e_drop=0.,final_t_end=30.,dt=.05,dipole_quadrature=True,oxygen_clamp=.4)
    out=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=0,track_recovery=True)
    assert np.isnan(out.arrival_times).all()
    assert out.pulse_diagnostic_summary['max_mass_balance_relative_error']<1e-12
    assert out.pulse_diagnostic_summary['ion_min']>0
    assert out.activation.max()<.01


def test_excited_domain_mass_balance_and_delayed_integrity():
    mesh=generate_folded_strip_mesh(nx=5,ny=5,length_mm=4.,width_mm=3.,fold_depth_mm=1.)
    p=MechanisticSurfaceParams(pulse_recovery=True,pulse_strict=True,pulse_conserve_amount=True,pulse_diagnostics=True,pulse_mt_delay_s=20.,dipole_quadrature=True,dipole_source_scaling=True,stim_radius_mm=10.,final_t_end=250.,dt=.05,microtubules=MicrotubuleDynamics(drive_mode='wavefront',c_m=0.,alpha_sigma=0.))
    out=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=0,track_recovery=True,trace_vertices=(0,))
    assert np.isfinite(out.arrival_times).all()
    assert out.pulse_diagnostic_summary['median_mt_at_arrival']==1.
    assert out.pulse_diagnostic_summary['max_mass_balance_relative_error']<1e-12
    assert np.isfinite(out.recovery_readout.recovery_times_s).all()


def test_legacy_exact_parity():
    path=Path(__file__).resolve().parents[1]/'reference'/'surface_mechanistic_v041.py'
    mod=ModuleType('csd_sulcus._reference_v041');sys.modules[mod.__name__]=mod
    exec(compile(path.read_text(),str(path),'exec'),mod.__dict__)
    mesh=generate_folded_strip_mesh(nx=8,ny=7,length_mm=6.,width_mm=4.)
    opts=dict(final_t_end=25.,dt=.05,microtubules=MicrotubuleDynamics(drive_mode='wavefront',c_m=0.,alpha_sigma=0.))
    a=mod.run_mechanistic_surface_simulation(mesh,mod.MechanisticSurfaceParams(**opts),stimulus_vertex=0,trace_vertices=(0,),track_recovery=True)
    b=run_mechanistic_surface_simulation(mesh,MechanisticSurfaceParams(**opts),stimulus_vertex=0,trace_vertices=(0,),track_recovery=True)
    for f in fields(a):
        x=getattr(a,f.name)
        if isinstance(x,np.ndarray):np.testing.assert_array_equal(x,getattr(b,f.name))
    np.testing.assert_array_equal(a.microtubule_readout.traces,b.microtubule_readout.traces)
    np.testing.assert_array_equal(a.microtubule_readout.ecog_envelope,b.microtubule_readout.ecog_envelope)
