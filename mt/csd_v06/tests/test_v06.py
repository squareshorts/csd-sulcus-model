from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pytest
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import MechanisticSurfaceParams,run_mechanistic_surface_simulation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_v06_cable import transfer

def test_binary_profile_matches_original_stimulus():
    mesh=generate_folded_strip_mesh(nx=7,ny=7,length_mm=5,width_mm=4)
    p=MechanisticSurfaceParams(dt=.05,final_t_end=10.,enable_dipole_alignment=False)
    s=10;mask=np.linalg.norm(mesh.vertices-mesh.vertices[s],axis=1)<=p.stim_radius_mm
    a=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=s)
    b=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=s,stimulus_profile=mask.astype(float))
    for f in ('potassium_e','sodium_e','chloride_e','membrane_voltage_mv','activation','arrival_times'):
        np.testing.assert_array_equal(getattr(a,f),getattr(b,f))

def test_smooth_profile_balance_and_invalid_profile():
    mesh=generate_folded_strip_mesh(nx=7,ny=7,length_mm=5,width_mm=4)
    p=MechanisticSurfaceParams(dt=.05,final_t_end=20.,pulse_recovery=True,pulse_conserve_amount=True,pulse_strict=True,pulse_diagnostics=True,enable_dipole_alignment=False)
    w=np.exp(-np.sum((mesh.vertices-mesh.vertices[10])**2,axis=1))
    a=run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=10,stimulus_profile=w)
    assert a.pulse_diagnostic_summary['max_mass_balance_relative_error']<1e-12
    with pytest.raises(ValueError):run_mechanistic_surface_simulation(mesh,p,stimulus_vertex=10,stimulus_profile=w*2)

def test_cable_current_conservation_and_adjoint():
    for independent in (False,True):
        p,v,b,e=transfer(L=400,diam=2,neck=.2,bead=1.5,spacing=.5,independent=independent)
        assert np.isfinite(p).all() and np.isfinite(v).all()
        assert b<1e-7 and e<1e-6
        q,_,_,_=transfer(L=400,diam=2,neck=.2,bead=1.5,spacing=.25,independent=independent)
        assert np.max(abs(abs(p)/abs(q)-1))<1e-3

def test_cable_straight_shape_independent_of_period():
    p,_,_,_=transfer(L=400,neck=1,bead=1,period=5,spacing=.5)
    q,_,_,_=transfer(L=400,neck=1,bead=1,period=20,spacing=.5)
    np.testing.assert_allclose(p,q,rtol=1e-12)
