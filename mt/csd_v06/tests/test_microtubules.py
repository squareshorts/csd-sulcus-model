from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from csd_sulcus.microtubules import MicrotubuleDynamics, TRACE_FIELDS
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import (
    MechanisticSurfaceParams,
    _VariablePotentialSolver,
    _build_potential_solver,
    run_mechanistic_surface_simulation,
)
from csd_sulcus.surface_ops import build_surface_operators


def test_oxygen_gate_changes_recovery_and_the_step_preserves_bounds():
    mt = MicrotubuleDynamics()
    oxygen = np.array([1.0, 0.4, 1.1])
    np.testing.assert_allclose(mt.recovery_time(oxygen), [180.0, 1260.0, 180.0])
    theta = np.array([0.25, 0.25, 1.0])
    m = np.array([0.5, 0.5, 0.5])
    for _ in range(200):
        m = mt.advance(m, theta, oxygen, dt=0.05)
    expected = 1.0 - 0.5 * np.exp(-10.0 / mt.recovery_time(oxygen[:2]))
    np.testing.assert_allclose(m[:2], expected, atol=4e-6, rtol=0)
    assert m[0] > m[1] > 0.5 > m[2] > 0
    step = mt.advance(m, np.array([0.0, 0.95, 1.5]), oxygen, dt=1e6)
    assert np.all((0 <= step) & (step <= 1))
    np.testing.assert_allclose(mt.dipole_factor(np.array([0.0, 1.0])), [0.4, 1.0])
    np.testing.assert_allclose(mt.conductivity_factor(np.array([0.0, 1.0])), [0.8, 1.0])


def test_variable_potential_matches_direct_conductivity_weighted_assembly():
    mesh = generate_folded_strip_mesh(nx=14, ny=10)
    params = MechanisticSurfaceParams()
    a = np.linspace(0.002, 0.009, mesh.n_vertices)
    b = np.linspace(0.005, 0.002, mesh.n_vertices)
    phi_ops, intact_solve = _build_potential_solver(mesh, a, b, params)
    solver = _VariablePotentialSolver(phi_ops, intact_solve, a, b, params.potential_screening)
    rhs = np.sin(np.arange(mesh.n_vertices) * 0.8)
    for contrast in (0.20, 0.35):
        factor = 1.0 - np.linspace(0.0, contrast, mesh.n_vertices)
        weighted = build_surface_operators(mesh, 1.8 * a * factor, 1.8 * b * factor)
        assembled = weighted.stiffness + params.potential_screening * sparse.diags(weighted.lumped_mass)
        np.testing.assert_allclose(solver.solve(rhs, factor), spsolve(assembled.tocsc(), rhs), atol=1e-10, rtol=0)


def test_paired_stimulus_uses_live_state_and_clamped_oxygen():
    mesh = generate_folded_strip_mesh(nx=14, ny=10)
    vertex = mesh.n_vertices // 2
    params = MechanisticSurfaceParams(final_t_end=2.0, dt=0.05, oxygen_clamp=0.4,
                                      microtubules=MicrotubuleDynamics(initial_integrity=0.5))

    def run(candidate):
        output = run_mechanistic_surface_simulation(mesh, candidate, stimulus_vertex=vertex,
                                                   trace_vertices=(vertex,))
        return output.microtubule_readout

    single = run(params)
    paired = run(replace(params, second_stimulus_s=1.0))
    m, theta, oxygen = (TRACE_FIELDS.index(field) for field in ("m", "theta", "oxygen"))
    pulse = 20
    np.testing.assert_array_equal(single.traces[:pulse], paired.traces[:pulse])
    np.testing.assert_array_equal(paired.traces[:, :, oxygen], 0.4)
    assert paired.traces[pulse, 0, theta] >= params.stimulus_theta
    assert paired.traces[pulse, 0, m] == single.traces[pulse, 0, m] < 0.5
    np.testing.assert_allclose(paired.ecog_envelope[0], 0.5 ** 1.5, rtol=0, atol=1e-15)
    assert paired.second_arrival_times is not None
    assert np.all(paired.second_arrival_times[np.isfinite(paired.second_arrival_times)] > 1.0)
