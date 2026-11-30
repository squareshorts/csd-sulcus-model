from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from csd_sulcus import MechanisticSurfaceParams, MicrotubuleDynamics, RepolarizationDynamics
from csd_sulcus.repolarization import gradient_counterflux
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import run_mechanistic_surface_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_mt_refinement import compare_pulse, recovery_metrics


def test_wavefront_gate_recovers_on_a_high_activation_plateau():
    dynamics = MicrotubuleDynamics(drive_mode="wavefront")
    oxygen = np.array([1.0, 0.4])
    theta = np.ones(2)
    rate = np.full(2, 0.15)
    integrity = np.ones(2)
    for _ in range(80):
        integrity = dynamics.advance(integrity, theta, oxygen, 0.05, activation_rate=rate)
    assert np.all(integrity < 0.15)
    after_front = integrity.copy()
    for _ in range(1200):
        integrity = dynamics.advance(integrity, theta, oxygen, 0.05, activation_rate=-rate)
    expected = 1 - (1 - after_front) / (1 + 0.05 / dynamics.recovery_time(oxygen)) ** 1200
    np.testing.assert_allclose(integrity, expected, atol=5e-13)
    assert integrity[0] > integrity[1]


def test_counterflux_conserves_local_ion_amount_and_availability_is_delayed():
    alpha = np.array([0.12, 0.2, 0.17])
    beta = 1 - alpha
    outside = np.array([10., 4., 2.])
    inside = np.array([132., 136., 145.])
    amount = gradient_counterflux(0.25, alpha, beta, outside, inside, 3.5, 140)
    np.testing.assert_allclose(alpha * (outside + amount / alpha) + beta * (inside - amount / beta),
                               alpha * outside + beta * inside, rtol=0, atol=3e-14)
    assert np.sign(amount[0]) == -1
    assert np.sign(amount[2]) == 1
    recovery = RepolarizationDynamics()
    q = recovery.advance(np.zeros(3), np.ones(3), 0.05)
    np.testing.assert_array_equal(recovery.channel_availability(q), 1)
    q = recovery.advance(q, np.ones(3), 400)
    np.testing.assert_array_equal(recovery.channel_availability(q), 0)


def test_recovery_option_preserves_normoxic_rest_and_intact_mt_with_tracking():
    mesh = generate_folded_strip_mesh(nx=9, ny=7, fold_depth_mm=0)
    legacy = MechanisticSurfaceParams(dt=0.05, final_t_end=50)
    quiet = replace(
        legacy, stimulus_k_e=legacy.k_e_rest, stimulus_na_e_drop=0, stimulus_theta=0,
        repolarization=RepolarizationDynamics(), microtubules=MicrotubuleDynamics(drive_mode="wavefront"),
    )
    out = run_mechanistic_surface_simulation(mesh, quiet, stimulus_vertex=0, track_recovery=True)
    np.testing.assert_allclose(out.potassium_e, quiet.k_e_rest, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.activation, 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.recovery_readout.minimum_mt_integrity, 1, rtol=0, atol=1e-12)
    assert np.isnan(out.recovery_readout.recurrent_arrival_times_s).all()


def test_committed_recovery_repolarizes_an_excited_normoxic_domain():
    mesh = generate_folded_strip_mesh(nx=4, ny=4, length_mm=4, width_mm=4, fold_depth_mm=0)
    params = MechanisticSurfaceParams(dt=0.05, final_t_end=200, stim_radius_mm=10,
                                      repolarization=RepolarizationDynamics())
    out = run_mechanistic_surface_simulation(mesh, params, stimulus_vertex=0, track_recovery=True)
    assert np.isfinite(out.arrival_times).all()
    assert np.isfinite(out.recovery_readout.recovery_times_s).all()
    assert np.isnan(out.recovery_readout.recurrent_arrival_times_s).all()
    assert np.max(out.activation) < 1e-3
    np.testing.assert_allclose(out.potassium_e, params.k_e_rest, rtol=0, atol=0.02)


def test_recovery_crossing_rejects_a_transient_false_recovery_and_handles_censoring():
    result = recovery_metrics(np.arange(7), np.array([1, 0.2, 0.7, 0.4, 0.5, 0.7, 0.75]))
    assert result["t50_status"] == "recovered"
    np.testing.assert_allclose(result["t50_s"], 3.5)
    assert result["t80_status"] == "right_censored"
    assert result["t80_s"] is None


def test_repeat_crossing_requires_a_recovered_source_and_a_distinct_control():
    pair = dict(treatment="vehicle", second_stimulus_s=120, stimulus_repolarization_s=100,
                stimulus_recurrent_arrival_s=122, upstream_recurrent_arrival_s=130,
                downstream_recurrent_arrival_s=170)
    control = dict(downstream_recurrent_arrival_s=None, downstream_arrival_s=110)
    assert compare_pulse(pair, control) == "independent_second_wave"
    control["downstream_recurrent_arrival_s"] = 168
    assert compare_pulse(pair, control) == "recurrent_wave_also_in_single_control"
    pair["stimulus_repolarization_s"] = 121
    assert compare_pulse(pair, control) == "source_not_repolarized_at_challenge"
