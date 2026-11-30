from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph, linalg as spla

from .microtubules import MicrotubuleDynamics, MicrotubuleReadout, TRACE_FIELDS
from .repolarization import RepolarizationDynamics, SurfaceRecoveryReadout, gradient_counterflux
from .surface_io import SurfaceMesh
from .surface_model import build_surface_fields, edge_speed_stats, median_arrival
from .surface_ops import SurfaceOperators, build_surface_operators, build_weighted_stiffness, estimate_explicit_dt


THERMAL_VOLTAGE_MV = 26.64


@dataclass(frozen=True)
class MechanisticSurfaceParams:
    final_t_end: float = 220.0
    dt: float | None = None
    auto_dt_safety: float = 0.10
    mechanistic_dt_scale: float = 4.0

    D0: float = 0.010
    depth_decay: float = 1.10
    thickness_transport_gain: float = 0.20
    anisotropy_ratio: float = 1.15
    enable_anisotropy: bool = True
    enable_vascular_feedback: bool = False
    enable_dipole_alignment: bool = True

    ecs_volume_fraction_base: float = 0.20
    ecs_volume_fraction_min: float = 0.08
    ecs_depth_volume_fraction_loss: float = 0.28
    ecs_thickness_volume_fraction_loss: float = 0.10
    ecs_tortuosity_base: float = 1.60
    ecs_depth_tortuosity_gain: float = 0.35
    ecs_thickness_tortuosity_gain: float = 0.10
    ecs_swelling_tau: float = 12.0
    ecs_swelling_recovery_tau: float = 28.0
    ecs_swelling_volume_fraction_gain: float = 0.34
    ecs_swelling_tortuosity_gain: float = 0.28
    osmotic_swelling_gain: float = 5.0
    osmotic_swelling_half_saturation: float = 0.06
    activity_swelling_gain: float = 0.20
    swelling_target_max: float = 1.10

    potassium_diffusivity_scale: float = 1.00
    sodium_diffusivity_scale: float = 0.82
    chloride_diffusivity_scale: float = 1.08
    field_reference_mV: float = 5.0
    electrodiffusion_mobility_fraction: float = 0.50

    k_e_rest: float = 3.5
    k_i_rest: float = 140.0
    na_e_rest: float = 145.0
    na_i_rest: float = 18.0
    cl_e_rest: float = 112.0
    cl_i_rest: float = 7.0

    p_k_leak: float = 1.00
    p_na_leak: float = 0.035
    p_cl_leak: float = 0.45
    g_k_leak: float = 0.14
    g_na_leak: float = 0.035
    g_cl_leak: float = 0.06
    p_k_active: float = 1.25
    p_na_active: float = 1.55
    p_cl_active: float = 0.18
    g_k_active: float = 0.34
    g_na_active: float = 0.46
    g_cl_active: float = 0.14
    membrane_flux_scale: float = 0.038
    pump_flux_scale: float = 0.011
    pump_max_rate: float = 1.25
    pump_half_na_i: float = 14.0
    pump_half_k_e: float = 4.2

    activation_tau: float = 4.5
    activation_k_threshold: float = 8.5
    activation_k_slope: float = 1.35
    activation_voltage_threshold_mv: float = -58.0
    activation_voltage_slope_mv: float = 6.5
    arrival_voltage_threshold_mv: float = -28.0

    charge_field_gain_per_mM: float = 0.084
    dipole_field_gain: float = 1.50
    potential_screening: float = 0.65
    dipole_screening_length_mm: float = 4.0
    dipole_cutoff_mm: float = 12.0
    dipole_kernel_mode: str = "aligned"
    dipole_kernel_seed: int = 13

    stim_radius_mm: float = 1.2
    stimulus_k_e: float = 22.0
    stimulus_na_e_drop: float = 10.0
    stimulus_theta: float = 0.92
    min_arrival_t: float = 0.5

    tau_F: float = 12.0
    tau_C: float = 40.0
    tau_O: float = 18.0
    a_dil: float = 0.28
    a_con0: float = 0.22
    lambda_oxygen: float = 0.14
    vascular_excitability_gain: float = 0.04
    clearance_perfusion_gain: float = 0.20
    clearance_oxygen_gain: float = 0.08
    threshold_baseline_vulnerability_gain: float = 0.08
    threshold_constriction_gain: float | None = None
    min_clearance_factor: float = 0.35
    max_threshold_factor: float = 1.40
    beta_depth: float = 0.28
    beta_thickness: float = 0.12
    chi_depth: float = 0.45
    chi_vascular_risk: float = 0.40
    min_perfusion: float = 0.25
    max_perfusion: float = 1.45
    min_oxygen: float = 0.20
    max_oxygen: float = 1.25
    microtubules: MicrotubuleDynamics | None = None
    oxygen_clamp: float | None = None
    second_stimulus_s: float | None = None
    repolarization: RepolarizationDynamics | None = None
    # Optional travelling-pulse extension. Defaults preserve the existing model.
    pulse_recovery: bool = False
    pulse_adapt_tau: float = 115.0
    pulse_restore_rate: float = 0.015
    pulse_reservoir_rate: float = 0.005
    pulse_release_tau: float = 100.0
    pulse_threshold: float = 0.55
    pulse_gate_low: float = 4.0
    pulse_gate_high: float = 7.0
    pulse_strict: bool = False
    pulse_conserve_amount: bool = False
    dipole_quadrature: bool = False
    dipole_source_scaling: bool = False
    dipole_reference_area_mm2: float = 0.18
    pulse_perturbation_mM: float = 0.0
    pulse_mt_delay_s: float = 0.0
    dipole_distance_normalization: bool = False
    pulse_diagnostics: bool = False


@dataclass(frozen=True)
class MechanisticSurfaceSimulationOutput:
    mesh: SurfaceMesh
    params: MechanisticSurfaceParams
    operators: SurfaceOperators
    arrival_times: np.ndarray
    membrane_voltage_mv: np.ndarray
    activation: np.ndarray
    potassium_e: np.ndarray
    sodium_e: np.ndarray
    chloride_e: np.ndarray
    potassium_i: np.ndarray
    sodium_i: np.ndarray
    chloride_i: np.ndarray
    pump_rate: np.ndarray
    perfusion: np.ndarray
    constriction: np.ndarray
    oxygen: np.ndarray
    swelling: np.ndarray
    baseline_reserve: np.ndarray
    constriction_susceptibility: np.ndarray
    d_parallel: np.ndarray
    d_perp: np.ndarray
    ecs_volume_fraction: np.ndarray
    ecs_tortuosity: np.ndarray
    electric_potential: np.ndarray
    dt_used: float
    snapshot_times: np.ndarray
    snapshot_voltage_mv: np.ndarray
    snapshot_potassium_e: np.ndarray
    snapshot_potential: np.ndarray
    microtubule_readout: MicrotubuleReadout | None = None
    recovery_readout: SurfaceRecoveryReadout | None = None
    pulse_diagnostic_summary: dict | None = None


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _auto_dt(operators: SurfaceOperators, params: MechanisticSurfaceParams) -> float:
    base_dt = estimate_explicit_dt(operators.lumped_mass, operators.stiffness, safety=params.auto_dt_safety)
    return base_dt / max(float(params.mechanistic_dt_scale), 1.0)


def _dynamic_extracellular_fields(
    d_parallel_base: np.ndarray,
    d_perp_base: np.ndarray,
    ecs_volume_fraction_base: np.ndarray,
    ecs_tortuosity_base: np.ndarray,
    swelling: np.ndarray,
    params: MechanisticSurfaceParams,
    added_tortuosity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    swelling_state = np.clip(swelling, 0.0, params.swelling_target_max)
    ecs_volume_fraction = ecs_volume_fraction_base * (
        1.0 - params.ecs_swelling_volume_fraction_gain * swelling_state
    )
    ecs_volume_fraction = np.clip(
        ecs_volume_fraction,
        params.ecs_volume_fraction_min,
        params.ecs_volume_fraction_base,
    )
    ecs_tortuosity = ecs_tortuosity_base * (
        1.0 + params.ecs_swelling_tortuosity_gain * swelling_state
    )
    if added_tortuosity is not None:
        ecs_tortuosity += added_tortuosity
    ecs_tortuosity = np.clip(
        ecs_tortuosity,
        1.0,
        params.ecs_tortuosity_base * 3.0,
    )
    diffusion_scale = (
        ecs_volume_fraction / np.maximum(ecs_volume_fraction_base, 1e-6)
    ) * (ecs_tortuosity_base / np.maximum(ecs_tortuosity, 1.0)) ** 2
    return (
        d_parallel_base * diffusion_scale,
        d_perp_base * diffusion_scale,
        ecs_volume_fraction,
        ecs_tortuosity,
    )


def _nernst_potential(outside: np.ndarray, inside: np.ndarray, valence: float) -> np.ndarray:
    ratio = np.maximum(outside, 1e-6) / np.maximum(inside, 1e-6)
    return (THERMAL_VOLTAGE_MV / float(valence)) * np.log(ratio)


def _ghk_voltage(
    k_e: np.ndarray,
    na_e: np.ndarray,
    cl_e: np.ndarray,
    k_i: np.ndarray,
    na_i: np.ndarray,
    cl_i: np.ndarray,
    p_k: np.ndarray,
    p_na: np.ndarray,
    p_cl: np.ndarray,
) -> np.ndarray:
    numerator = p_k * np.maximum(k_e, 1e-6) + p_na * np.maximum(na_e, 1e-6) + p_cl * np.maximum(cl_i, 1e-6)
    denominator = p_k * np.maximum(k_i, 1e-6) + p_na * np.maximum(na_i, 1e-6) + p_cl * np.maximum(cl_e, 1e-6)
    return THERMAL_VOLTAGE_MV * np.log(np.maximum(numerator, 1e-6) / np.maximum(denominator, 1e-6))


def _pump_rate(
    na_i: np.ndarray,
    k_e: np.ndarray,
    oxygen: np.ndarray,
    params: MechanisticSurfaceParams,
) -> np.ndarray:
    na_term = np.maximum(na_i, 1e-6) ** 3 / (np.maximum(na_i, 1e-6) ** 3 + params.pump_half_na_i**3)
    k_term = np.maximum(k_e, 1e-6) ** 2 / (np.maximum(k_e, 1e-6) ** 2 + params.pump_half_k_e**2)
    oxygen_term = np.clip(oxygen, params.min_oxygen, 1.0)
    return params.pump_max_rate * na_term * k_term * oxygen_term


def _activation_target(
    k_e: np.ndarray,
    membrane_voltage_mv: np.ndarray,
    params: MechanisticSurfaceParams,
) -> np.ndarray:
    k_drive = (k_e - params.activation_k_threshold) / max(params.activation_k_slope, 1e-6)
    v_drive = (membrane_voltage_mv - params.activation_voltage_threshold_mv) / max(params.activation_voltage_slope_mv, 1e-6)
    return _logistic(k_drive + v_drive)


def _membrane_currents(
    membrane_voltage_mv: np.ndarray,
    e_k: np.ndarray,
    e_na: np.ndarray,
    e_cl: np.ndarray,
    activation: np.ndarray,
    params: MechanisticSurfaceParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g_k = params.g_k_leak + params.g_k_active * activation
    g_na = params.g_na_leak + params.g_na_active * activation
    g_cl = params.g_cl_leak + params.g_cl_active * activation
    i_k = g_k * (membrane_voltage_mv - e_k)
    i_na = g_na * (membrane_voltage_mv - e_na)
    i_cl = g_cl * (membrane_voltage_mv - e_cl)
    return i_k, i_na, i_cl


def _edge_conductivity(
    operators: SurfaceOperators,
    d_parallel: np.ndarray,
    d_perp: np.ndarray,
    diffusivity_scale: float,
) -> np.ndarray:
    d_parallel_edge = 0.5 * (d_parallel[operators.edge_i] + d_parallel[operators.edge_j]) * diffusivity_scale
    d_perp_edge = 0.5 * (d_perp[operators.edge_i] + d_perp[operators.edge_j]) * diffusivity_scale
    return d_perp_edge + (d_parallel_edge - d_perp_edge) * operators.edge_alignment_sq


def _edge_flux_divergence(operators: SurfaceOperators, flux_ij: np.ndarray) -> np.ndarray:
    delta = np.zeros_like(operators.lumped_mass, dtype=float)
    np.add.at(delta, operators.edge_i, -flux_ij)
    np.add.at(delta, operators.edge_j, flux_ij)
    return delta * operators.inv_lumped_mass


def _edge_flux_divergence_fast(operators: SurfaceOperators, flux_ij: np.ndarray) -> np.ndarray:
    size = len(operators.lumped_mass)
    delta = np.bincount(operators.edge_j, flux_ij, minlength=size) - np.bincount(operators.edge_i, flux_ij, minlength=size)
    return delta * operators.inv_lumped_mass


def _ion_transport_rhs(
    concentration: np.ndarray,
    valence: float,
    diffusivity_scale: float,
    operators: SurfaceOperators,
    d_parallel: np.ndarray,
    d_perp: np.ndarray,
    electric_potential: np.ndarray,
    params: MechanisticSurfaceParams,
    *,
    return_components: bool = False,
    volume_fraction: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_conductivity = _edge_conductivity(operators, d_parallel, d_perp, diffusivity_scale)
    diffusive_flux = (
        operators.base_edge_weights
        * edge_conductivity
        * (concentration[operators.edge_i] - concentration[operators.edge_j])
    )
    if volume_fraction is not None:
        edge_alpha = 0.5 * (volume_fraction[operators.edge_i] + volume_fraction[operators.edge_j])
        diffusive_flux *= edge_alpha
    divergence = _edge_flux_divergence_fast if params.pulse_recovery else _edge_flux_divergence
    rhs = divergence(operators, diffusive_flux)
    if volume_fraction is not None:
        rhs /= volume_fraction
    concentration_edge = 0.5 * (concentration[operators.edge_i] + concentration[operators.edge_j])
    potential_drop = electric_potential[operators.edge_i] - electric_potential[operators.edge_j]
    beta_ed = params.electrodiffusion_mobility_fraction * params.field_reference_mV / THERMAL_VOLTAGE_MV
    drift_flux = (
        operators.base_edge_weights
        * beta_ed
        * float(valence)
        * edge_conductivity
        * concentration_edge
        * potential_drop
    )
    if volume_fraction is not None:
        drift_flux *= edge_alpha
    drift_div = divergence(operators, drift_flux)
    if volume_fraction is not None:
        drift_div /= volume_fraction
    total_rhs = rhs + drift_div
    if return_components:
        return total_rhs, rhs, drift_div
    return total_rhs


def _build_dipole_interaction_matrix(
    operators: SurfaceOperators,
    params: MechanisticSurfaceParams,
) -> sparse.csr_matrix:
    n_vertices = int(operators.lumped_mass.shape[0])
    if not params.enable_dipole_alignment:
        return sparse.csr_matrix((n_vertices, n_vertices), dtype=float)

    mode = str(params.dipole_kernel_mode).strip().lower()
    if mode not in {"aligned", "distance_only", "scrambled_normals"}:
        raise ValueError(
            "dipole_kernel_mode must be one of 'aligned', 'distance_only', or 'scrambled_normals'."
        )

    screening_length = max(float(params.dipole_screening_length_mm), 1e-6)
    cutoff = max(float(params.dipole_cutoff_mm), screening_length)
    vertex_normals = np.asarray(operators.vertex_normals, dtype=float)
    if mode == "scrambled_normals":
        rng = np.random.default_rng(int(params.dipole_kernel_seed))
        vertex_normals = vertex_normals[rng.permutation(n_vertices)]

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for i in range(n_vertices):
        distances = np.asarray(
            csgraph.dijkstra(operators.graph, directed=False, indices=i, limit=cutoff),
            dtype=float,
        )
        edge_js = np.where(np.isfinite(distances))[0]
        edge_js = edge_js[(edge_js != i) & (distances[edge_js] > 0.0)]
        if edge_js.size == 0:
            continue
        if mode == "distance_only":
            orientation_weight = np.ones(edge_js.size, dtype=float)
        else:
            normal_opposition = 0.5 * (
                1.0 - np.sum(vertex_normals[i][None, :] * vertex_normals[edge_js], axis=1)
            )
            orientation_weight = np.clip(normal_opposition, 0.0, 1.0)
        distance_weight = np.exp(-distances[edge_js] / screening_length)
        if params.dipole_distance_normalization:
            denominator = np.sum(distance_weight * (operators.lumped_mass[edge_js] if params.dipole_quadrature else 1.0))
        kernel = distance_weight * orientation_weight
        keep = kernel > 1e-8
        edge_js = edge_js[keep]
        kernel = kernel[keep]
        if kernel.size == 0:
            continue
        if params.dipole_quadrature:
            kernel = kernel * operators.lumped_mass[edge_js]
        kernel = kernel / (denominator if params.dipole_distance_normalization else np.sum(kernel))
        rows.extend([i] * int(edge_js.size))
        cols.extend(edge_js.tolist())
        data.extend(kernel.tolist())

    if not data:
        return sparse.csr_matrix((n_vertices, n_vertices), dtype=float)
    return sparse.coo_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices)).tocsr()


def _build_potential_solver(
    mesh: SurfaceMesh,
    d_parallel_base: np.ndarray,
    d_perp_base: np.ndarray,
    params: MechanisticSurfaceParams,
) -> tuple[SurfaceOperators, callable]:
    electrical_parallel = 1.8 * d_parallel_base
    electrical_perp = 1.8 * d_perp_base
    phi_operators = build_surface_operators(mesh, d_parallel=electrical_parallel, d_perp=electrical_perp)
    system = phi_operators.stiffness + params.potential_screening * sparse.diags(phi_operators.lumped_mass)
    solver = spla.factorized(system.tocsc())
    return phi_operators, solver


class _VariablePotentialSolver:
    """Solve the conductivity-weighted system using the intact LU as a preconditioner."""

    def __init__(self, operators, intact_solver, d_parallel_base, d_perp_base, screening):
        self.operators = operators
        self.intact_solver = intact_solver
        self.screened_mass = screening * operators.lumped_mass
        self.edge_i = operators.edge_i
        self.edge_j = operators.edge_j
        alignment = operators.edge_alignment_sq
        self.weight_i = 0.9 * operators.base_edge_weights * (
            d_perp_base[self.edge_i] + (d_parallel_base[self.edge_i] - d_perp_base[self.edge_i]) * alignment
        )
        self.weight_j = 0.9 * operators.base_edge_weights * (
            d_perp_base[self.edge_j] + (d_parallel_base[self.edge_j] - d_perp_base[self.edge_j]) * alignment
        )
        self.previous = np.zeros_like(self.screened_mass)

    def solve(self, rhs, conductivity):
        weights = self.weight_i * conductivity[self.edge_i] + self.weight_j * conductivity[self.edge_j]
        phi = self.previous
        size = rhs.size
        tolerance = 1e-12 * np.max(np.abs(rhs)) + 1e-14
        for _ in range(24):
            flux = weights * (phi[self.edge_i] - phi[self.edge_j])
            stiffness_phi = np.bincount(self.edge_i, flux, minlength=size) - np.bincount(
                self.edge_j, flux, minlength=size
            )
            residual = rhs - (self.screened_mass * phi + stiffness_phi)
            if np.max(np.abs(residual)) <= tolerance:
                self.previous = phi
                return phi.copy()
            phi = phi + self.intact_solver(residual)
        stiffness = build_weighted_stiffness(size, self.edge_i, self.edge_j, weights)
        system = stiffness + sparse.diags(self.screened_mass)
        self.previous = spla.spsolve(system.tocsc(), rhs)
        return self.previous.copy()


def _electric_potential(
    charge_density: np.ndarray,
    membrane_current: np.ndarray,
    dipole_interaction: sparse.csr_matrix,
    phi_operators: SurfaceOperators,
    phi_solver: callable,
    params: MechanisticSurfaceParams,
    dipole_factor: np.ndarray | None = None,
    conductivity: np.ndarray | None = None,
    variable_solver: _VariablePotentialSolver | None = None,
) -> np.ndarray:
    source = membrane_current
    if params.dipole_source_scaling and dipole_factor is not None:
        source = source * dipole_factor
    source = source * (params.dipole_reference_area_mm2 if params.dipole_quadrature else phi_operators.lumped_mass)
    dipole_drive = (
        np.asarray(dipole_interaction @ source, dtype=float).reshape(-1)
        if dipole_interaction.nnz > 0
        else np.zeros_like(charge_density)
    )
    dipole_gain = params.dipole_field_gain
    if dipole_factor is not None and not params.dipole_source_scaling:
        dipole_gain = dipole_gain * dipole_factor
    rhs = phi_operators.lumped_mass * (
        params.charge_field_gain_per_mM * charge_density - dipole_gain * dipole_drive
    )
    if variable_solver is None:
        phi = np.asarray(phi_solver(rhs), dtype=float).reshape(-1)
    else:
        phi = variable_solver.solve(rhs, conductivity)
    phi -= float(np.average(phi, weights=phi_operators.lumped_mass))
    return phi


def _vascular_clearance_modulation(
    perfusion: np.ndarray,
    oxygen: np.ndarray,
    params: MechanisticSurfaceParams,
) -> np.ndarray:
    perfusion_term = 1.0 - params.clearance_perfusion_gain * (1.0 - np.clip(perfusion, 0.0, 1.0))
    oxygen_term = 1.0 - params.clearance_oxygen_gain * (1.0 - np.clip(oxygen, 0.0, 1.0))
    return np.clip(perfusion_term * oxygen_term, params.min_clearance_factor, 1.25)


def _resolve_threshold_constriction_gain(params: MechanisticSurfaceParams) -> float:
    if params.threshold_constriction_gain is None:
        return float(params.vascular_excitability_gain)
    return float(params.threshold_constriction_gain)


def _vascular_threshold_field(
    baseline_reserve: np.ndarray,
    constriction: np.ndarray,
    params: MechanisticSurfaceParams,
) -> np.ndarray:
    baseline_vulnerability = np.clip(1.0 - np.clip(baseline_reserve, 0.0, 1.0), 0.0, 1.0)
    constriction_gain = _resolve_threshold_constriction_gain(params)
    threshold_factor = (
        1.0
        + params.threshold_baseline_vulnerability_gain * baseline_vulnerability
        + constriction_gain * np.clip(constriction, 0.0, 1.5)
    )
    return np.clip(
        params.activation_k_threshold * threshold_factor,
        params.activation_k_threshold,
        params.max_threshold_factor * params.activation_k_threshold,
    )


def _snapshot_indices(snapshot_times: Sequence[float], dt: float, final_t_end: float) -> tuple[np.ndarray, np.ndarray]:
    requested = np.asarray(tuple(snapshot_times), dtype=float)
    if requested.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    requested = np.clip(requested, 0.0, final_t_end)
    indices = np.rint(requested / dt).astype(int)
    return indices, indices * dt


def _resting_reference(
    n_vertices: int,
    params: MechanisticSurfaceParams,
) -> tuple[float, float, float, float, float, float, float, float]:
    p_k = np.full(n_vertices, params.p_k_leak, dtype=float)
    p_na = np.full(n_vertices, params.p_na_leak, dtype=float)
    p_cl = np.full(n_vertices, params.p_cl_leak, dtype=float)
    v_rest = _ghk_voltage(
        np.full(n_vertices, params.k_e_rest, dtype=float),
        np.full(n_vertices, params.na_e_rest, dtype=float),
        np.full(n_vertices, params.cl_e_rest, dtype=float),
        np.full(n_vertices, params.k_i_rest, dtype=float),
        np.full(n_vertices, params.na_i_rest, dtype=float),
        np.full(n_vertices, params.cl_i_rest, dtype=float),
        p_k,
        p_na,
        p_cl,
    )[0]
    e_k_rest = _nernst_potential(np.array([params.k_e_rest]), np.array([params.k_i_rest]), 1.0)[0]
    e_na_rest = _nernst_potential(np.array([params.na_e_rest]), np.array([params.na_i_rest]), 1.0)[0]
    e_cl_rest = _nernst_potential(np.array([params.cl_e_rest]), np.array([params.cl_i_rest]), -1.0)[0]
    i_k_rest, i_na_rest, i_cl_rest = _membrane_currents(
        np.full(n_vertices, v_rest, dtype=float),
        np.full(n_vertices, e_k_rest, dtype=float),
        np.full(n_vertices, e_na_rest, dtype=float),
        np.full(n_vertices, e_cl_rest, dtype=float),
        np.zeros(n_vertices, dtype=float),
        params,
    )
    pump_rest = _pump_rate(
        np.full(n_vertices, params.na_i_rest, dtype=float),
        np.full(n_vertices, params.k_e_rest, dtype=float),
        np.ones(n_vertices, dtype=float),
        params,
    )[0]
    return (
        float(v_rest),
        float(i_k_rest[0]),
        float(i_na_rest[0]),
        float(i_cl_rest[0]),
        float(pump_rest),
        float(e_k_rest),
        float(e_na_rest),
        float(e_cl_rest),
    )


def run_mechanistic_surface_simulation(
    mesh: SurfaceMesh,
    params: MechanisticSurfaceParams,
    *,
    stimulus_vertex: int,
    snapshot_times: Sequence[float] = (),
    sindy_exporter=None,
    trace_vertices: Sequence[int] = (),
    track_recovery: bool = False,
    stimulus_profile: np.ndarray | None = None,
) -> MechanisticSurfaceSimulationOutput:
    (
        d_parallel_base,
        d_perp_base,
        baseline_reserve,
        constriction_susceptibility,
        ecs_volume_fraction_base,
        ecs_tortuosity_base,
    ) = build_surface_fields(mesh, params)
    operators = build_surface_operators(mesh, d_parallel=d_parallel_base, d_perp=d_perp_base)
    dt_used = float(params.dt) if params.dt is not None else _auto_dt(operators, params)
    phi_operators, phi_solver = _build_potential_solver(mesh, d_parallel_base, d_perp_base, params)
    dipole_interaction = _build_dipole_interaction_matrix(operators, params)

    n_vertices = mesh.n_vertices
    steps = int(round(params.final_t_end / dt_used))
    mt = params.microtubules
    mt_active = mt is not None and not mt.intact_control
    front_drive = mt_active and mt.drive_mode == "wavefront"
    if params.pulse_mt_delay_s < 0:
        raise ValueError("MT delay must be nonnegative")
    delay_steps = round(params.pulse_mt_delay_s / dt_used) if front_drive else 0
    delay_buffer = np.zeros((delay_steps, n_vertices)) if delay_steps else None
    diag = None
    if params.pulse_diagnostics and not params.pulse_recovery:
        raise ValueError("Diagnostics require travelling-pulse mode")
    repolarization = params.repolarization
    adaptation = None
    if params.pulse_recovery:
        if repolarization is not None:
            raise ValueError("Choose only one recovery law")
        if sindy_exporter is not None:
            raise ValueError("Pulse recovery not implemented for SINDy export")
        adaptation = np.zeros(n_vertices)
        recovery_committed = np.zeros(n_vertices, dtype=bool)
    if repolarization is not None:
        if dt_used * (repolarization.rate_s + repolarization.tonic_rate_s + repolarization.reservoir_rate_s) > 1.0:
            raise ValueError("The time step is too large for the repolarization counterflux.")
        adaptation = np.zeros(n_vertices)
        recovery_committed = np.zeros(n_vertices, dtype=bool)
    trace_vertices = tuple(trace_vertices)
    if any(vertex < 0 or vertex >= n_vertices for vertex in trace_vertices):
        raise ValueError("Trace vertices must index the simulation mesh.")
    if params.oxygen_clamp is not None and not (params.min_oxygen <= params.oxygen_clamp <= params.max_oxygen):
        raise ValueError("The oxygen clamp must fall within the oxygen bounds.")
    if (trace_vertices or params.second_stimulus_s is not None) and mt is None:
        raise ValueError("Trace vertices and a second stimulus require microtubule readouts.")
    second_step = None
    if params.second_stimulus_s is not None:
        second_step = round(params.second_stimulus_s / dt_used)
        if not 0 < second_step < steps:
            raise ValueError("The second stimulus must fall within the simulation.")
    second_arrivals = np.full(n_vertices, np.nan) if second_step is not None else None
    previously_active = np.zeros(n_vertices, dtype=bool) if second_step is not None else None
    variable_solver = None
    if mt_active and mt.alpha_sigma:
        variable_solver = _VariablePotentialSolver(
            phi_operators, phi_solver, d_parallel_base, d_perp_base, params.potential_screening
        )
    if mt is not None:
        integrity = np.full(n_vertices, mt.initial_integrity)
        envelope = np.ones(steps + 1)
        area_weights = operators.lumped_mass / operators.lumped_mass.sum()
        traces = np.empty((steps + 1, len(trace_vertices), len(TRACE_FIELDS)))
        trace_index = np.asarray(trace_vertices, dtype=int)
        peak_potential = 0.0
    if track_recovery:
        restored_times = np.full(n_vertices, np.nan)
        recurrence_times = np.full(n_vertices, np.nan)
        minimum_integrity = integrity.copy() if mt is not None else None
    snap_indices, actual_snapshot_times = _snapshot_indices(snapshot_times, dt_used, params.final_t_end)
    snapshot_voltage_mv = np.empty((snap_indices.size, n_vertices), dtype=float)
    snapshot_potassium_e = np.empty((snap_indices.size, n_vertices), dtype=float)
    snapshot_potential = np.empty((snap_indices.size, n_vertices), dtype=float)
    snap_cursor = 0
    (
        v_rest,
        i_k_rest,
        i_na_rest,
        i_cl_rest,
        pump_rest,
        _e_k_rest,
        _e_na_rest,
        _e_cl_rest,
    ) = _resting_reference(n_vertices, params)
    if repolarization is not None:
        resting_target = _activation_target(np.array([params.k_e_rest]), np.array([v_rest]), params)[0]

    potassium_e = np.full(n_vertices, params.k_e_rest, dtype=float)
    sodium_e = np.full(n_vertices, params.na_e_rest, dtype=float)
    chloride_e = np.full(n_vertices, params.cl_e_rest, dtype=float)
    potassium_i = np.full(n_vertices, params.k_i_rest, dtype=float)
    sodium_i = np.full(n_vertices, params.na_i_rest, dtype=float)
    chloride_i = np.full(n_vertices, params.cl_i_rest, dtype=float)
    activation = np.zeros(n_vertices, dtype=float)
    membrane_voltage_mv = np.full(n_vertices, v_rest, dtype=float)
    perfusion = baseline_reserve.copy()
    constriction = np.zeros(n_vertices, dtype=float)
    oxygen = np.full(n_vertices, 1.0 if params.oxygen_clamp is None else params.oxygen_clamp, dtype=float)
    swelling = np.zeros(n_vertices, dtype=float)
    pump_rate = np.full(n_vertices, pump_rest, dtype=float)
    electric_potential = np.zeros(n_vertices, dtype=float)
    d_parallel = d_parallel_base.copy()
    d_perp = d_perp_base.copy()
    ecs_volume_fraction = ecs_volume_fraction_base.copy()
    ecs_tortuosity = ecs_tortuosity_base.copy()

    if params.pulse_perturbation_mM:
        perturbation = params.pulse_perturbation_mM * np.cos(np.arange(n_vertices) * 1.73)
        potassium_e += perturbation
        potassium_i -= ecs_volume_fraction / (1 - ecs_volume_fraction) * perturbation
    if params.pulse_diagnostics:
        weights = operators.lumped_mass
        ext = (potassium_e, sodium_e, chloride_e)
        inte = (potassium_i, sodium_i, chloride_i)
        def totals(alpha):
            return np.array([weights @ (alpha * ce + (1-alpha)*ci) for ce,ci in zip(ext,inte)])
        # Array references change during explicit integration; compute totals using current arrays below.
        initial_amount = totals(ecs_volume_fraction)
        external_exchange = np.zeros(3)
        peak_balance_error = np.zeros(3)
        peak_ion_max = -np.inf
        peak_ion_min = np.inf
        late_max_v = -np.inf
        late_max_k = -np.inf
        mt_at_arrival = np.full(n_vertices,np.nan) if mt is not None else None
    if stimulus_profile is None:
        stimulus_mask = np.linalg.norm(mesh.vertices - mesh.vertices[int(stimulus_vertex)][None, :], axis=1) <= params.stim_radius_mm
    else:
        stimulus_profile = np.asarray(stimulus_profile, dtype=float)
        if stimulus_profile.shape != (n_vertices,) or not np.isfinite(stimulus_profile).all() or np.any((stimulus_profile < 0) | (stimulus_profile > 1)):
            raise ValueError("Stimulus profile must contain one finite weight in [0,1] per vertex")
        stimulus_mask = stimulus_profile > 0
    def apply_stimulus():
        if stimulus_profile is None:
            potassium_e[stimulus_mask] = np.maximum(potassium_e[stimulus_mask], params.stimulus_k_e)
            sodium_e[stimulus_mask] = np.maximum(sodium_e[stimulus_mask] - params.stimulus_na_e_drop, 5.0)
            activation[stimulus_mask] = np.maximum(activation[stimulus_mask], params.stimulus_theta)
        else:
            weight = stimulus_profile[stimulus_mask]
            target_k = params.k_e_rest + weight * (params.stimulus_k_e - params.k_e_rest)
            potassium_e[stimulus_mask] = np.maximum(potassium_e[stimulus_mask], target_k)
            sodium_e[stimulus_mask] = np.maximum(sodium_e[stimulus_mask] - weight * params.stimulus_na_e_drop, 5.0)
            activation[stimulus_mask] = np.maximum(activation[stimulus_mask], weight * params.stimulus_theta)
    if not (params.pulse_recovery and params.stimulus_theta == 0 and params.stimulus_na_e_drop == 0 and params.stimulus_k_e <= params.k_e_rest):
        apply_stimulus()

    if params.pulse_diagnostics:
        external_exchange += totals(ecs_volume_fraction) - initial_amount
    intracellular_rest_osm = params.k_i_rest + params.na_i_rest + params.cl_i_rest
    arrival_times = np.full(n_vertices, np.nan, dtype=float)
    uncrossed = np.ones(n_vertices, dtype=bool)

    for step in range(steps + 1):
        time_s = step * dt_used
        if step == second_step:
            if params.pulse_diagnostics:
                ext = (potassium_e,sodium_e,chloride_e); inte=(potassium_i,sodium_i,chloride_i)
                before_stimulus = totals(ecs_volume_fraction)
            apply_stimulus()
            if params.pulse_diagnostics:
                external_exchange += totals(ecs_volume_fraction) - before_stimulus
        if params.pulse_diagnostics:
            ext=(potassium_e,sodium_e,chloride_e);inte=(potassium_i,sodium_i,chloride_i)
            if params.pulse_conserve_amount:
                peak_balance_error = np.maximum(peak_balance_error,np.abs(totals(ecs_volume_fraction)-initial_amount-external_exchange))
            peak_ion_max=max(peak_ion_max,max(float(x.max()) for x in ext+inte))
            peak_ion_min=min(peak_ion_min,min(float(x.min()) for x in ext+inte))
            if time_s >= params.final_t_end-100:
                late_max_v=max(late_max_v,float(membrane_voltage_mv.max()))
                late_max_k=max(late_max_k,float(potassium_e.max()))
        while snap_cursor < snap_indices.size and step == snap_indices[snap_cursor]:
            snapshot_voltage_mv[snap_cursor] = membrane_voltage_mv
            snapshot_potassium_e[snap_cursor] = potassium_e
            snapshot_potential[snap_cursor] = electric_potential
            snap_cursor += 1

        if mt is not None:
            if mt_active:
                envelope[step] = np.dot(area_weights, integrity ** mt.eta_d)
            peak_potential = max(peak_potential, float(np.max(np.abs(electric_potential))))
            if trace_vertices:
                for column, field in enumerate((
                    integrity, activation, oxygen, swelling, membrane_voltage_mv, potassium_e, electric_potential
                )):
                    traces[step, :, column] = field[trace_index]

        if second_step is not None:
            voltage_active = membrane_voltage_mv >= params.arrival_voltage_threshold_mv
            if step > second_step:
                new_arrival = voltage_active & ~previously_active & np.isnan(second_arrivals)
                second_arrivals[new_arrival] = time_s
            previously_active = voltage_active

        if time_s >= params.min_arrival_t:
            crossed = uncrossed & (membrane_voltage_mv >= params.arrival_voltage_threshold_mv)
            arrival_times[crossed] = time_s
            if params.pulse_diagnostics and mt is not None:
                mt_at_arrival[crossed] = integrity[crossed]
            uncrossed[crossed] = False
            if track_recovery:
                restored = ~uncrossed & np.isnan(restored_times) & (membrane_voltage_mv <= -60.0) & (activation < 0.25)
                if params.pulse_recovery:
                    restored &= potassium_e <= 6.0
                restored_times[restored] = time_s
                recurrence = np.isfinite(restored_times) & np.isnan(recurrence_times) & (
                    membrane_voltage_mv >= params.arrival_voltage_threshold_mv
                )
                recurrence_times[recurrence] = time_s

        if step >= steps:
            continue

        if params.enable_vascular_feedback:
            k_threshold = _vascular_threshold_field(baseline_reserve, constriction, params)
            pump_modulation = _vascular_clearance_modulation(perfusion, oxygen, params)
        else:
            k_threshold = np.full(n_vertices, params.activation_k_threshold, dtype=float)
            pump_modulation = np.ones(n_vertices, dtype=float)

        channel_activation = activation
        if params.pulse_recovery:
            z = np.clip((adaptation - params.pulse_threshold) / 0.20, 0, 1)
            availability = 1.0 - z*z*(3-2*z)
            channel_activation = activation * availability
        elif repolarization is not None:
            availability = repolarization.channel_availability(adaptation)
            channel_activation = activation * availability
        p_k = params.p_k_leak + params.p_k_active * channel_activation
        p_na = params.p_na_leak + params.p_na_active * channel_activation
        p_cl = params.p_cl_leak + params.p_cl_active * channel_activation
        membrane_voltage_mv = _ghk_voltage(
            potassium_e,
            sodium_e,
            chloride_e,
            potassium_i,
            sodium_i,
            chloride_i,
            p_k,
            p_na,
            p_cl,
        )
        membrane_voltage_mv = np.clip(membrane_voltage_mv, -95.0, 35.0)

        e_k = _nernst_potential(potassium_e, potassium_i, 1.0)
        e_na = _nernst_potential(sodium_e, sodium_i, 1.0)
        e_cl = _nernst_potential(chloride_e, chloride_i, -1.0)
        i_k, i_na, i_cl = _membrane_currents(membrane_voltage_mv, e_k, e_na, e_cl, channel_activation, params)
        pump_rate = _pump_rate(sodium_i, potassium_e, oxygen * pump_modulation, params)
        delta_i_k = i_k - i_k_rest
        delta_i_na = i_na - i_na_rest
        delta_i_cl = i_cl - i_cl_rest
        delta_pump = pump_rate - pump_rest
        net_membrane_current = delta_i_k + delta_i_na + delta_i_cl + delta_pump

        d_parallel, d_perp, ecs_volume_fraction, ecs_tortuosity = _dynamic_extracellular_fields(
            d_parallel_base,
            d_perp_base,
            ecs_volume_fraction_base,
            ecs_tortuosity_base,
            swelling,
            params,
            mt.c_m * (1.0 - integrity) if mt_active and mt.c_m else None,
        )

        charge_density = (
            (potassium_e - params.k_e_rest)
            + (sodium_e - params.na_e_rest)
            - (chloride_e - params.cl_e_rest)
        )
        electric_potential = _electric_potential(
            charge_density,
            net_membrane_current,
            dipole_interaction,
            phi_operators,
            phi_solver,
            params,
            mt.dipole_factor(integrity) if mt_active and mt.alpha_d and dipole_interaction.nnz else None,
            mt.conductivity_factor(integrity) if variable_solver is not None else None,
            variable_solver,
        )

        if sindy_exporter is not None:
            k_transport, k_diffusion, k_electrodiffusion = _ion_transport_rhs(
                potassium_e,
                1.0,
                params.potassium_diffusivity_scale,
                operators,
                d_parallel,
                d_perp,
                electric_potential,
                params,
                return_components=True
            )
        else:
            k_transport = _ion_transport_rhs(
                potassium_e,
                1.0,
                params.potassium_diffusivity_scale,
                operators,
                d_parallel,
                d_perp,
                electric_potential,
                params,
                volume_fraction=ecs_volume_fraction if params.pulse_conserve_amount else None,
            )
        na_transport = _ion_transport_rhs(
            sodium_e,
            1.0,
            params.sodium_diffusivity_scale,
            operators,
            d_parallel,
            d_perp,
            electric_potential,
            params,
                volume_fraction=ecs_volume_fraction if params.pulse_conserve_amount else None,
        )
        cl_transport = _ion_transport_rhs(
            chloride_e,
            -1.0,
            params.chloride_diffusivity_scale,
            operators,
            d_parallel,
            d_perp,
            electric_potential,
            params,
                volume_fraction=ecs_volume_fraction if params.pulse_conserve_amount else None,
        )

        alpha = np.maximum(ecs_volume_fraction, 1e-6)
        beta = np.maximum(1.0 - ecs_volume_fraction, 1e-6)
        k_membrane = params.membrane_flux_scale * delta_i_k - 2.0 * params.pump_flux_scale * delta_pump
        na_membrane = params.membrane_flux_scale * delta_i_na + 3.0 * params.pump_flux_scale * delta_pump
        cl_membrane = -params.membrane_flux_scale * delta_i_cl
        if params.pulse_recovery:
            restoring_rate = params.pulse_restore_rate * oxygen
            reservoir_rate = params.pulse_reservoir_rate * oxygen
            k_membrane += gradient_counterflux(restoring_rate, alpha, beta, potassium_e, potassium_i, params.k_e_rest, params.k_i_rest)
            na_membrane += gradient_counterflux(restoring_rate, alpha, beta, sodium_e, sodium_i, params.na_e_rest, params.na_i_rest)
            cl_membrane += gradient_counterflux(restoring_rate, alpha, beta, chloride_e, chloride_i, params.cl_e_rest, params.cl_i_rest)
        elif repolarization is not None:
            restoring_rate = repolarization.restoring_rate(adaptation, oxygen)
            reservoir_rate = (repolarization.reservoir_rate_s * repolarization.recruited_fraction(adaptation)
                              * np.clip(oxygen, 0, 1))
            k_membrane += gradient_counterflux(restoring_rate, alpha, beta, potassium_e, potassium_i,
                                               params.k_e_rest, params.k_i_rest)
            na_membrane += gradient_counterflux(restoring_rate, alpha, beta, sodium_e, sodium_i,
                                                params.na_e_rest, params.na_i_rest)
            cl_membrane += gradient_counterflux(restoring_rate, alpha, beta, chloride_e, chloride_i,
                                                params.cl_e_rest, params.cl_i_rest)
            # Once recruited, recovery continues until all three local state criteria are met.
            recovery_committed &= ~((activation < 0.25) & (membrane_voltage_mv <= -60.0) & (potassium_e <= 6.0))
            next_adaptation = repolarization.advance(adaptation, activation, dt_used, committed=recovery_committed)
            recovery_committed |= ((adaptation < repolarization.recruitment_threshold) &
                                   (next_adaptation >= repolarization.recruitment_threshold))
            adaptation = next_adaptation

        if sindy_exporter is not None:
            # Capture step perfectly aligned in time (O(dt) synchronization)
            k_reaction = k_membrane / alpha
            # Calculate pure geometric targets
            geometric_flux = operators.base_edge_weights * (potassium_e[operators.edge_i] - potassium_e[operators.edge_j])
            lap_k_e = _edge_flux_divergence(operators, geometric_flux)
            drift_geometric = operators.base_edge_weights * (0.5 * (potassium_e[operators.edge_i] + potassium_e[operators.edge_j])) * (electric_potential[operators.edge_i] - electric_potential[operators.edge_j])
            div_k_grad_phi = _edge_flux_divergence(operators, drift_geometric)

            state = {
                'K_e': potassium_e.copy(),
                'V_m': membrane_voltage_mv.copy(),
                'theta': activation.copy(),
                'alpha': alpha.copy(),
                'phi': electric_potential.copy(),
                'Na_e': sodium_e.copy(),
                'Cl_e': chloride_e.copy(),
                'lambda_tortuosity': np.sqrt(1.0 / np.maximum(d_parallel, 1e-6)).copy(), # approximation or pass both
                'wavefront_mask': (membrane_voltage_mv >= -30.0) & (membrane_voltage_mv <= -10.0),
                'stimulus_mask': stimulus_mask
            }
            rhs = {
                'reaction_rhs_K_e': k_reaction.copy(),
                'diffusion_rhs_K_e': k_diffusion.copy(),
                'electrodiffusion_rhs_K_e': k_electrodiffusion.copy(),
                'total_rhs_K_e': (k_transport + k_reaction).copy(),
                'lap_K_e': lap_k_e,
                'div_K_grad_phi': div_k_grad_phi
            }
            sindy_exporter.capture_step(step, time_s, state, rhs, mesh)

        potassium_e = potassium_e + dt_used * (k_transport + k_membrane / alpha)
        sodium_e = sodium_e + dt_used * (na_transport + na_membrane / alpha)
        chloride_e = chloride_e + dt_used * (cl_transport + cl_membrane / alpha)

        potassium_i = potassium_i - dt_used * (k_membrane / beta)
        sodium_i = sodium_i - dt_used * (na_membrane / beta)
        chloride_i = chloride_i - dt_used * (cl_membrane / beta)
        if repolarization is not None or params.pulse_recovery:
            # Exchange with unresolved ion reservoirs is separate from the balanced membrane counterflux.
            reservoir_step = dt_used * reservoir_rate
            if params.pulse_diagnostics:
                ext=(potassium_e,sodium_e,chloride_e);inte=(potassium_i,sodium_i,chloride_i)
                before_reservoir = totals(alpha)
            potassium_e += reservoir_step * (params.k_e_rest - potassium_e)
            sodium_e += reservoir_step * (params.na_e_rest - sodium_e)
            chloride_e += reservoir_step * (params.cl_e_rest - chloride_e)
            potassium_i += reservoir_step * (params.k_i_rest - potassium_i)
            sodium_i += reservoir_step * (params.na_i_rest - sodium_i)
            chloride_i += reservoir_step * (params.cl_i_rest - chloride_i)
            if params.pulse_diagnostics:
                external_exchange += totals(alpha) - before_reservoir

        if mt_active and not front_drive:
            integrity = mt.advance(integrity, activation, oxygen, dt_used)

        theta_target = _activation_target(potassium_e, membrane_voltage_mv, params)
        if repolarization is not None:
            theta_target = np.maximum(theta_target - resting_target, 0.0) / max(1.0 - resting_target, 1e-12)
        theta_target = np.where(potassium_e >= k_threshold, np.maximum(theta_target, 0.55), theta_target)
        if params.pulse_recovery:
            z = np.clip((potassium_e - params.pulse_gate_low) / (params.pulse_gate_high - params.pulse_gate_low), 0, 1)
            theta_target *= z*z*(3-2*z)*availability
        elif repolarization is not None:
            theta_target *= availability
        activation_rate = (theta_target - activation) / max(params.activation_tau, 1e-6)
        if front_drive:
            mt_rate=activation_rate
            if delay_steps:
                slot=step % delay_steps
                mt_rate=delay_buffer[slot].copy()
                delay_buffer[slot]=activation_rate
            integrity = mt.advance(integrity, activation, oxygen, dt_used, activation_rate=mt_rate)
        if track_recovery and mt_active:
            np.minimum(minimum_integrity, integrity, out=minimum_integrity)
        activation = activation + dt_used * activation_rate
        if params.pulse_recovery:
            recovery_committed |= (adaptation >= params.pulse_threshold) & (activation > 0.25)
            recovery_committed &= ~((activation <= 0.25) & (membrane_voltage_mv <= -60.0) & (potassium_e <= 6.0))
            target = (recovery_committed | (activation > 0.25)).astype(float)
            tau = np.where(recovery_committed, 12.0, np.where(target > 0, params.pulse_adapt_tau, params.pulse_release_tau))
            adaptation += dt_used * (target - adaptation) / tau

        osmotic_drive = np.maximum((potassium_i + sodium_i + chloride_i - intracellular_rest_osm) / intracellular_rest_osm, 0.0)
        osmotic_term = (
            params.osmotic_swelling_gain
            * osmotic_drive
            / (osmotic_drive + max(params.osmotic_swelling_half_saturation, 1e-6))
        )
        activity_term = params.activity_swelling_gain * np.clip(activation, 0.0, 1.5)
        swelling_drive = osmotic_term + activity_term
        swelling_target = params.swelling_target_max * swelling_drive / (1.0 + swelling_drive)
        swelling_tau = np.where(
            swelling_target >= swelling,
            params.ecs_swelling_tau,
            params.ecs_swelling_recovery_tau,
        )
        swelling = swelling + dt_used * ((swelling_target - swelling) / np.maximum(swelling_tau, 1e-6))

        if params.pulse_conserve_amount:
            next_alpha = np.clip(ecs_volume_fraction_base * (1 - params.ecs_swelling_volume_fraction_gain * np.clip(swelling, 0, params.swelling_target_max)), params.ecs_volume_fraction_min, params.ecs_volume_fraction_base)
            for field in (potassium_e, sodium_e, chloride_e):
                field *= alpha / next_alpha
            for field in (potassium_i, sodium_i, chloride_i):
                field *= beta / (1-next_alpha)
            ecs_volume_fraction = next_alpha
        if params.enable_vascular_feedback:
            constriction_target = constriction_susceptibility * activation
            perfusion = perfusion + dt_used * (
                (baseline_reserve - perfusion) / params.tau_F + params.a_dil * activation - constriction
            )
            constriction = constriction + dt_used * ((constriction_target - constriction) / params.tau_C)
            if params.oxygen_clamp is None:
                oxygen = oxygen + dt_used * ((perfusion - oxygen) / params.tau_O - params.lambda_oxygen * activation)
        else:
            perfusion = baseline_reserve.copy()
            constriction.fill(0.0)
            if params.oxygen_clamp is None:
                oxygen.fill(1.0)

        if params.pulse_strict:
            for field in (potassium_e, sodium_e, chloride_e, potassium_i, sodium_i, chloride_i):
                if not np.all(np.isfinite(field)) or np.min(field) <= 0 or np.max(field) >= 250:
                    raise FloatingPointError(f"Nonphysical ion concentration at {time_s:.3f}s")
        else:
            np.clip(potassium_e, 1.0, 80.0, out=potassium_e)
            np.clip(sodium_e, 20.0, 170.0, out=sodium_e)
            np.clip(chloride_e, 20.0, 170.0, out=chloride_e)
            np.clip(potassium_i, 20.0, 160.0, out=potassium_i)
            np.clip(sodium_i, 2.0, 80.0, out=sodium_i)
            np.clip(chloride_i, 2.0, 80.0, out=chloride_i)
        np.clip(activation, 0.0, 1.5, out=activation)
        np.clip(swelling, 0.0, params.swelling_target_max, out=swelling)
        np.clip(perfusion, params.min_perfusion, params.max_perfusion, out=perfusion)
        np.clip(oxygen, params.min_oxygen, params.max_oxygen, out=oxygen)
        np.clip(constriction, 0.0, 1.5, out=constriction)

    if params.pulse_diagnostics:
        diag=dict(max_mass_balance_relative_error=float(np.max(peak_balance_error/initial_amount)) if params.pulse_conserve_amount else None,
                  ion_min=peak_ion_min,ion_max=peak_ion_max,late_max_v=late_max_v,late_max_k=late_max_k,
                  median_mt_at_arrival=float(np.nanmedian(mt_at_arrival)) if mt_at_arrival is not None and np.any(np.isfinite(mt_at_arrival)) else None)
    return MechanisticSurfaceSimulationOutput(
        mesh=mesh,
        params=params,
        operators=operators,
        arrival_times=arrival_times,
        membrane_voltage_mv=membrane_voltage_mv,
        activation=activation,
        potassium_e=potassium_e,
        sodium_e=sodium_e,
        chloride_e=chloride_e,
        potassium_i=potassium_i,
        sodium_i=sodium_i,
        chloride_i=chloride_i,
        pump_rate=pump_rate,
        perfusion=perfusion,
        constriction=constriction,
        oxygen=oxygen,
        swelling=swelling,
        baseline_reserve=baseline_reserve,
        constriction_susceptibility=constriction_susceptibility,
        d_parallel=d_parallel,
        d_perp=d_perp,
        ecs_volume_fraction=ecs_volume_fraction,
        ecs_tortuosity=ecs_tortuosity,
        electric_potential=electric_potential,
        dt_used=dt_used,
        snapshot_times=actual_snapshot_times,
        snapshot_voltage_mv=snapshot_voltage_mv,
        snapshot_potassium_e=snapshot_potassium_e,
        snapshot_potential=snapshot_potential,
        microtubule_readout=MicrotubuleReadout(
            final_integrity=integrity,
            times_s=np.arange(steps + 1) * dt_used,
            ecog_envelope=envelope,
            trace_vertices=trace_vertices,
            traces=traces,
            peak_abs_potential_hat=peak_potential,
            second_arrival_times=second_arrivals,
        ) if mt is not None else None,
        pulse_diagnostic_summary=diag,
        recovery_readout=SurfaceRecoveryReadout(
            recovery_times_s=restored_times,
            recurrent_arrival_times_s=recurrence_times,
            minimum_mt_integrity=minimum_integrity,
            adaptation=adaptation,
        ) if track_recovery else None,
    )


def mechanistic_surface_arrival_speed_mm_min(
    output: MechanisticSurfaceSimulationOutput,
    e1_vertex: int,
    e2_vertex: int,
    radius_mm: float = 1.0,
) -> float:
    graph_rows = np.concatenate([output.operators.edge_i, output.operators.edge_j])
    graph_cols = np.concatenate([output.operators.edge_j, output.operators.edge_i])
    graph_data = np.concatenate([output.operators.edge_lengths, output.operators.edge_lengths])
    graph = sparse.coo_matrix(
        (graph_data, (graph_rows, graph_cols)),
        shape=(output.mesh.n_vertices, output.mesh.n_vertices),
    ).tocsr()
    roi_1 = np.asarray(csgraph.dijkstra(graph, directed=False, indices=int(e1_vertex)) <= float(radius_mm), dtype=bool)
    roi_2 = np.asarray(csgraph.dijkstra(graph, directed=False, indices=int(e2_vertex)) <= float(radius_mm), dtype=bool)
    t1 = median_arrival(output.arrival_times, roi_1)
    t2 = median_arrival(output.arrival_times, roi_2)
    if not np.isfinite(t1) or not np.isfinite(t2) or t2 <= t1:
        return float("nan")
    distance = float(csgraph.dijkstra(graph, directed=False, indices=int(e1_vertex))[int(e2_vertex)])
    if not np.isfinite(distance) or distance <= 0.0:
        return float("nan")
    return 60.0 * distance / (t2 - t1)


def mechanistic_edge_speed_stats(output: MechanisticSurfaceSimulationOutput, deep_quantile: float = 0.80) -> dict[str, float]:
    return edge_speed_stats(output, deep_quantile=deep_quantile)
