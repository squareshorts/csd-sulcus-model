"""Probe the unmodified ionic model's resting and post-wave states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csd_sulcus.microtubules import MicrotubuleDynamics
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import (
    MechanisticSurfaceParams, _activation_target, _membrane_currents, _nernst_potential,
    _resting_reference, run_mechanistic_surface_simulation,
)
from run_surface_representative import choose_auto_vertices


def diagnose(label, mesh, seed, params):
    times = (params.final_t_end - 200, params.final_t_end)
    out = run_mechanistic_surface_simulation(mesh, params, stimulus_vertex=seed, snapshot_times=times)
    mean = lambda field: float(np.average(field, weights=out.operators.lumped_mass))
    k, na, cl = out.potassium_e, out.sodium_e, out.chloride_e
    vm, theta = out.membrane_voltage_mv, out.activation
    sigmoid = _activation_target(k, vm, params)
    theta_target = np.where(k >= params.activation_k_threshold, np.maximum(sigmoid, 0.55), sigmoid)
    reversal = [_nernst_potential(ext, intra, valence)
                for ext, intra, valence in [(k, out.potassium_i, 1), (na, out.sodium_i, 1),
                                            (cl, out.chloride_i, -1)]]
    i_k, _, _ = _membrane_currents(vm, *reversal, theta, params)
    _, i_k_rest, _, _, pump_rest, *_ = _resting_reference(mesh.n_vertices, params)
    arrivals = out.arrival_times[np.isfinite(out.arrival_times)]
    return dict(
        case=label, oxygen=float(out.oxygen[0]), stimulus_vertex=seed,
        simulated_end_s=params.final_t_end, arrival_fraction=float(arrivals.size / mesh.n_vertices),
        earliest_arrival_s=float(arrivals.min()) if arrivals.size else None,
        latest_arrival_s=float(arrivals.max()) if arrivals.size else None,
        final_k_e_mM=mean(k), final_na_e_mM=mean(na), final_cl_e_mM=mean(cl),
        final_k_i_mM=mean(out.potassium_i), final_na_i_mM=mean(out.sodium_i),
        final_cl_i_mM=mean(out.chloride_i),
        final_theta=mean(theta), final_unfloored_theta_target=mean(sigmoid),
        final_abs_theta_rate_s=max(abs(theta_target - theta)) / params.activation_tau,
        area_fraction_k_above_activation_threshold=mean(k >= params.activation_k_threshold),
        area_fraction_theta_above_mt_threshold=mean(theta > 0.25),
        final_vm_mv=mean(vm), area_fraction_vm_below_arrival_threshold=mean(vm < params.arrival_voltage_threshold_mv),
        final_swelling=mean(out.swelling), resting_pump_rate=pump_rest,
        final_pump_rate=mean(out.pump_rate),
        k_current_contribution=mean(params.membrane_flux_scale * (i_k - i_k_rest)),
        k_pump_contribution=mean(-2 * params.pump_flux_scale * (out.pump_rate - pump_rest)),
        max_abs_k_change_last_200s_mM=float(np.max(abs(out.snapshot_potassium_e[-1] -
                                                     out.snapshot_potassium_e[-2]))),
        max_abs_v_change_last_200s_mV=float(np.max(abs(out.snapshot_voltage_mv[-1] -
                                                     out.snapshot_voltage_mv[-2]))),
    )


def diagnose_case(case):
    row = diagnose(*case)
    print(row["case"], row["earliest_arrival_s"], row["latest_arrival_s"], row["final_theta"], flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/v0.4.1-mt/legacy_state_diagnosis.csv")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    flat = generate_folded_strip_mesh(nx=4, ny=4, length_mm=4.0, width_mm=4.0, fold_depth_mm=0)
    fold = generate_folded_strip_mesh(nx=52, ny=24, length_mm=22.0, width_mm=10.0,
                                      fold_depth_mm=2.4, fold_sigma_mm=1.5)
    stim, _, _ = choose_auto_vertices(fold)
    legacy = MechanisticSurfaceParams(dt=0.05, final_t_end=1500.0)
    intact = replace(legacy, microtubules=MicrotubuleDynamics(k_depol=0.0))
    quiet = replace(legacy, stimulus_k_e=legacy.k_e_rest, stimulus_na_e_drop=0.0, stimulus_theta=0.0)
    cases = [
        ("homogeneous_quiet", flat, 0, replace(quiet, stim_radius_mm=10.0)),
        ("homogeneous_quiet_hypoxia", flat, 0, replace(quiet, stim_radius_mm=10.0, oxygen_clamp=0.4)),
        ("homogeneous_excited", flat, 0, replace(legacy, stim_radius_mm=10.0)),
        ("quiet_fold_normoxia", fold, stim, replace(quiet, final_t_end=240.0, oxygen_clamp=1.0)),
        ("quiet_fold_hypoxia", fold, stim, replace(quiet, final_t_end=240.0, oxygen_clamp=0.4)),
        ("intact_fold_normoxia", fold, stim, replace(intact, oxygen_clamp=1.0)),
        ("intact_fold_hypoxia", fold, stim, replace(intact, oxygen_clamp=0.4)),
        ("sustained_mt_fold_normoxia", fold, stim, replace(legacy, microtubules=MicrotubuleDynamics())),
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(diagnose_case, cases))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
