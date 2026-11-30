"""Compare the intact-MT path with the pinned legacy solver and saved benchmarks."""

import argparse
import csv
from dataclasses import fields
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csd_sulcus.microtubules import MicrotubuleDynamics
from csd_sulcus.surface_io import generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import (
    MechanisticSurfaceParams, mechanistic_surface_arrival_speed_mm_min,
    run_mechanistic_surface_simulation,
)
from run_surface_representative import choose_auto_vertices

LEGACY_COMMIT = "4996a1065f65c7b9dc7f758561a2fbeadc3ca34d"
SUSTAINED_MT_COMMIT = "eeccfd2"
BENCHMARK_PATH = "outputs/surface_mechanistic_study/mechanistic_geometry_sweep.csv"
AUDIT_FIELDS = {
    "snapshot_times_s": "snapshot_times",
    "membrane_voltage_mV": "snapshot_voltage_mv",
    "extracellular_potassium_mM": "snapshot_potassium_e",
    "extracellular_potential_hat": "snapshot_potential",
    "arrival_times_s": "arrival_times",
    "final_membrane_voltage_mV": "membrane_voltage_mv",
    "final_extracellular_potassium_mM": "potassium_e",
    "final_extracellular_sodium_mM": "sodium_e",
    "final_extracellular_chloride_mM": "chloride_e",
    "final_intracellular_potassium_mM": "potassium_i",
    "final_intracellular_sodium_mM": "sodium_i",
    "final_intracellular_chloride_mM": "chloride_i",
    "final_activation": "activation",
    "final_swelling": "swelling",
    "final_ecs_volume_fraction": "ecs_volume_fraction",
    "final_ecs_tortuosity": "ecs_tortuosity",
    "dt_used_s": "dt_used",
}


def git_file(path, commit=LEGACY_COMMIT):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT, text=True)


def load_solver(commit):
    module_name = f"csd_sulcus._legacy_{commit}"
    legacy = ModuleType(module_name)
    legacy.__spec__ = importlib.util.spec_from_loader(module_name, loader=None)
    sys.modules[module_name] = legacy
    source = "src/csd_sulcus/surface_mechanistic.py"
    exec(compile(git_file(source, commit), f"{commit}:{source}", "exec"), legacy.__dict__)
    return legacy


def assert_array_parity(actual, legacy):
    checked = []
    for field in fields(legacy):
        old = getattr(legacy, field.name)
        if isinstance(old, (np.ndarray, float)):
            np.testing.assert_array_equal(getattr(actual, field.name), old)
            checked.append(field.name)
    return checked


def verify_sustained_mt():
    old = load_solver(SUSTAINED_MT_COMMIT)
    mesh = generate_folded_strip_mesh(nx=52, ny=24, length_mm=22.0, width_mm=10.0,
                                      fold_depth_mm=2.4, fold_sigma_mm=1.5)
    source, e1, e2 = choose_auto_vertices(mesh)
    common = dict(final_t_end=210.0, dt=0.05, microtubules=MicrotubuleDynamics())
    options = dict(stimulus_vertex=source, trace_vertices=(source, e1, e2), snapshot_times=(0, 100, 210))
    before = old.run_mechanistic_surface_simulation(mesh, old.MechanisticSurfaceParams(**common), **options)
    after = run_mechanistic_surface_simulation(mesh, MechanisticSurfaceParams(**common), **options)
    return {
        "commit": SUSTAINED_MT_COMMIT,
        "exact_fields": assert_array_parity(after, before),
        "exact_mt_fields": assert_array_parity(after.microtubule_readout, before.microtubule_readout),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/v0.4.0-mt/regression.json")
    parser.add_argument("--audit-dir", type=Path, help="Optional directory containing the archived canonical NPZ")
    parser.add_argument("--sustained-mt", action="store_true", help="Also verify v0.4.0 sustained MT parity")
    args = parser.parse_args()
    legacy = load_solver(LEGACY_COMMIT)
    archived_csv = list(csv.DictReader(git_file(BENCHMARK_PATH).splitlines()))
    cases = [("flat", 0.0, 52, 24, 210.0), ("gaussian", 2.4, 52, 24, 210.0)]
    if args.audit_dir:
        cases.append(("canonical_audit", 2.4, 64, 28, 220.0))
    results = []
    for label, depth, nx, ny, duration in cases:
        mesh = generate_folded_strip_mesh(
            nx=nx, ny=ny, length_mm=22.0, width_mm=10.0, fold_depth_mm=depth, fold_sigma_mm=1.5,
        )
        stimulus, e1, e2 = choose_auto_vertices(mesh)
        options = dict(stimulus_vertex=stimulus, snapshot_times=np.arange(0, duration + 0.25, 0.5))
        legacy_out = legacy.run_mechanistic_surface_simulation(
            mesh, legacy.MechanisticSurfaceParams(final_t_end=duration), **options,
        )
        mt_out = run_mechanistic_surface_simulation(
            mesh, MechanisticSurfaceParams(final_t_end=duration, microtubules=MicrotubuleDynamics(k_depol=0.0)),
            **options,
        )
        exact_fields = assert_array_parity(mt_out, legacy_out)
        readout = mt_out.microtubule_readout
        np.testing.assert_array_equal(readout.ecog_envelope, np.ones_like(readout.ecog_envelope))
        np.testing.assert_array_equal(readout.final_integrity, np.ones(mesh.n_vertices))
        result = dict(case=label, depth_mm=depth, dt_s=mt_out.dt_used, exact_fields=exact_fields)
        if label == "canonical_audit":
            with np.load(args.audit_dir / "dipole_aligned_timeseries.npz") as archived:
                for key, attr in AUDIT_FIELDS.items():
                    np.testing.assert_array_equal(archived[key], getattr(mt_out, attr))
            result["archive_exact_fields"] = list(AUDIT_FIELDS)
        else:
            archived = next(row for row in archived_csv if float(row["fold_depth_mm"]) == depth
                            and float(row["fold_sigma_mm"]) == 1.5)
            measured = {
                "dipole_arrival_speed_mm_min": mechanistic_surface_arrival_speed_mm_min(mt_out, e1, e2),
                "dipole_cross_fold_delay_s": mt_out.arrival_times[e2] - mt_out.arrival_times[e1],
                "dipole_max_abs_potential_mV": mt_out.params.field_reference_mV *
                np.max(np.abs(mt_out.electric_potential)),
            }
            for key, value in measured.items():
                np.testing.assert_allclose(value, float(archived[key]), rtol=0, atol=2e-12)
            result["archived_csv_absolute_errors"] = {key: abs(value - float(archived[key]))
                                                       for key, value in measured.items()}
        results.append(result)
        print(f"{label}: exact legacy field parity and saved benchmark verified", flush=True)
    report = dict(legacy_commit=LEGACY_COMMIT, cases=results)
    if args.sustained_mt:
        report["sustained_mt_v0.4.0"] = verify_sustained_mt()
        print("sustained MT: exact v0.4.0 parity", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
