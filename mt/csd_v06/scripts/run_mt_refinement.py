"""Run the v0.4.1 single-wave, pre-existing injury and paired-pulse studies."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, replace
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from run_mt_study import ROOT, TRACE_LABELS, arrival_speed, choose_auto_vertices, finite, folded_mesh
from csd_sulcus import MechanisticSurfaceParams, MicrotubuleDynamics, RepolarizationDynamics
from csd_sulcus.atlas_patch import prepare_atlas_multi_patch_panel
from csd_sulcus.microtubules import TRACE_FIELDS
from csd_sulcus.surface_mechanistic import _auto_dt, run_mechanistic_surface_simulation
from csd_sulcus.surface_model import build_surface_fields
from csd_sulcus.surface_ops import build_surface_operators

OUTPUT = ROOT / "results/v0.4.1-mt"
BASE_MT = MicrotubuleDynamics(drive_mode="wavefront")
INTACT_MT = replace(BASE_MT, k_depol=0.0)
REPOLARIZATION = RepolarizationDynamics()
TREATMENTS = {"vehicle": BASE_MT, "taxol": replace(BASE_MT, k_depol=0.2 * BASE_MT.k_depol),
              "nocodazole": replace(BASE_MT, initial_integrity=0.5)}
TABLES = {"A": "batch_a_single_wave.csv", "B": "batch_b_initial_integrity.csv", "C": "batch_c_paired_recovery.csv"}


@dataclass(frozen=True)
class Case:
    name: str
    batches: str
    mesh: object
    vertices: tuple[int, int, int]
    geometry: str
    mt: MicrotubuleDynamics
    oxygen: float = 1.0
    repolarization: RepolarizationDynamics | None = None
    treatment: str = ""
    interval_s: int = 0
    reference: str = ""
    depth_mm: float | None = None
    atlas_center: int | None = None
    duration_s: float = 480.0
    trace: bool = False
    sham: bool = False


def pulse_name(mode, oxygen, treatment, interval):
    return f"{mode}_o{oxygen:g}_{treatment}_" + (f"pair{interval}" if interval else "single")


def comparison_cases(atlas_cache):
    fold = folded_mesh(2.4, 1.5)
    vertices = choose_auto_vertices(fold)
    geometries = [("fold_2.4", fold, vertices, "gaussian", 2.4, None),
                  ("fold_6", folded_mesh(6.0, 1.5), vertices, "gaussian", 6.0, None)]
    panel = prepare_atlas_multi_patch_panel(atlas_cache, n_sulcal=8, n_flat=8,
                                           patch_radius_mm=12.0, min_separation_mm=30.0)
    for category, patches in [("sulcal", panel.sulcal_patches), ("flatter", panel.flat_patches)]:
        if len(patches) != 8:
            raise RuntimeError(f"Expected 8 {category} patches, obtained {len(patches)}")
        geometries.extend(
            (patch.label, patch.mesh, (patch.stimulus_vertex, patch.electrode_1_vertex, patch.electrode_2_vertex),
             f"atlas_{category}", None, patch.center_global_idx)
            for patch in patches
        )
    cases = []
    for key, mesh, readout, group, depth, center in geometries:
        initial_batch = "AB" if depth != 6 else "A"
        cases.extend([
            Case(f"{key}_static", "A", mesh, readout, group, INTACT_MT, depth_mm=depth, atlas_center=center,
                 trace=depth == 2.4),
            Case(f"{key}_m1", initial_batch, mesh, readout, group, BASE_MT, reference=f"{key}_static",
                 depth_mm=depth, atlas_center=center, trace=depth == 2.4),
        ])
        if depth != 6:
            for integrity in (0.75, 0.50, 0.25):
                cases.append(Case(f"{key}_m{integrity:g}", "B", mesh, readout, group,
                                  replace(BASE_MT, initial_integrity=integrity), reference=f"{key}_m1",
                                  depth_mm=depth, atlas_center=center))
    flat = folded_mesh(0, 1.5)
    for integrity in (1.0, 0.75, 0.50, 0.25):
        cases.append(Case(f"flat_m{integrity:g}", "B", flat, vertices, "flat", replace(BASE_MT,
                          initial_integrity=integrity), reference="flat_m1" if integrity < 1 else "",
                          depth_mm=0.0))
    return cases


def pulse_cases():
    fold = folded_mesh(2.4, 1.5)
    vertices = choose_auto_vertices(fold)
    cases = []
    for mode, recovery in (("repolarizing", REPOLARIZATION), ("front", None)):
        for oxygen in (1.0, 0.4):
            for treatment, mt in TREATMENTS.items():
                for interval in (0, 60, 120, 240):
                    name = pulse_name(mode, oxygen, treatment, interval)
                    reference = pulse_name(mode, oxygen, treatment, 0) if interval else ""
                    cases.append(Case(name, "C", fold, vertices, "gaussian", mt, oxygen, recovery, treatment,
                                      interval, reference, 2.4, duration_s=1500.0, trace=True))
            if recovery is not None:
                cases.append(Case(f"{mode}_o{oxygen:g}_sham", "C", fold, vertices, "gaussian", BASE_MT, oxygen,
                                  recovery, "sham", depth_mm=2.4, duration_s=1500.0, trace=True, sham=True))
    return cases


def recovery_metrics(times, env):
    """Use the last upward crossing after the global nadir that persists to the horizon."""
    low = int(np.argmin(env))
    minimum = float(env[low])
    fields = dict(ecog_min=minimum, ecog_nadir_s=float(times[low]))
    depression = 1.0 - minimum
    for percentage in (50, 80):
        target = minimum + (percentage / 100) * depression
        tag = f"t{percentage}"
        elapsed = None
        status = "no_depression"
        if depression > 1e-12:
            status = "right_censored"
            below = np.flatnonzero(env[low:] < target)
            if below.size and low + below[-1] + 1 < len(times):
                i = low + int(below[-1])
                crossing = np.interp(target, env[i:i + 2], times[i:i + 2])
                elapsed = float(crossing - times[low])
                status = "recovered"
        fields[f"{tag}_target"] = target
        fields[f"{tag}_s"] = elapsed
        fields[f"{tag}_status"] = status
        fields[f"{tag}_observation_s"] = float(times[-1] - times[low])
    return fields


def evaluate(case):
    stimulus, upstream, downstream = case.vertices
    params = MechanisticSurfaceParams(
        final_t_end=case.duration_s, oxygen_clamp=case.oxygen, microtubules=case.mt,
        second_stimulus_s=case.interval_s or None, repolarization=case.repolarization,
    )
    if case.sham:
        params = replace(params, stimulus_k_e=params.k_e_rest, stimulus_na_e_drop=0.0, stimulus_theta=0.0)
    parallel, perp, *_ = build_surface_fields(case.mesh, params)
    ops = build_surface_operators(case.mesh, parallel, perp)
    dt = min(0.05, _auto_dt(ops, params))
    params = replace(params, dt=dt)
    vertices = ()
    if case.trace:
        x, y, _ = case.mesh.vertices.T
        fundus = int(np.argmin((x - x[downstream]) ** 2 + y ** 2))
        vertices = (*case.vertices, fundus)
    out = run_mechanistic_surface_simulation(case.mesh, params, stimulus_vertex=stimulus,
                                            trace_vertices=vertices, track_recovery=True)
    mt, recovery = out.microtubule_readout, out.recovery_readout
    arrivals = out.arrival_times
    times, env = mt.times_s, mt.ecog_envelope
    stim_mask = np.linalg.norm(case.mesh.vertices - case.mesh.vertices[stimulus], axis=1) <= params.stim_radius_mm
    front = np.isfinite(arrivals) & ~stim_mask
    local_min = recovery.minimum_mt_integrity[front]
    quantiles = np.quantile(local_min, (0.1, 0.5, 0.9)) if local_min.size else [np.nan] * 3
    actual_interval = round(case.interval_s / dt) if case.interval_s else None
    speed_start = stimulus if case.atlas_center is not None else upstream
    row = dict(
        case=case.name, geometry=case.geometry, fold_depth_mm=case.depth_mm, atlas_center=case.atlas_center,
        n_vertices=case.mesh.n_vertices, initial_m=case.mt.initial_integrity, k_depol_s=case.mt.k_depol,
        drive=case.mt.drive_mode, front_rate_threshold_s=case.mt.front_rate_threshold_s,
        front_rate_reference_s=case.mt.front_rate_reference_s, oxygen_fraction=case.oxygen,
        repolarization_enabled=case.repolarization is not None, treatment=case.treatment,
        matched_reference=case.reference, dt_s=dt, simulated_end_s=float(times[-1]),
        requested_second_stimulus_s=case.interval_s or None,
        second_stimulus_s=float(times[actual_interval]) if actual_interval is not None else None,
        upstream_arrival_s=finite(arrivals[upstream]), downstream_arrival_s=finite(arrivals[downstream]),
        wavefront_speed_mm_min=arrival_speed(ops.graph, arrivals, speed_start, downstream),
        wavefront_reached_fraction=float(np.isfinite(arrivals).mean()),
        nonstimulus_front_min_m_p10=finite(quantiles[0]), nonstimulus_front_min_m_median=finite(quantiles[1]),
        nonstimulus_front_min_m_p90=finite(quantiles[2]),
        nonstimulus_fraction_min_m_0p05_to_0p15=float(np.mean((local_min >= 0.05) & (local_min <= 0.15)))
        if local_min.size else None,
        ecog_initial=float(env[0]), ecog_end=float(env[-1]),
        ecog_at_second=float(env[actual_interval]) if actual_interval is not None else None,
        peak_delta_phi_hat=mt.peak_abs_potential_hat,
        final_mean_theta=float(np.average(out.activation, weights=ops.lumped_mass)),
        final_mean_ke_mM=float(np.average(out.potassium_e, weights=ops.lumped_mass)),
        final_mean_vm_mv=float(np.average(out.membrane_voltage_mv, weights=ops.lumped_mass)),
        final_active_area_fraction=float(np.average(out.activation > 0.25, weights=ops.lumped_mass)),
        repolarized_area_fraction=float(np.average(np.isfinite(recovery.recovery_times_s), weights=ops.lumped_mass)),
        **recovery_metrics(times, env),
    )
    for role, vertex in zip(TRACE_LABELS, case.vertices):
        row[f"{role}_repolarization_s"] = finite(recovery.recovery_times_s[vertex])
        row[f"{role}_recurrent_arrival_s"] = finite(recovery.recurrent_arrival_times_s[vertex])
        row[f"{role}_post_challenge_upcrossing_s"] = (
            finite(mt.second_arrival_times[vertex]) if mt.second_arrival_times is not None else None
        )
    arrays = None
    if case.trace:
        indices = np.arange(0, times.size, max(1, round((1.0 if case.batches == "C" else 0.25) / dt)))
        extra = [times.size - 1, int(np.argmin(env))]
        if actual_interval is not None:
            extra.append(actual_interval)
        indices = np.union1d(indices, extra)
        arrays = dict(times=times[indices], env=env[indices], traces=mt.traces[indices])
    return row, arrays


def compare_pulse(row, single):
    if row["treatment"] == "sham":
        return "sham"
    if single is None:
        return "single_pulse"
    pulse = row["second_stimulus_s"]
    ready = row["stimulus_repolarization_s"]
    seed, proximal, distal = (row[f"{role}_recurrent_arrival_s"] for role in TRACE_LABELS[:3])
    if ready is not None and ready < pulse and seed is not None and seed >= pulse:
        if proximal is not None and distal is not None and seed <= proximal < distal:
            if single["downstream_recurrent_arrival_s"] is None:
                return "independent_second_wave"
            return "recurrent_wave_also_in_single_control"
        return "local_reexcitation_without_confirmed_traversal"
    control_arrival = single["downstream_arrival_s"]
    if control_arrival is not None and pulse < control_arrival:
        return "first_wave_in_progress"
    if ready is None or ready >= pulse:
        return "source_not_repolarized_at_challenge"
    return "no_reactivated_source"


def cached(case, cache, signature):
    setup = {key: value for key, value in vars(case).items() if key not in {"mesh", "mt", "repolarization"}}
    identity = dict(setup, mt=asdict(case.mt), repol=asdict(case.repolarization) if case.repolarization else None,
                    signature=signature)
    digest = sha256(json.dumps(identity, sort_keys=True).encode())
    for field in ("vertices", "faces", "sulcal_depth", "thickness", "preferred_axis", "vascular_risk"):
        digest.update(np.asarray(getattr(case.mesh, field)).tobytes())
    key = cache / f"{case.name}_{digest.hexdigest()[:16]}"
    result, trace = Path(f"{key}.json"), Path(f"{key}.npz")
    if result.exists() and (not case.trace or trace.exists()):
        return json.loads(result.read_text()), trace if case.trace else None, True
    row, arrays = evaluate(case)
    if arrays is not None:
        np.savez_compressed(trace, **arrays)
    temp = result.with_suffix(".tmp")
    temp.write_text(json.dumps(row, allow_nan=False))
    temp.replace(result)
    return row, trace if case.trace else None, False


def export(output, cases, data, batches):
    by_name = {case.name: data[case.name][0] for case in cases}
    for batch in batches:
        rows = []
        for case in cases:
            if batch not in case.batches:
                continue
            row = dict(by_name[case.name])
            ref = by_name.get(case.reference)
            if batch == "B" and case.mt.initial_integrity == 1.0:
                row["matched_reference"] = ""
                ref = None
            v, v0 = row["wavefront_speed_mm_min"], ref["wavefront_speed_mm_min"] if ref else None
            row["speed_change_mm_min"] = v - v0 if v0 and v is not None else None
            row["slowdown_pct"] = 100.0 * (v0 - v) / v0 if v0 and v is not None else None
            flat = by_name.get(f"flat_m{case.mt.initial_integrity:g}") if batch == "B" else None
            vf = flat["wavefront_speed_mm_min"] if flat else None
            row["fold_slowdown_vs_same_m_flat_pct"] = (
                100.0 * (vf - v) / vf if case.geometry == "gaussian" and vf and v is not None else None
            )
            row["paired_response"] = compare_pulse(row, ref) if batch == "C" else ""
            rows.append(row)
        with (output / TABLES[batch]).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for batch in "AC":
        if batch not in batches:
            continue
        with gzip.open(output / f"batch_{batch.lower()}_traces.csv.gz", "wt", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["case", "time_s", "vertex_role", "ecog_envelope", *TRACE_FIELDS])
            for case in cases:
                if batch not in case.batches or not case.trace:
                    continue
                with np.load(data[case.name][1]) as arrays:
                    for time, env, values in zip(arrays["times"], arrays["env"], arrays["traces"]):
                        for role, fields in zip(TRACE_LABELS, values):
                            writer.writerow([case.name, f"{time:.8g}", role, f"{env:.9g}",
                                             *[f"{value:.9g}" for value in fields]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--atlas-cache", type=Path, default=Path.home() / "nilearn_data")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batches", choices=["AB", "C", "ABC"], default="ABC")
    args = parser.parse_args()
    cases = pulse_cases() if "C" in args.batches else []
    if "A" in args.batches:
        cases.extend(comparison_cases(args.atlas_cache))
    cache = args.output / ".runs"
    cache.mkdir(parents=True, exist_ok=True)
    signature = sha256(Path(__file__).read_bytes())
    for filename in ("surface_mechanistic.py", "microtubules.py", "repolarization.py", "surface_model.py", "surface_ops.py"):
        signature.update((ROOT / "src/csd_sulcus" / filename).read_bytes())
    data = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(cached, case, cache, signature.hexdigest()): case.name for case in cases}
        for future in as_completed(jobs):
            name = jobs[future]
            data[name] = future.result()
            print(f"[{len(data)}/{len(cases)}] {name}" + (" (cached)" if data[name][2] else ""), flush=True)
    export(args.output, cases, data, args.batches)


if __name__ == "__main__":
    main()
