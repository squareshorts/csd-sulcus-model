"""Run the MT simulation matrix and export tidy metrics and traces."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csgraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csd_sulcus.atlas_patch import prepare_atlas_multi_patch_panel
from csd_sulcus.microtubules import MicrotubuleDynamics, TRACE_FIELDS
from csd_sulcus.surface_io import SurfaceMesh, generate_folded_strip_mesh
from csd_sulcus.surface_mechanistic import MechanisticSurfaceParams, _auto_dt, run_mechanistic_surface_simulation
from csd_sulcus.surface_model import build_surface_fields
from csd_sulcus.surface_ops import build_surface_operators
from run_surface_representative import choose_auto_vertices

OUTPUT = ROOT / "results/v0.4.0-mt"
BASE = MicrotubuleDynamics()
STATIC = replace(BASE, k_depol=0.0)
DIPOLE = replace(BASE, c_m=0.0, alpha_sigma=0.0)
PHASE_DEPTHS = (0.0, 1.2, 1.8, 2.4, 3.0, 4.0, 5.0, 6.0)
PHASE_RATES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
TREATMENTS = {"vehicle": BASE, "taxol": replace(BASE, k_depol=0.05),
              "nocodazole": replace(BASE, initial_integrity=0.5)}
TRACE_LABELS = ("stimulus", "upstream", "downstream", "fundus")


@dataclass(frozen=True)
class Case:
    name: str
    arm: str
    panel: str
    mesh: SurfaceMesh
    vertices: tuple[int, int, int]
    mt: MicrotubuleDynamics
    duration: float
    reference: str | None = None
    depth: float | None = None
    sigma: float | None = None
    treatment: str | None = None
    oxygen: float | None = None
    interval: float | None = None
    max_dt: float = 0.05
    save_trace: bool = False
    atlas_center: int | None = None


def folded_mesh(depth, sigma):
    return generate_folded_strip_mesh(nx=52, ny=24, length_mm=22.0, width_mm=10.0,
                                      fold_depth_mm=depth, fold_sigma_mm=sigma)


def study_cases(atlas_cache: Path) -> list[Case]:
    representative = folded_mesh(2.4, 1.5)
    phase_vertices = choose_auto_vertices(representative)
    cases = []
    # Long paired runs are queued first to keep workers occupied near the end.
    for oxygen in (1.0, 0.4):
        for treatment, mt in TREATMENTS.items():
            key = f"o{oxygen:g}_{treatment}"
            for interval in (None, 60, 120, 240):
                suffix = "single" if interval is None else f"pair{interval}"
                reference = None if treatment == "vehicle" else f"pulse_o{oxygen:g}_vehicle_{suffix}"
                cases.append(Case(f"pulse_{key}_{suffix}", "3", "paired_pulse", representative,
                                  phase_vertices, mt, 1500.0, reference, 2.4, 1.5, treatment,
                                  oxygen, interval, save_trace=True))
    for depth in reversed(PHASE_DEPTHS):
        mesh = folded_mesh(depth, 1.5)
        for rate in PHASE_RATES:
            name = f"phase_d{depth:g}_k{rate:g}"
            cases.append(Case(name, "2", "phase", mesh, phase_vertices, replace(BASE, k_depol=rate),
                              480.0, f"phase_d{depth:g}_k0" if rate else None, depth, 1.5,
                              save_trace=depth == 2.4 and rate in (0.0, 0.25)))
    for depth, sigma in [(0.0, 1.5)] + [(d, s) for d in (1.2, 1.8, 2.4, 3.0) for s in (1.1, 1.5, 1.9)]:
        mesh = folded_mesh(depth, sigma)
        vertices = choose_auto_vertices(mesh)
        tag = f"gaussian_d{depth:g}_s{sigma:g}"
        cases.extend([
            Case(f"{tag}_static", "0", "gaussian", mesh, vertices, STATIC, 300.0,
                 depth=depth, sigma=sigma),
            Case(f"{tag}_dipole", "1", "gaussian", mesh, vertices, DIPOLE, 300.0,
                 f"{tag}_static", depth, sigma),
        ])
    panel = prepare_atlas_multi_patch_panel(atlas_cache, n_sulcal=8, n_flat=8,
                                           patch_radius_mm=12.0, min_separation_mm=30.0)
    for category, patches in (("sulcal", panel.sulcal_patches), ("flatter", panel.flat_patches)):
        if len(patches) != 8:
            raise RuntimeError(f"Expected 8 {category} atlas patches, found {len(patches)}")
        for patch in patches:
            vertices = (patch.stimulus_vertex, patch.electrode_1_vertex, patch.electrode_2_vertex)
            for arm, label, mt in [("0", "static", STATIC), ("1", "dipole", DIPOLE)]:
                reference = None if arm == "0" else f"{patch.label}_static"
                cases.append(Case(f"{patch.label}_{label}", arm, f"fsaverage6_{category}", patch.mesh,
                                  vertices, mt, 300.0, reference, atlas_center=patch.center_global_idx))
    sensitivity = {"tau_poly_0": (60.0, 300.0), "beta_o": (0.0, 20.0), "alpha_d": (0.0, 0.90),
                   "c_m": (0.0, 0.25), "alpha_sigma": (0.0, 0.35)}
    for field, values in sensitivity.items():
        oxygen = 0.4 if field == "beta_o" else 1.0
        reference = f"sensitivity_o{oxygen:g}_nominal"
        for value in values:
            cases.append(Case(f"sensitivity_{field}_{value:g}", "2", "sensitivity", representative,
                              phase_vertices, replace(BASE, **{field: value}), 300.0, reference,
                              2.4, 1.5, oxygen=oxygen))
    for oxygen in (1.0, 0.4):
        cases.append(Case(f"sensitivity_o{oxygen:g}_nominal", "2", "sensitivity", representative,
                          phase_vertices, BASE, 300.0, depth=2.4, sigma=1.5, oxygen=oxygen))
    for depth in (2.4, 6.0):
        cases.append(Case(f"numerics_d{depth:g}", "2", "time_step_check", folded_mesh(depth, 1.5),
                          phase_vertices, BASE, 480.0, f"phase_d{depth:g}_k0.25", depth, 1.5, max_dt=0.025))
    return cases


def finite(value):
    return float(value) if np.isfinite(value) else None


def recovery(times, envelope):
    nadir = int(np.argmin(envelope))
    minimum = float(envelope[nadir])
    target = (1.0 + minimum) / 2.0
    above = np.flatnonzero(envelope[nadir + 1:] >= target) if minimum < 1.0 - 1e-12 else []
    if len(above):
        hi = nadir + 1 + int(above[0])
        crossing = np.interp(target, envelope[hi - 1:hi + 1], times[hi - 1:hi + 1])
        elapsed = float(crossing - times[nadir])
    else:
        elapsed = None
    return minimum, float(times[nadir]), target, elapsed


def arrival_speed(graph, arrivals, upstream, downstream):
    distances = csgraph.dijkstra(graph, directed=False, indices=[upstream, downstream])
    a, b = (arrivals[dist <= 1.0] for dist in distances)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not a.size or not b.size:
        return None
    delay = np.median(b) - np.median(a)
    return finite(60.0 * distances[0, downstream] / delay) if delay > 0.0 else None


def propagation_state(case, arrivals, horizon):
    _, upstream, downstream = case.vertices
    if np.isfinite(arrivals[downstream]):
        return "breakthrough"
    if not np.isfinite(arrivals[upstream]):
        return "upstream_failure"
    if case.panel not in {"phase", "time_step_check"}:
        return "right_censored"
    x, y, _ = case.mesh.vertices.T
    x2, y2, _ = case.mesh.vertices[downstream]
    y1 = y[upstream]
    projected = (y - y1) * np.sign(y2 - y1)
    channel = (np.abs(x - x2) <= 1.0) & (projected >= 0) & (projected <= abs(y2 - y1))
    early = projected[channel & (arrivals <= horizon - 120.0)]
    observed = projected[channel & np.isfinite(arrivals)]
    if early.size and observed.size and observed.max() <= early.max() + 1e-12:
        return "arrest"
    return "right_censored"


def evaluate(case: Case):
    stimulus, upstream, downstream = case.vertices
    params = MechanisticSurfaceParams(final_t_end=case.duration, microtubules=case.mt,
                                      oxygen_clamp=case.oxygen, second_stimulus_s=case.interval)
    parallel, perp, *_ = build_surface_fields(case.mesh, params)
    operators = build_surface_operators(case.mesh, parallel, perp)
    dt = min(case.max_dt, _auto_dt(operators, params))
    params = replace(params, dt=dt)
    x, y, _ = case.mesh.vertices.T
    fundus = int(np.argmin((x - x[downstream]) ** 2 + y ** 2)) if case.save_trace else None
    trace_vertices = (*case.vertices, fundus) if case.save_trace else ()
    output = run_mechanistic_surface_simulation(case.mesh, params, stimulus_vertex=stimulus,
                                               trace_vertices=trace_vertices)
    readout = output.microtubule_readout
    times, env = readout.times_s, readout.ecog_envelope
    minimum, nadir, target, elapsed = recovery(times, env)
    arrivals = output.arrival_times
    speed_start = stimulus if case.atlas_center is not None else upstream
    state = propagation_state(case, arrivals, times[-1])
    row = dict(
        case=case.name, arm=case.arm, panel=case.panel, reference_case=case.reference,
        fold_depth_mm=case.depth, fold_sigma_mm=case.sigma, atlas_center=case.atlas_center,
        n_vertices=case.mesh.n_vertices, n_faces=case.mesh.n_faces,
        mean_sulcal_depth=float(case.mesh.sulcal_depth.mean()),
        stimulus_vertex=stimulus, upstream_vertex=upstream, downstream_vertex=downstream,
        treatment=case.treatment, oxygen_fraction=case.oxygen, second_stimulus_s=None,
        **asdict(case.mt), dt_s=dt, requested_end_s=case.duration, simulated_end_s=float(times[-1]),
        upstream_arrival_s=finite(arrivals[upstream]), downstream_arrival_s=finite(arrivals[downstream]),
        wavefront_speed_mm_min=arrival_speed(operators.graph, arrivals, speed_start, downstream),
        propagation_state=state, arrest_flag=int(state == "arrest") if state in {"breakthrough", "arrest"} else None,
        crossed_vertex_fraction=float(np.isfinite(arrivals).mean()),
        peak_delta_phi_hat=readout.peak_abs_potential_hat,
        peak_delta_phi_mv=readout.peak_abs_potential_hat * params.field_reference_mV,
        ecog_initial=float(env[0]), ecog_min=minimum, ecog_nadir_s=nadir, ecog_end=float(env[-1]),
        ecog_half_recovery_target=target, ecog_half_recovery_s=elapsed,
        ecog_recovery_status=("no_depression" if minimum >= 1.0 - 1e-12 else
                              "recovered" if elapsed is not None else "right_censored"),
        final_active_area_fraction=float(np.average(output.activation > case.mt.theta_threshold,
                                                    weights=operators.lumped_mass)),
        ecog_at_second_stimulus=None, stimulus_m_at_second=None, stimulus_theta_at_second=None,
        second_upcrossing_upstream_s=None, second_upcrossing_downstream_s=None,
        second_crossed_vertex_fraction=None,
    )
    indices = np.arange(0, times.size, max(1, round(0.5 / dt)))
    if case.interval is not None:
        pulse = round(case.interval / dt)
        second = readout.second_arrival_times
        row.update(
            second_stimulus_s=float(times[pulse]),
            ecog_at_second_stimulus=float(env[pulse]),
            stimulus_m_at_second=float(readout.traces[pulse, 0, 0]),
            stimulus_theta_at_second=float(readout.traces[pulse - 1, 0, 1]),
            second_upcrossing_upstream_s=finite(second[upstream]),
            second_upcrossing_downstream_s=finite(second[downstream]),
            second_crossed_vertex_fraction=float(np.isfinite(second).mean()),
        )
        indices = np.union1d(indices, [pulse])
    traces = None
    if case.save_trace:
        indices = np.union1d(indices, [times.size - 1])
        traces = dict(times=times[indices], ecog=env[indices], traces=readout.traces[indices])
    return row, traces


def run_or_resume(case, cache, solver_hash):
    values = {key: value for key, value in vars(case).items() if key not in {"mesh", "mt"}}
    digest = sha256(json.dumps(dict(values, mt=asdict(case.mt), solver_hash=solver_hash), sort_keys=True).encode())
    for array in (case.mesh.vertices, case.mesh.faces, case.mesh.sulcal_depth, case.mesh.thickness,
                  case.mesh.preferred_axis, case.mesh.vascular_risk):
        digest.update(np.asarray(array).tobytes())
    prefix = cache / f"{case.name}_{digest.hexdigest()[:16]}"
    # Preserve dots in float-valued case names.
    result, trace = Path(f"{prefix}.json"), Path(f"{prefix}.npz")
    if result.exists() and (trace.exists() or not case.save_trace):
        return json.loads(result.read_text()), trace if case.save_trace else None, True
    row, arrays = evaluate(case)
    if arrays is not None:
        np.savez_compressed(trace, **arrays)
    temp = result.with_suffix(".tmp")
    temp.write_text(json.dumps(row, allow_nan=False))
    temp.replace(result)
    return row, trace if case.save_trace else None, False


def export(output, rows, traces):
    by_name = {row["case"]: row for row in rows}
    for row in rows:
        ref = by_name.get(row["reference_case"])
        value, baseline = row["wavefront_speed_mm_min"], ref["wavefront_speed_mm_min"] if ref else None
        row["speed_change_mm_min"] = value - baseline if baseline and value is not None else None
        row["slowdown_pct"] = (100.0 * (baseline - value) / baseline
                              if baseline and value is not None else None)
    with (output / "simulation_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "traces.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "time_s", "vertex_role", "ecog_envelope", *TRACE_FIELDS])
        for name, trace in traces.items():
            with np.load(trace) as arrays:
                for time, env, values in zip(arrays["times"], arrays["ecog"], arrays["traces"]):
                    for label, fields in zip(TRACE_LABELS, values):
                        writer.writerow([name, f"{time:.8g}", label, f"{env:.9g}", *[f"{v:.9g}" for v in fields]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--atlas-cache", type=Path, default=Path.home() / "nilearn_data")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cases = study_cases(args.atlas_cache)
    cache = args.output / ".runs"
    cache.mkdir(parents=True, exist_ok=True)
    solver_hash = sha256(Path(__file__).read_bytes())
    for filename in ("surface_mechanistic.py", "microtubules.py", "surface_model.py", "surface_ops.py"):
        solver_hash.update((ROOT / "src/csd_sulcus" / filename).read_bytes())
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_or_resume, case, cache, solver_hash.hexdigest()): case.name for case in cases}
        for future in as_completed(futures):
            name = futures[future]
            completed[name] = future.result()
            print(f"[{len(completed)}/{len(cases)}] {name}" + (" (cached)" if completed[name][2] else ""), flush=True)
    rows = [completed[case.name][0] for case in cases]
    traces = {case.name: completed[case.name][1] for case in cases if case.save_trace}
    export(args.output, rows, traces)


if __name__ == "__main__":
    main()
