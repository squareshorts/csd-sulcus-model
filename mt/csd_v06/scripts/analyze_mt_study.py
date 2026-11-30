"""Render the five MT study figures and summarize matched comparisons."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_mt_study import OUTPUT, TRACE_FIELDS

NORMOXIA = "#137A75"
HYPOXIA = "#8E4E96"
STATIC = "#606771"
MT = "#B54F32"
TREATMENT_COLORS = {"vehicle": "#2D4559", "taxol": "#137A75", "nocodazole": "#A94C64"}
TREATMENT_NAMES = {"vehicle": "Vehicle", "taxol": "Taxol", "nocodazole": "Nocodazole"}
STATES = {
    "breakthrough": ("o", "Breakthrough"),
    "arrest": ("X", "Arrest"),
    "upstream_failure": ("v", "Upstream failure"),
    "right_censored": ("s", "Still advancing / unresolved"),
}
VARIABLES = ["time_s", "ecog_envelope", *TRACE_FIELDS]
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 10, "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def load_data(output):
    with (output / "simulation_summary.csv").open(newline="") as file:
        rows = {row["case"]: row for row in csv.DictReader(file)}
    traces = defaultdict(list)
    with (output / "traces.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            traces[row["case"], row["vertex_role"]].append([float(row[key]) for key in VARIABLES])
    return rows, {key: dict(zip(VARIABLES, np.asarray(values).T)) for key, values in traces.items()}


def save(fig, folder, name):
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def trajectory_figure(folder, traces):
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.0), sharex=True, layout="constrained")
    fields = (
        ("m", "MT integrity, $m$"), ("theta", "Activation, $\\theta$"), ("voltage_mv", "Membrane voltage (mV)"),
        ("swelling", "Swelling (a.u.)"), ("potential_hat", "Potential, $\\hat{\\phi}$"),
        ("ecog_envelope", "Area-weighted ECoG proxy"),
    )
    for ax, (field, ylabel) in zip(axes.flat, fields):
        for rate, color, label in [(0, STATIC, "Static MT"), (0.25, MT, "Full MT coupling")]:
            trace = traces[f"phase_d2.4_k{rate:g}", "fundus"]
            ax.plot(trace["time_s"], trace[field], color=color, label=label, lw=1.5)
        ax.set(ylabel=ylabel, xlim=(0, 480), xticks=[0, 120, 240, 360, 480])
        ax.grid(axis="y", alpha=0.18)
    axes[0, 1].axhline(0.25, color=STATIC, lw=0.8, ls=":")
    axes[0, 0].legend(frameon=False, loc="center right")
    for ax in axes[-1]:
        ax.set_xlabel("Time after stimulus (s)")
    fig.suptitle("Local trajectories at the Gaussian fold fundus and the surface ECoG proxy")
    save(fig, folder, "01_state_trajectories")


def phase_figure(folder, rows):
    phase = [row for row in rows.values() if row["panel"] == "phase"]
    d = np.array([float(row["fold_depth_mm"]) for row in phase])
    k = np.array([float(row["k_depol"]) for row in phase])
    state = np.array([row["propagation_state"] for row in phase])
    speed = np.array([float(row["wavefront_speed_mm_min"] or "nan") for row in phase])
    fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(9.4, 4.4), layout="constrained")
    mapped = (state == "breakthrough") & np.isfinite(speed)
    if mapped.any():
        colored = ax.scatter(d[mapped], k[mapped], c=speed[mapped], s=67, cmap="viridis",
                             edgecolor="white", linewidth=0.5, zorder=3)
        fig.colorbar(colored, ax=ax, shrink=0.66, label="Speed (mm/min)")
    for value, (marker, label) in STATES.items():
        mask = state == value
        if value != "breakthrough" and mask.any():
            ax.scatter(d[mask], k[mask], marker=marker, s=57, c=MT, zorder=3)
        if mask.any():
            ax.scatter([], [], marker=marker, s=37, c=MT if value != "breakthrough" else "#23837F", label=label)
    successes = np.count_nonzero(state == "breakthrough")
    ax.set(xlabel="Gaussian fold depth (mm)", ylabel="$k_{\\mathrm{depol}}$ (s$^{-1}$)",
           xticks=np.unique(d), yticks=np.unique(k), title=f"Breakthrough in {successes}/{len(phase)} runs")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2)
    for rate in np.unique(k):
        panel = sorted((row for row in phase if float(row["k_depol"]) == rate),
                       key=lambda row: float(row["fold_depth_mm"]))
        times = [float(row["downstream_arrival_s"] or "nan") for row in panel]
        group = rate in (0, 0.05, 0.25, 0.40)
        ax_t.plot(np.unique(d), times, marker="o" if group else None, ms=3,
                  color=plt.get_cmap("plasma")(0.15 + 1.8 * rate), alpha=1 if group else 0.38,
                  ls="--" if rate == 0 else "-", label=f"{rate:.2f}" if group else None)
    ax_t.set(xlabel="Gaussian fold depth (mm)", ylabel="Downstream arrival (s)", xticks=np.unique(d),
             title="Time to observed breakthrough")
    ax_t.grid(alpha=0.2)
    ax_t.legend(title="$k_{\\mathrm{depol}}$ (s$^{-1}$)", frameon=False)
    fig.suptitle("Full MT coupling across Gaussian fold depth and depolymerization rate")
    save(fig, folder, "02_phase_diagram")


def atlas_figure(folder, rows):
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.7), layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for index, (group, color) in enumerate([("sulcal", HYPOXIA), ("flatter", NORMOXIA)]):
        pairs = [(float(rows[row["reference_case"]]["wavefront_speed_mm_min"]),
                  float(row["wavefront_speed_mm_min"]))
                 for row in rows.values() if row["panel"] == f"fsaverage6_{group}" and row["arm"] == "1"
                 and row["wavefront_speed_mm_min"] and rows[row["reference_case"]]["wavefront_speed_mm_min"]]
        pairs = np.array(pairs, dtype=float).reshape((-1, 2))
        ax = axes[index]
        for a, b in pairs:
            ax.plot([0, 1], [a, b], color=color, marker="o", ms=3, alpha=0.60, lw=1)
        ax.set(xticks=[0, 1], xticklabels=["Static MT", "Dipole–MT"], xlim=(-0.25, 1.25),
               title=f"{group.capitalize()} patches (n={len(pairs)})")
        ax.grid(axis="y", alpha=0.2)
        changes = pairs[:, 1] - pairs[:, 0]
        if changes.size > 1 and np.ptp(changes) > 1e-12:
            violin = axes[2].violinplot(changes, positions=[index], widths=0.65, showmedians=True,
                                      showextrema=False)
            for body in violin["bodies"]:
                body.set_facecolor(color)
            violin["cmedians"].set_color(color)
        for value in np.unique(changes):
            count = np.count_nonzero(changes == value)
            offsets = np.linspace(-0.17, 0.17, count) if count > 1 else np.zeros(1)
            axes[2].scatter(index + offsets, np.full(count, value), color=color, s=16, alpha=0.7, zorder=3)
    axes[0].set_ylabel("Traversal speed (mm/min)")
    axes[1].sharey(axes[0])
    axes[2].axhline(0.0, ls=":", color=STATIC)
    axes[2].set(xticks=[0, 1], xticklabels=["Sulcal", "Flatter"], xlim=(-0.55, 1.55),
                ylabel="Paired speed change (mm/min)", title="Dipole–MT minus static MT")
    fig.suptitle("Paired fsaverage6 left-hemisphere patch comparisons")
    save(fig, folder, "03_fsaverage6_paired")


def pulse_key(oxygen, treatment, interval):
    return f"pulse_o{oxygen:g}_{treatment}_" + (f"pair{interval}" if interval else "single")


def pulse_figure(folder, traces):
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.2), sharex="row", sharey="row", layout="constrained")
    for column, interval in enumerate((60, 120, 240)):
        ax, delta_ax = axes[:, column]
        for oxygen, color, label in [(1.0, NORMOXIA, "Normoxia"), (0.4, HYPOXIA, "Hypoxia")]:
            pair = traces[pulse_key(oxygen, "vehicle", interval), "stimulus"]
            single = traces[pulse_key(oxygen, "vehicle", None), "stimulus"]
            time, e = pair["time_s"], pair["ecog_envelope"]
            ax.plot(time, e, c=color, lw=1.4, label=label)
            ax.plot(single["time_s"], single["ecog_envelope"], c=color, ls=":", lw=0.9)
            delta = e - np.interp(time, single["time_s"], single["ecog_envelope"])
            delta_ax.plot(time - interval, delta, c=color, lw=1.25)
        ax.axvline(interval, color=STATIC, ls="--", lw=0.75)
        ax.set(title=f"{interval} s pulse interval", yscale="log", xlim=(0, 1500),
               xlabel="Time after first stimulus (s)")
        delta_ax.axhline(0.0, color=STATIC, ls=":", lw=0.75)
        delta_ax.set(xlabel="Time after second stimulus (s)", xlim=(0, 380))
        delta_ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        for item in (ax, delta_ax):
            item.grid(axis="y", alpha=0.18)
    axes[0, 0].set_ylabel("Area-weighted ECoG proxy")
    axes[1, 0].set_ylabel("Paired minus single-pulse proxy")
    axes[0, 2].legend(frameon=False)
    fig.suptitle("Vehicle paired-pulse responses under oxygen clamps\n"
                 "Solid traces show paired stimuli and dotted traces show single-stimulus controls")
    save(fig, folder, "04_paired_pulse_oxygen")


def pharmacology_figure(folder, traces):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.4), sharex=True, sharey="row", layout="constrained")
    for column, (oxygen, label) in enumerate([(1.0, "Normoxia"), (0.4, "Hypoxia")]):
        for treatment, color in TREATMENT_COLORS.items():
            trace = traces[pulse_key(oxygen, treatment, 120), "stimulus"]
            for ax, field in zip(axes[:, column], ("ecog_envelope", "m")):
                ax.plot(trace["time_s"], trace[field], color=color, label=TREATMENT_NAMES[treatment], lw=1.4)
        axes[0, column].set(title=f"{label}  •  $O/O_0$ = {oxygen:g}", yscale="log")
        axes[1, column].set(xlabel="Time after first stimulus (s)", xlim=(0, 1500))
        for ax in axes[:, column]:
            ax.axvline(120, color=STATIC, ls="--", lw=0.75)
            ax.grid(axis="y", alpha=0.18)
    axes[0, 0].set_ylabel("Area-weighted ECoG proxy")
    axes[1, 0].set_ylabel("MT integrity at stimulus, $m$")
    axes[0, 1].legend(frameon=False)
    fig.suptitle("Simulated MT perturbations at a 120 s interstimulus interval")
    save(fig, folder, "05_pharmacology")


def paired_comparisons(output, rows, traces):
    details = []
    for oxygen in (1.0, 0.4):
        for treatment in TREATMENT_NAMES:
            single_name = pulse_key(oxygen, treatment, None)
            single = rows[single_name]
            control = traces[single_name, "stimulus"]
            for interval in (60, 120, 240):
                name = pulse_key(oxygen, treatment, interval)
                paired = rows[name]
                pair_trace = traces[name, "stimulus"]
                delta = pair_trace["ecog_envelope"] - np.interp(
                    pair_trace["time_s"], control["time_s"], control["ecog_envelope"])
                pulse = float(paired["second_stimulus_s"])
                latest = float(single["downstream_arrival_s"] or "inf")
                distal = paired["second_upcrossing_downstream_s"]
                first = float(paired["downstream_arrival_s"] or "inf")
                if pulse <= first and pulse <= latest and np.isfinite(latest):
                    outcome = "primary_front_overlaps_challenge"
                elif not distal:
                    outcome = "no_distal_upcrossing"
                elif pulse <= first:
                    outcome = "distal_upcrossing_only_with_challenge"
                else:
                    outcome = "repeat_distal_upcrossing"
                details.append(dict(
                    case=name, matched_single=single_name, oxygen_fraction=oxygen, treatment=treatment,
                    interval_s=interval, actual_interval_s=pulse, first_downstream_s=paired["downstream_arrival_s"],
                    single_downstream_s=single["downstream_arrival_s"],
                    post_stimulus_downstream_upcrossing_s=distal, response_status=outcome,
                    pre_challenge_stimulus_theta=paired["stimulus_theta_at_second"],
                    integrity_at_challenge=paired["stimulus_m_at_second"],
                    ecog_at_challenge=paired["ecog_at_second_stimulus"],
                    ecog_min=paired["ecog_min"], ecog_recovery_status=paired["ecog_recovery_status"],
                    ecog_half_recovery_s=paired["ecog_half_recovery_s"],
                    max_abs_paired_minus_single_ecog=float(np.max(np.abs(delta[pair_trace["time_s"] >= pulse]))),
                ))
    with (output / "paired_pulse_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows, traces = load_data(args.output)
    folder = args.output / "figures"
    folder.mkdir(exist_ok=True)
    trajectory_figure(folder, traces)
    phase_figure(folder, rows)
    atlas_figure(folder, rows)
    pulse_figure(folder, traces)
    pharmacology_figure(folder, traces)
    paired_comparisons(args.output, rows, traces)


if __name__ == "__main__":
    main()
