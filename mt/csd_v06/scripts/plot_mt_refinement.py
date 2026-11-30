"""Render the three replacement v0.4.1 publication figures."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_mt_study import HYPOXIA, NORMOXIA, STATIC, TREATMENT_COLORS, TREATMENT_NAMES, save
from run_mt_refinement import OUTPUT, pulse_name

MODES = (("front", "Transient MT drive"), ("repolarizing", "Transient MT drive + repolarization"))
PULSE_COLORS = {60: "#A14837", 120: "#875091", 240: "#137A75"}
LEGACY_OUTPUT = OUTPUT.parent / "v0.4.0-mt"


def traces(path, chosen_roles):
    opener = gzip.open if path.suffix == ".gz" else open
    data = defaultdict(list)
    fields = ("time_s", "ecog_envelope", "m", "theta", "voltage_mv", "potassium_e_mm", "potential_hat")
    with opener(path, "rt", newline="") as file:
        for row in csv.DictReader(file):
            if (row["case"], row["vertex_role"]) in chosen_roles:
                data[row["case"], row["vertex_role"]].append([float(row[key]) for key in fields])
    if set(data) != chosen_roles:
        raise ValueError(f"Missing traces in {path.name}: {chosen_roles - set(data)}")
    return {key: dict(zip(fields, np.asarray(value).T)) for key, value in data.items()}


def trajectory_figure(folder, curves):
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.25), sharex=True, layout="constrained")
    fields = [
        ("m", "MT integrity, $m$"), ("theta", r"Activation, $\theta$"), ("voltage_mv", "Membrane voltage (mV)"),
        ("potassium_e_mm", "Extracellular potassium (mM)"), ("potential_hat", r"Potential, $\hat\phi$"),
        ("ecog_envelope", "Area-weighted ECoG proxy"),
    ]
    for ax, (field, ylabel) in zip(axes.flat, fields):
        for trace, color, label, linestyle in curves:
            ax.plot(trace["time_s"], trace[field], color=color, label=label, lw=1.4, ls=linestyle)
        ax.set(xlim=(0, 480), ylabel=ylabel)
        ax.grid(axis="y", alpha=0.20)
    axes[0, 1].axhline(0.25, color=STATIC, ls=":", lw=0.8)
    axes[0, 0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.10))
    for ax in axes[-1]:
        ax.set_xlabel("Time after focal stimulus (s)")
    fig.suptitle("Single-wave recovery at the upstream electrode of the 2.4 mm fold")
    save(fig, folder, "01_state_trajectories")


def vehicle_figure(folder, pulse_traces, rows):
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.5), sharex=True, sharey=True, layout="constrained")
    for (mode, mode_label), axs in zip(MODES, axes):
        for (oxygen, condition), ax in zip(((1.0, "Normoxia"), (0.4, "Hypoxia")), axs):
            single = pulse_name(mode, oxygen, "vehicle", 0)
            guide = rows[single]
            for threshold in ("t50", "t80"):
                ax.axhline(float(guide[f"{threshold}_target"]), color="#A8AFB2", lw=0.8, ls=":", zorder=0)
            for interval in (60, 120, 240):
                key = pulse_name(mode, oxygen, "vehicle", interval)
                trace = pulse_traces[key, "stimulus"]
                ax.plot(trace["time_s"], trace["ecog_envelope"], color=PULSE_COLORS[interval],
                        lw=1.35, label=f"{interval} s")
                ax.axvline(interval, color=PULSE_COLORS[interval], ls=":", alpha=0.45, lw=0.8)
            trace = pulse_traces[single, "stimulus"]
            ax.plot(trace["time_s"], trace["ecog_envelope"], color=STATIC, lw=1.35, ls="--",
                    label="Single pulse")
            ax.set(title=f"{mode_label} · {condition}", xlim=(0, 1500), ylim=(0, 1.04))
            ax.grid(axis="y", alpha=0.15)
    for ax in axes[:, 0]:
        ax.set_ylabel("Area-weighted ECoG proxy")
    for ax in axes[-1, :]:
        ax.set_xlabel("Time after first stimulus (s)")
    axes[0, 0].legend(frameon=False, loc="lower right", ncols=2)
    fig.suptitle("Paired-pulse envelope recovery by oxygen and repolarization mode")
    save(fig, folder, "04_paired_pulse_oxygen")


def drug_figure(folder, pulse_traces):
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.5), sharex=True, sharey=True, layout="constrained")
    for (mode, mode_label), axs in zip(MODES, axes):
        for (oxygen, condition), ax in zip(((1.0, "Normoxia"), (0.4, "Hypoxia")), axs):
            for treatment, color in TREATMENT_COLORS.items():
                trace = pulse_traces[pulse_name(mode, oxygen, treatment, 240), "stimulus"]
                ax.plot(trace["time_s"], trace["ecog_envelope"], color=color, label=TREATMENT_NAMES[treatment],
                        lw=1.5, ls="--" if treatment == "nocodazole" else "-")
            ax.axvline(240, color=STATIC, lw=0.9, ls=":")
            ax.set(title=f"{mode_label} · {condition}", xlim=(0, 1500), ylim=(0, 1.04))
            ax.grid(axis="y", alpha=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Area-weighted ECoG proxy")
    for ax in axes[-1, :]:
        ax.set_xlabel("Time after first stimulus (s)")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("Simulated MT pharmacology at the 240 s paired-pulse interval")
    save(fig, folder, "05_pharmacology")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--legacy-output", type=Path, default=LEGACY_OUTPUT)
    args = parser.parse_args()
    folder = args.output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    with (args.output / "batch_c_paired_recovery.csv").open(newline="") as file:
        rows = {row["case"]: row for row in csv.DictReader(file)}
    desired_pulses = {
        (pulse_name(mode, oxygen, drug, interval), "stimulus")
        for mode, _ in MODES for oxygen in (1, 0.4) for drug in TREATMENT_NAMES
        for interval in ((0, 60, 120, 240) if drug == "vehicle" else (240,))
    }
    repol_key = pulse_name("repolarizing", 1, "vehicle", 0), "upstream"
    desired_pulses.add(repol_key)
    pulse_traces = traces(args.output / "batch_c_traces.csv.gz", desired_pulses)
    legacy_key = "phase_d2.4_k0.25", "upstream"
    old = traces(args.legacy_output / "traces.csv", {legacy_key})
    new = traces(args.output / "batch_a_traces.csv.gz", {("fold_2.4_m1", "upstream")})
    trajectory_figure(folder, [
        (old[legacy_key], STATIC, "Sustained drive", ":"),
        (new["fold_2.4_m1", "upstream"], NORMOXIA, "Transient drive", "-"),
        (pulse_traces[repol_key], HYPOXIA, "Transient + repolarization", "--"),
    ])
    vehicle_figure(folder, pulse_traces, rows)
    drug_figure(folder, pulse_traces)


if __name__ == "__main__":
    main()
