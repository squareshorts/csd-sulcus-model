# Computational materials for dendritic structural dynamics in spreading depolarization

Release 0.7.2. The paper examines the timing and strength of structural feedback on depolarization propagation and the conditional electrical attenuation of beaded dendrites. The source and numerical results are under `csd_v06/`; the directory name is retained for path compatibility. Five manuscript figures are under `figures/`. The original JTB model is cited in the manuscript at https://doi.org/10.5281/zenodo.21384241. The present release has no DOI until its own deposit is completed. The CFF authors are retained from the supplied software attribution, pending confirmation of the new article and deposit author list.

## Verify the supplied results

From the extracted package root, use Python 3.13.5 (tested) and create an isolated environment. On Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-verification.txt
python -m pip install -e '.\csd_v06[dev,analysis]'
python .\verification\verify_results.py .\csd_v06
python .\verification\timing_refinement.py
python .\verification\verify_v07.py
python .\verification\derive_final_metrics.py
python .\verification\footprint_sensitivity.py
python .\verification\build_figures.py
Push-Location .\csd_v06
python -m pytest -q tests/test_v05_pulse.py tests/test_v06.py tests/test_v07_driver.py
Pop-Location
```

All check outputs and regenerated figures remain under `verification/`; the five manuscript PDFs in `figures/` are read-only inputs to these commands. `build_figures.py` assembles the current set under `verification/generated/manuscript_figures/`. The older verifier writes its historical geometry and timing figures only under `verification/generated/v06/`. See `verification/README.md` for precise outputs and optional selected reruns.

## Recompute simulations

From `csd_v06/`, run `python scripts/run_v06_convergence.py --stage STAGE --workers 4` for each of `geometry`, `grid`, `controls`, `timing`, and `coupling`. Then run the newer stages:

```powershell
python scripts/run_v07.py --stage priority --workers 4
python scripts/run_v07.py --stage paired_refinement --workers 4
python scripts/run_v07.py --stage doubled_restriction --workers 4
python scripts/run_v07.py --stage timing_refinement --workers 4
python scripts/measure_v07_arrivals.py
python scripts/run_v06_cable.py
python scripts/run_v06_cable.py --independent
python scripts/run_v07_bridge.py
```

The surface runners resume from existing stage JSONL files. To recompute, work in a separate extracted copy and remove the relevant stage JSONL and CSV files; the NPZs are rewritten by the corresponding configurations. The 13-geometry panel is the v06 `geometry` stage; the v07 `doubled_restriction` stage contains seven additional transport-restriction runs. The 250-s and 300-s native-step refinement runs, including the strongest feedback timing refinement, estimate ordered probe transit and do not establish complete surface recovery. The verification scripts also use the supplied v05 paired-pulse outputs; those exploratory simulations are separate from the fixed-probe panel.

## Interpretation

The timing sweep establishes weak dipole-only effects and stronger transport-coupled effects that depend on feedback delay and strength. At a 5-s delay, substantial structural loss occurs after voltage-defined arrival, during the interval relevant to propagation. The fixed-time integrity comparison with Kirov et al. is a sensitivity analysis, not a fit to microtubule density. The structural proxy uses prescribed kinetics; electrode-level ECoG is outside the model. The source mixing calculation compares independent equal-variance sources with an in-phase equal-amplitude limit under fixed synaptic input. Image-square occupancy is a hypothetical electrical-source fraction. Absolute wave velocity and the transition delay remain mesh sensitive; the stronger feedback timing pattern is evaluated on all three meshes. The footprint sensitivity uses fundus-centred strips of projected widths 2, 5 and 10 mm and compares the measured 220-s normoxic beading trajectory with a hypothetical 440-s endpoint. It is not an electrode or ischemic calibration. The ungated controls concern the formulation evaluated here; exact identity with the archived JTB implementation remains unverified.

The manuscript author list, declarations and new deposit DOI require author confirmation.

The documented v07 stage lists are checked against the archived simulation configurations by `test_v07_driver.py`. The verification commands do not integrate new waves. Exploratory output copies from earlier projects and the superseded solver patch are excluded from this release; the `results/` and `reference/` trees retain the scientific data and comparison code used here.


## Additional morphology sensitivity (v0.7.3)

See [diameter-constrained cable calculations](verification/morphology_sensitivity/README.md) for the additional 504 cases, numerical summary and reproduction command. Existing surface and cable results are retained.
