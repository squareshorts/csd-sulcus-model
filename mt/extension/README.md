# Supplementary Software 1

Dendritic structural dynamics in spreading depolarization

Run with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. The solver is included in this archive. Run the commands below from mt/extension in a fresh copy to preserve the supplied results.

    python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3
    python run_sources.py ../..
    python compression.py ../.. --workers 5
    python forward_and_constraints.py
    python electrode_population.py --npz raw/original_dipole_only.npz
    python verify.py

The Zenodo distribution includes the full NPZ traces and compressed scenario table. In a GitHub checkout, regenerate these files with the commands above before verification. To verify an extracted Zenodo copy, run the last command alone. For upstream tests run python -m pytest -q with PYTHONPATH set to the absolute mt/csd_v06/src directory from mt/csd_v06. The base solver is unchanged from v0.7.3.

The source script instruments the tagged solver in memory, retaining all ionic updates. cal_intact integrates the original source while accumulating area-weighted, centered dipole potential energy for three alternatives on this same trajectory. Scale factors are fixed for subsequent integrations. pump includes stoichiometric pump weighting and total adds signed homeostatic flux. The original disabled condition is common to all source choices. The original sham is in compression_raw. Timing is in seconds and interpolated speed is in mm/min. Empty transit values denote absent waves in controls.

The compression sweep includes 30 runs on the reference mesh. The CSV reports percent slowing relative to matched intact waves and local fundal estimates. These sampled quantities do not describe whole-surface extrema. Raw NPZ files include native probe traces and vertex event times. Runtimes and row order can vary. The source and compression sweeps do not repeat the original publication's entire geometry and resolution matrix.

The two input scenario tables contain 504 diameter-constrained and 1008 broader cable configurations. The forward script independently recomputes gains at two resolutions. The lead-field script checks the archived arrival steps against the new dipole-only simulation. The weights assume independent sources and uniform conductivity. Positions and parameter combinations are deterministic scenarios. No biological sampling intervals or empirical calibration are implied.

The full scenario table is included in the Zenodo ZIP as forward_scenarios.csv.gz. The forward script regenerates the uncompressed CSV.
