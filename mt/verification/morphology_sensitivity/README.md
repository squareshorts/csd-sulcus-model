# Diameter-constrained passive dendritic cable analysis (v0.7.3)

The previous v0.7.2 surface simulations, figures and verification materials are retained. This independent passive cable implementation reproduces the 1,008 membrane-area-preserving configurations (minimum RMS gain 0.025139, median 0.813043, maximum 0.999252), and evaluates 504 additional configurations at 10 Hz (168 per prescribed peak diameter ratio).

Run from the repository root:

```sh
python -m pip install "numpy>=2.0" scipy pandas
python mt/verification/morphology_sensitivity/swelling_cable.py --refine
```

The committed summary.csv reports the three scenarios. The script regenerates summary.csv, baseline_scenarios.csv, swelling_scenarios.csv and spatial_refinement.csv. All endpoint cases are repeated at 0.125 micrometres instead of 0.25 micrometres; maximum absolute gain difference 7.689826e-7 (maximum relative difference 1.253530e-6). Each row is a deterministic parameter combination, not a biological replicate.

The sinusoidal cable preserves membrane area and increases volume. Peak diameter ratios 1.20, 1.41 and 1.66 are hypothetical values motivated by the reported diameter changes in Sword, Fomitcheva and Kirov (2024), https://doi.org/10.1177/0271678X241257887; they are not measured peak and neck radius pairs. The population calculations use prescribed equal-power affected-source fractions of 0.916 and 0.446 with independent currents. These are conditional source-level gains, not ECoG predictions; no direct mapping between microtubule density and dendritic diameter is imposed.

The earlier cortical model is preserved at https://doi.org/10.5281/zenodo.21384241 (v0.3.0-jtb-revision).
