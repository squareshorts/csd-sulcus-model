# Reduced ionic travelling-pulse experiments

These experiments are an independent one-dimensional constant-extracellular-volume reduction of the public JTB solver (Pereira et al., doi:10.1016/j.jtbi.2026.112614; source commit 4996a106). They do not reproduce or modify the local two-dimensional microtubule branch. No atlas results are claimed. Candidate potassium gating, availability adaptation, gradient exchange and external reservoir terms are phenomenological. The latter do not conserve total ions in the modeled tissue; they represent unresolved exchange, and require independent constraints. The model contains no explicit synaptic activity generator or biophysical EEG forward solution. The synaptic factor is an alternative phenomenological observation function, not a validated adenosine model. The MT factor and oxygen-dependent time constants are assumed, not inferred from physiological data.

## Reproduction

Python with numpy, pandas, numba. From this directory:

```
python pulse.py
python validate.py
python targeted.py
python fine_grid.py
python observation_tests.py
python identifiability.py
```

`pulse_extended.py` implements the candidate ionic kinetics. It keeps the published GHK, leak/active conductances, pump, baseline subtraction and screened charge field in a simplified spatial discretization. `pulse.py` is the initial 75-condition screen; `validate.py` is the 108-condition extended screen. The normoxic selected setting uses 115 s adaptation recruitment, 0.55 threshold, gradient exchange 0.015/s, reservoir 0.005/s. These are exploratory selections; no out-of-sample parameter validation is implied. All central probe crossings must be ordered. Local repolarization requires V <= -60 mV, extracellular K <= 6 mM and activation <= 0.25 following arrival. Matched sham concentrations provide oxygen-specific comparisons. A second-wave criterion uses source recovery and ordered central recrossings; the single-stimulus control has no second challenge. The present implementation does not independently track all repeat spontaneous crossings in a sham. The spatial convergence criterion remains unmet for percent-level speed effects.

## Outputs

- `screen.csv` (75 exploratory settings), `extended_screen.csv` (108 conditions), `convergence_and_shams.csv`, `fine_grid.csv`, `paired_pulses.csv`.
- `observation_falsification.csv` and compressed 5-second sampled local traces. Local observation law E=m^p*s. The MT and synaptic losses are driven by the same positive activation-rate signal, but each has its own gain and recovery time. The intact and structural-null conditions are separate. The comparison of 180 s versus 1260 s structural relaxation independently crosses the two oxygen clamps; the recovery time ratio is prescribed. The observation factors do not feed into the ionic equations in these tests, so equal wave speeds follow by construction.
- `identifiability.csv`: with linear structural observation and equal suppression/recovery coefficients, structural and synaptic models have identical envelopes and voltage/arrival trajectories. This is a counterexample to uniquely identifying structural loss from those measurements alone. It does not establish that biological adenosine and cytoskeletal mechanisms have identical kinetics.

The positive result is the existence of travelling pulses and repeated stimulation in a reduced ionic model. The decisive remaining work requires the complete original MT surface solver, geometry assets and original JTB configurations: reproduce matched quiet controls, validate mass balance and full mesh propagation, establish spatial convergence, and then test structural modulation of the orientation-dependent field. No manuscript-ready causation or velocity invariance claim follows from this pilot.
