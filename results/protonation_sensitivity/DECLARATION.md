# Declared analysis plan: protonation-state sensitivity of the SLO simulations

Written 2026-11-24, BEFORE any simulation with the new protonation model exists.
Its SHA256 is recorded in PROJECT_STATUS.md on the day it was written, so the plan
cannot be adjusted after seeing the answer.

## Why this exists

The production topologies (model S) keep every titratable residue in its standard
state at pH 9. The setup plan (MD_protocol.md; the July setup note in PROJECT_STATUS.md)
was to apply the PROPKA3 predictions, and that step was never carried out. This was an
omission, not a decision. No scientific reason for it exists, and none will be offered.
This analysis applies the predictions and asks whether any conclusion of the article
depends on the omission.

## Status of the existing results

The two pre-registered tests (results/reactive_geometry/PREREGISTRATION.md and
results/ensemble_fluctuation/PREREGISTRATION.md) were executed on model S. They stay the
primary results. The model-P analysis is a declared sensitivity analysis. It is reported
in full whatever it shows, side by side with model S, and judged by the same rules.

## Model P (the only differences from model S)

1. Glu349 and Glu752 protonated (GLH; PROPKA3 pKa 10.25 and 9.34 at pH 9).
2. His248 doubly protonated (HIP; 9.45).
3. Lys526 and Lys741 neutral (LYN; 7.23 and 8.54).
4. Chain ends created by unresolved residues are capped: acetyl (ACE) before His6,
   Asn31 and Gly121; N-methylamide (NME) after Asn18 and Ala116. His6 is preceded by
   residues 1-5 in the protein; PROPKA predicts its free amine neutral at pH 9 (7.76),
   and in model S it and the four gap termini carry artificial charges. The Ile839
   carboxylate, an iron ligand, is the only true terminus and is unchanged.

Net charge is unchanged (-11 for the solute). Force fields, metal-site parameters,
substrate parameters, water model, ion count, restraints, integrator, thermostat,
barostat, mass repartitioning and time steps are identical to model S. Including the
iron in the PROPKA run leaves all six predictions unchanged (checked 2026-11-24).

## Systems

WT, I538A, I552A, I553A, L546A, L754A, V750A. The double mutant and I839A are excluded
because no conclusion examined here uses them.

## Protocol (mirrors model S step by step)

1. Start: the model-S replica-1 umbrella window at 2.70 A (its final frame), the
   structure that seeded every model-S clamped run. Convert it to model P (residue
   changes and caps; waters that overlap the new cap atoms are removed). Build with
   tleap using the model-S inputs; set the box from the frame.
2. Minimize; heat to 300 K over 90 ps and equilibrate 1 ns at 1 bar while solute
   heavy-atom restraints are released, as in model S, with the 2.70 A umbrella bias
   (12 kcal/mol/A^2) in place of the 5.5 A upper wall.
3. Re-run the 2.70 A umbrella window under model P (0.5 ns + 5.0 ns, 12 kcal/mol/A^2).
   Its final frame seeds every model-P clamped run.
4. Clamped runs exactly as model S: r0 = 2.55 and 3.40 A, k = 150 kcal/mol/A^2,
   0.3 ns + 3.0 ns, two independent runs per system and clamp (one supplies the final
   frame used as the static configuration, the other 40 frames at stride 75 ps).
5. Stage-5 analog: 3.0 ns at 2.55 A seeded from the model-P static r255 frame, frames
   every 50 ps, configurations chosen by the model-S rule (stride = ceil(tau), at most
   16). Model S ran I538A and L546A in segments because of crashes; model P runs all
   seven continuously.
6. Every random seed is logged. A run that fails technically is repeated with the same
   settings and a new logged seed; failures are logged.

## Quantities, computed by the model-S code on the model-P frames

Q1  achieved r_DA per system and clamp
Q2  per-system mean nearest external closed-shell distance (the 2.42-2.95 A quantity)
Q3  range-weight budget at the 14 static clamped geometries
Q4  pre-registered static test, primary and secondary, exactly as registered
Q5  pre-registered fluctuation test, D1-D3 at both clamps, exactly as registered
Q6  560-configuration F-SAPT panel (native donor): decay rates, R^2, VIF
Q7  transverse exchange Hessian, methane donor, 7 static r255 geometries
Q8  transverse Hessian, native donor, 7 static r255 geometries: exchange eigenvalues
    with fit SE (class at 2 sigma), K_int class, spectral-norm ratio
Q9  K_tot at HF and B3LYP: definiteness, exchange fraction, wall-check agreement
Q10 stage-5 analog: per-configuration sign frequencies of lambda_1 (exchange) and K_int
Q11 Spearman of K_sep against trace, smaller and larger eigenvalue and spectral norm
    (methane series), exact p; model S is recomputed by the same code

Before any model-P number is produced, each extraction step is shown to reproduce the
model-S files exactly from the model-S frames.

## Out of scope (stay on model S, stated in the supplement)

Umbrella PMFs and the exploratory endpoint descriptor; the Franck-Condon reference
snapshots; the constrained transfer geometry; the proton scan, CDFT and RPMD pilots;
the stage-4 method sensitivity (method settings at fixed geometry, not the model); and
the seven near-attack snapshots of Table VII, which were taken from different windows
and replicas per system with no recorded selection rule, so no model-P analog can be
defined without a choice made after the fact.

## Conclusions to be checked, with the rule used for each

C1  Neither primary endpoint is resolved (registered interpretation sets, verbatim).
C2  K_sep at the static clamped geometries is positive in all seven variants.
C3  The smaller native-donor exchange eigenvalue: per-variant class at 2 sigma
    (model S: negative in I538A, I552A, I553A, L546A, WT; positive in L754A;
    V750A unresolved). Agreement is reported variant by variant.
C4  K_int negative definite in six of seven static geometries (model S).
C5  K_tot positive definite in all seven; exchange a small fraction of it.
C6  Per-configuration persistence of the static sign over the stage-5 analog.
C7  The 560-configuration exchange curvature decays approximately log-linearly with
    distance, and the rate is not identifiable apart from the prefactor (VIF > 5).
C8  Most of the range weight lies in the bonding shell, and the mutated side chains
    carry a small share of it.

## Stopping rule

No further protonation models, systems, clamps, descriptors or weightings will be
tried after the model-P results are seen. If model P changes a conclusion, that is
reported in the article as a dependence of the result on the protonation model.
