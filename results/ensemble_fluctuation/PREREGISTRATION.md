# Pre-registered analysis plan: dynamical (ensemble-fluctuation) Pauli wall test

Written BEFORE any multi-frame exchange curvature has been computed. Committed so
the analysis cannot be chosen after seeing the answer. This is the second
pre-registered test in this project; the first (static, single-configuration) is
at results/reactive_geometry/PREREGISTRATION.md and returned a null.

## Motivation

Every descriptor tested so far is a STATIC property: exchange curvature at one
geometry, a mean near-attack angle, a reweighted ensemble mean. All failed to
explain the isotope-effect ladder. Two independent lines of evidence say the
operative variable in distal control of enzymatic hydrogen transfer is protein
FLEXIBILITY rather than instantaneous geometry: a long-range network coupling
active-site flexibility to subunit interactions 20 A away in a thermophilic
alcohol dehydrogenase (Nagel, Cun & Klinman, JBC 288, 14087, 2013), and
hydrogen-deuterium exchange linking distal solvent-exposed motions to the thermal
activation barrier in soybean lipoxygenase itself (Offenbacher et al., ACS Cent.
Sci. 3, 570, 2017).

The exact rate decomposition of the manuscript identifies isotope-specific
REWEIGHTING OF A DISTRIBUTION as the only possible origin of a kinetic isotope
effect. A single configuration discards that distribution by construction. The
hypothesis under test here is therefore that the FLUCTUATION of the Pauli wall,
not its mean, carries the mutant-to-mutant contrast.

## Design

For each of the 7 JBC variants, k_exch^bio is computed by the SAME audited
SAPT0/jun-cc-pVDZ native-fragment protocol used throughout, on N_FRAMES frames
sampled uniformly from the production segment of the clamped trajectory, at BOTH
clamps (reactive 2.55 A, reference 3.40 A). Frames are strided uniformly rather
than chosen, and the stride is fixed here before any values exist.

  N_FRAMES = 40 per system per clamp   (7 x 40 x 2 = 560 SAPT calculations)
  frames taken at uniform stride over the production colvar record
  identical fragment definitions, capping, basis and 5-point scan as main text

## Candidate descriptors, FIXED IN ADVANCE

Exactly three, declared now, no others to be tested afterwards:

  D1  mean of k_exch over frames            <k_exch>
  D2  standard deviation over frames         sd(k_exch)      [the fluctuation]
  D3  relative fluctuation                   sd(k_exch)/<k_exch>

D2 is the PRIMARY descriptor, because it is the direct operationalization of the
hypothesis. D1 and D3 are secondary and are reported whatever they show. D1 is
also the sanity link to the completed static test: it should reproduce that
result approximately, and if it does not, the frame sampling is suspect.

## Committed analysis

PRIMARY   partial correlation of D2 with ln KIE, controlling for the achieved
          <r_DA> of each clamped run, at the REACTIVE clamp.
SECONDARY the same at the reference clamp, and the contrast between clamps.
          Also D1 and D3 at both clamps, reported regardless of outcome.

INFERENCE
  - exhaustive permutation over all 7! = 5040 label assignments for an exact p
  - bootstrap 95% confidence interval, reported with every coefficient
  - variance inflation factor reported; VIF > 5 aborts that endpoint as
    unresolvable, exactly as in the static test
  - MULTIPLICITY: three descriptors x two clamps = 6 tests. The primary endpoint
    is D2 at the reactive clamp and is interpreted at face value. All others are
    secondary and any nominal significance among them will be reported WITH a
    Bonferroni-adjusted threshold (0.05/6 = 0.0083) and treated as exploratory.
  - n = 7 with one covariate: power is marginal by construction. A nominal
    p < 0.05 will NOT be called decisive; the confidence interval governs.

STOPPING RULE. No further descriptors, frame counts, clamps, systems or
weightings will be tried after the outcome is known. If the result is null it is
reported as null, alongside the static null, and the paper concludes that both
forms of the hypothesis are unsupported.

## Interpretation set in advance

POSITIVE (D2 partial correlation survives control for r_DA at the reactive clamp,
CI excluding zero): the fluctuation of the Pauli wall, not its mean, carries the
isotope-effect contrast. This would convert the static null into a mechanism: the
descriptor was previously measuring the wrong moment of the right quantity.

NULL (D2 not resolved): both the static and dynamical forms of the confinement
hypothesis are unsupported on this system at this sample size. Reported as such,
and the manuscript concludes there rather than proposing a third form.

AMBIGUOUS (D1 or D3 significant but D2 not, or significance only without the
multiplicity adjustment): reported as exploratory and explicitly NOT claimed as
support, because it would be a post hoc selection among pre-declared alternatives.
