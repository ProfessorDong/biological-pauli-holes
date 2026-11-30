# Pre-registered analysis plan: reactive-geometry Pauli wall test

Written 2026-08-11, BEFORE any SAPT exchange curvature has been computed on the
clamped configurations, and before the r_DA = 3.40 A reference series exists.
Committed here so the analysis cannot be chosen after seeing the answer.

## Hypothesis

The exchange-repulsion curvature of the closed-shell cavity wall,
k_exch^bio, explains the soybean lipoxygenase KIE ladder when it is evaluated at
the compressed geometry where hydrogen transfer actually occurs, and not when it
is evaluated at the equilibrium near-attack geometry. The equilibrium-geometry
descriptor is already known to fail (main text 2.8); the Franck-Condon and gated
tunnelling analyses both place the reactive geometry well inside van der Waals
contact.

## Why the design is not circular

The per-mutant reactive distances from the Franck-Condon fit (2.53-2.59 A) were
DERIVED FROM the KIEs. Evaluating each mutant at its own inferred distance and
regressing against KIE would manufacture a correlation. Therefore r_DA is
CLAMPED AT A COMMON VALUE for all systems and only the cavity wall differs.

## Known problem with the design, identified before analysis

The stiff clamp (k = 150 kcal/mol/A^2, target 2.55 A) does not equalize the
geometry perfectly. Across the first five systems the achieved <r_DA> spans
2.736-2.800 A, a 0.065 A spread against a within-system SD of ~0.05 A. This is
NOT negligible: our own Morse Franck-Condon calculation shows that 0.048 A of
r_DA spans the entire experimental KIE range 66 to 148. The residual spread also
shows a moderate, non-significant association with the target variable,
Pearson(ln KIE, achieved r_DA) = +0.517, p = 0.37, n = 5, in the direction that
would produce a false positive.

## Committed analysis

PRIMARY. Partial correlation between k_exch^bio and ln KIE, controlling for the
achieved <r_DA> of each clamped simulation. The raw bivariate correlation is
NOT the primary endpoint, because residual geometry can generate it on its own.

SECONDARY. The same quantity at the r_DA = 3.40 A reference clamp. The framework
predicts the descriptor performs better at the reactive geometry than at the
equilibrium geometry; the comparison between the two clamps is the actual claim.

INFERENCE.
  - report the partial correlation with a confidence interval, not a point value
  - exhaustive permutation test over all 7! label assignments for an exact p
  - n = 7 with one covariate: power is marginal by construction. A nominal
    p < 0.05 will NOT be treated as decisive, and the confidence interval will
    be reported alongside any coefficient.
  - if k_exch and achieved r_DA prove collinear to the point that their
    contributions cannot be separated (variance inflation factor > 5), the
    conclusion is that this design cannot resolve the question, and that is
    what will be reported.

STOPPING RULE. No additional systems, clamps, or descriptor variants will be
added after inspecting the outcome. If the result is null it is reported as null,
in the same way the equilibrium-geometry descriptor failure is reported in 2.8.

## Interpretation set in advance

POSITIVE (partial correlation survives control for r_DA, and is stronger at the
reactive clamp than the reference clamp): the Pauli wall is implicated as the
terminal structural actuator of the isotope-effect ladder. This would unify the
2.8 negative with the gating result: mean-geometry descriptors fail because the
reaction does not occur at the mean geometry.

NULL (no partial correlation at either clamp): the exchange-repulsion geometry
of the wall does not by itself account for the ladder, and the framework's
terminal-actuator claim is not supported by this test. Reported as such.

AMBIGUOUS (raw correlation present but destroyed by controlling for r_DA):
reported as uninterpretable at this sample size, with the geometric confound
named as the reason.
