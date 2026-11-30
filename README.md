# Biological Pauli Holes — analysis code and numerical results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22927663.svg)](https://doi.org/10.5281/zenodo.22927663)

Code and numerical results for a study of whether Pauli confinement of a
transferring hydrogen can contribute to enzyme catalysis, tested in soybean
lipoxygenase (SLO).

**Authors:** Liang Dong (corresponding, Liang_Dong@baylor.edu), Baylor
University and UT Southwestern; Jun-Han You, Shanghai Jiao Tong University.

> **Status: pre-publication.** The associated manuscript is in preparation for
> submission; the paper reference will be added on acceptance. The code and
> numerical results here are released under the licences below, so you are free
> to use and redistribute them under those terms. If you use them before the
> paper appears, please cite this repository via `CITATION.cff`.

## What is here

| Path | Contents |
|---|---|
| `scripts/` | All analysis code: SAPT campaigns, the confined-hydrogen solver, the range-weight budget, the transverse Hessian, the stage-4/5 sensitivity work, and the verification suite. |
| `results/**/*.json` | The numerical results the paper's claims are checked against, 1,000+ files. |
| `md/` | Molecular-dynamics build inputs (leap scripts, frcmod, mol2). |
| `setup/` | Environment setup for the QM stack. |

Two scripts are worth knowing about:

- `scripts/verify_document_consistency.py` — checks tying statements in the
  manuscript to named fields of named result files.
- `scripts/verify_figures.py` — checks tying each figure to its generator and
  its underlying data.

**Both need the manuscript sources and figures, which this repository does not
contain.** The manuscript is not published here: the paper itself is the
published artefact, and this repository is its code and numbers. The document
checks therefore report `SKIP` on a bare checkout and say plainly that nothing
was verified, rather than printing a passing-looking score. To run them, point
`PAULI_ROOT` at a tree that has the sources in `manuscript/` (see Paths below).

Everything that reads only `results/` runs from a bare checkout as-is, and
reproduces the committed numbers exactly.

## Sensitivity analyses: protonation model and the L754A hydrogen

`results/protonation_sensitivity/` holds two sensitivity analyses, each run with
the production code unchanged.

- **Model P.** The production model (model S) keeps every titratable residue in
  its standard state. Model P applies the PROPKA predictions (Glu349 and Glu752
  protonated, His248 doubly protonated, Lys526 and Lys741 neutral) and caps the
  five chain ends created by unresolved residues. All seven variants are
  simulated and analysed again. `comparison.json` sets the two models side by
  side.
- **The L754A hydrogen.** Each variant is analysed with the C11 hydrogen that
  faces the acceptor in its simulated pose. That is the pro-S hydrogen, which the
  enzyme abstracts, in six variants, and the pro-R hydrogen in L754A. Every
  L754A quantity is repeated with the pro-S hydrogen in both models.
  `proS/summary_proS.json` collects both hydrogens in both models;
  `proS/orientation.json` and `proS/umbrella_final_frames_orientation.json`
  record which hydrogen faces the acceptor.

Each analysis runs in a shadow root (`shadow_P`, `shadow_SpS`, `shadow_PpS`, and
`shadow_S` for the model-S validation): a tree laid out like this repository,
which the production scripts read through `PAULI_ROOT`. The driving scripts are
`scripts/psens_*.py` and `scripts/sapt_methane_wall.py`.
`psens_proS_summary.py` and `psens_scalar_spearman.py` run from a checkout; the
others need the primary data.

## Analysis plans

Three plans are published verbatim, each fixed in writing before the analysis it governs:

- `results/reactive_geometry/PREREGISTRATION.md`: the static test of the fragment-separation
  curvature. It is dated 2026-08-11, before any curvature at the clamped geometries was computed.
- `results/ensemble_fluctuation/PREREGISTRATION.md`: the fluctuation test, written after the static
  result and before any multi-configuration curvature existed. Its file is dated 2026-08-12.
- `results/protonation_sensitivity/DECLARATION.md`: the protonation-state sensitivity analysis
  (model P). It is dated 2026-11-24, before any model-P simulation existed.

They were not committed when they were written, because this repository admits files only by
explicit rule and none admitted them. They are added unchanged in release v1.2.2, so the commit date
does not time-stamp them. The plans use the names and numbering of the time; for example,
`k_exch^bio` is the fragment-separation curvature. Their SHA256 sums, the same as those of the
copies in the primary-data archives:

```
5fc725b4862444e6ed87511ebce6856fcd8e00a086c28fdbe42e3a356dc6f621  results/reactive_geometry/PREREGISTRATION.md
7277045eb8feef1be31a8e56291699e773f6141b323c89dff6078b7a9de19f0f  results/ensemble_fluctuation/PREREGISTRATION.md
06bbeb4f11552963eafd0b7b403662ea6368230417caf2f23c2593a3e59ffebb  results/protonation_sensitivity/DECLARATION.md
```

## Recomputation scripts

`results/audit_2026_11/` holds values recomputed by ten scripts, `scripts/audit_*.py` and
`scripts/stage5_resolution.py`. Each first reproduces the published value it revisits, then writes
one JSON file. `audit_gating_pmf.py` computes the potentials of mean force with the unbiased target
state, which `scripts/umbrella_pmf.py` also uses from release v1.2.1 on. In the primary-data archive,
each `pmf.dat` is written by that script; the files written by earlier versions are kept beside them
as `pmf_pre_v1.2.1.dat`, which `audit_gating_pmf.py` reads to document the difference.
`results/sapt_demo/sapt_exch_scan.csv` is the SAPT0 scan of the stacked water pair used as a
curvature benchmark.

## Paths

Scripts locate the repository from their own location, so a checkout works
anywhere. To point them at a different tree, set `PAULI_ROOT`:

    PAULI_ROOT=/path/to/tree python scripts/verify_document_consistency.py

That is how to run the manuscript checks if you have the manuscript sources
separately: put them in `manuscript/` under the tree `PAULI_ROOT` names, or name
another directory with `PAULI_MANUSCRIPT_DIR`.

The simulation and quantum-chemistry drivers additionally need interpreters and
external programs. Those are read from the environment, with this machine's
paths as fallbacks, so override whichever you need:

| Variable | What it points at |
|---|---|
| `PAULI_ROOT` | the repository tree |
| `PAULI_PYTHON` | Python for analysis (psi4, ASE, MDAnalysis, statsmodels) |
| `SLOMD_PYTHON` | Python for MD (AmberTools, OpenMM, parmed, pymbar) |
| `ORCA_DIR`, `OPENMPI_DIR`, `MULTIWFN_DIR` | external program installations |
| `PSI4_FSAPT` | Psi4's `share/psi4/fsapt`; defaults to the running interpreter's |

## What is deliberately not here

This repository is code and numbers only. Excluded, by category:

- **Manuscript sources and figures.** Held separately.
- **Large primary data** — MD trajectories, Amber topologies and restarts,
  quantum-chemistry inputs and outputs, and bead-frame arrays (about 8.6 GB
  uncompressed, in two archives: the production campaigns and the sensitivity
  analyses). Checksummed archives are prepared and available to referees on
  request; their Zenodo deposit is planned for acceptance. Regenerable ORCA
  `.gbw` and density intermediates, and Psi4 F-SAPT scratch files, are
  excluded from them.
- **Published literature.** Third-party copyright; consult the citations.
- **Third-party software and benchmark sets** (ORCA, i-pi, GMTKN55,
  ModSeminario_Py). Obtain these from their own distributors under their own
  licences.
- **Superseded runs.** Several campaigns were invalidated during the work and
  their numbers are withheld so they cannot be mistaken for current results.
  The scripts that produced them are kept, because the paper names these runs
  as superseded and the code is part of that record. Superseded: the 5-point /
  multiplicity-5 / charge +2 proton scans (`pcet_B34*`, `pcet_pilot`), and
  V750A results predating the restraint repair. The production proton scan is
  `results/pcet_reactant_v2` (15 points, charge +1, multiplicity 6).

## Reproducing

Two conda environments are used:

- `pauli` (Python 3.12): psi4, ASE, MDAnalysis, statsmodels, rdkit, prody,
  scikit-learn, pdb2pqr, xtb — analysis and energy decomposition.
- `slomd` (Python 3.13): AmberTools 24, OpenMM 8.5.2 (CUDA), parmed, mdtraj,
  pymbar, propka — molecular dynamics and PMF analysis.

Invoke the environment's interpreter directly, for example
`~/anaconda3/envs/pauli/bin/python scripts/verify_document_consistency.py`.

Analyses that read only the JSON files in `results/` run from this repository
alone. Anything that regenerates a trajectory or a wavefunction needs the
Zenodo deposit and the QM stack in `setup/`.

## Licence

Code is MIT (`LICENSE`); the numerical results under `results/` are CC BY 4.0
(`LICENSE-DATA`). Neither covers the excluded third-party material above.

## Citing

See `CITATION.cff`. The calculation snapshot for the article is release v1.2.1
(doi:10.5281/zenodo.24574256). The paper reference will be added on acceptance.
