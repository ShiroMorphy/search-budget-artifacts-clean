## v1.1.0 — Revision 1 reproducibility update

This version extends the reproducibility package for the manuscript
*Scale-Dependent Numerical Artifacts in Gaussian Causal Emergence:
Riemannian Optimization Can Mimic Dynamical Transitions*.

### Mathematical and scientific extensions

- Additional numerical checks supporting the uniform quadratic scaling of
  the objective, Riemannian gradient, and pullback smoothness bound.
- Experiments supporting the fourth-order bound on objective improvement
  under scalar contraction with a fixed step and iteration budget.
- Improved distinction between first-order stationarity, objective
  attainment, and global optimization accuracy.
- Clarification of the scope of the Lean 4 formalization.

### Optimization and network experiments

- Sensitivity tests for absolute safeguards and stopping tolerances in
  Riemannian Barzilai–Borwein optimization.
- Matched comparisons of adaptive step-size configurations and
  computational costs.
- Independent numerical bounds for directed-network experiments.
- Localization of a change in optimal projection dimension while the
  reference network remains linearly stable.

### Empirical validation

- Matched-iteration dimension-exclusion tests covering 18 industry
  portfolio windows at the highlighted ridge setting.
- Explicit separation of the approximately 103.3-fold and 103.4-fold
  feasible-witness ratios associated with different search protocols.
- Calendar-aware climate analysis across six regularization levels.
- Additional preprocessing and climate-data provenance checks, including
  a nine-variable analysis excluding Niño 3.4.

### Reproducibility materials

Added `Supplement_CNSNS_R1_Final.zip`, containing:

- 127 files, including scripts and a SHA-256 integrity manifest;
- 17 additional numerical control tables;
- 36 stored feasible projection matrices;
- numerical checks of 440 objective, derivative, and bound cases;
- four revised reproducible figures;
- archived fitted systems and independent verification programs.

The supplementary workflow supports offline verification and
computational reproduction using the supplied fitted inputs after
installation of the required dependencies.

The original reproducibility materials remain available for historical
comparison. The baseline archive is preserved at
[DOI 10.5281/zenodo.22825121](https://doi.org/10.5281/zenodo.22825121).

### Metadata and licensing

- Updated the repository title and citation metadata.
- Updated the author affiliation to Universidad Viña del Mar, Chile.
- Updated the corresponding contact to felipe.mora@uvm.cl.
- Retained the original authorship, ORCID, and historical references.
- Preserved the MIT license for code and formalization.
- Retained copyright for figures and archived numerical outputs and
  the original terms applicable to third-party data.

Manuscript submission materials and editorial correspondence remain
excluded from the public reproducibility repository.

---
## v1.0.0 (clean final submission release, 2026-09-16)

This clean v1.0.0 release aligns the public reproducibility record with the
final manuscript and cover letter.

- identifies the Gaussian continuous-causal-emergence setting explicitly;
- records the coupled-network result: a fixed search budget can produce an
  apparent threshold that is not robust to adaptive step sizing;
- keeps the numerical code, data-retrieval workflow, figures, archived outputs,
  and formalization unchanged;
- excludes manuscript and journal-submission materials from the code repository.

Earlier pre-submission release snapshots were removed from the public release
surface; the underlying Git history remains available for traceability.

## Historical pre-submission snapshot formerly labeled v1.0.1

This traceable editorial-metadata release aligns the public reproducibility
record with the revised submission title and positioning:

- updated the package title and citation metadata to identify the Gaussian
  continuous-causal-emergence setting explicitly;
- recorded that the manuscript foregrounds the coupled-network result: a
  fixed search budget can create an apparent threshold that is not robust to
  adaptive step sizing;
- made no changes to numerical code, data-retrieval workflow, archived
  outputs, figures, or formalization relative to v1.0.0.

The prior v1.0.0 release remains immutable and citable.

## Historical pre-submission snapshot formerly labeled v1.0.0

This release replaces the earlier `v1.0.0` snapshot while preserving a fully
traceable Git history: the earlier snapshot remains the direct parent of this
release commit. The replacement aligns the public reproducibility package with
the final submission package.

Changes in this revision:

- regenerated all four publication figures with the final, legible layout and
  unambiguous `\hat q` labels;
- archived the per-window empirical witness table used to summarize the
  18-window feasible-witness diagnostic;
- archived the corresponding feasible projections and covariance inputs;
- replaced the diagnostic runner so that a clean rerun regenerates the
  per-window table, aggregate Figure 2 input, and witness archive together.

The manuscript, cover letter, and journal highlights are intentionally absent
from this repository because they are submission materials rather than
reproducibility dependencies.
