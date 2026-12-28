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
