# Scale-Dependent Numerical Artifacts in Gaussian Causal Emergence: Riemannian Optimization Can Mimic Dynamical Transitions

## Reproducibility repository

This repository accompanies the research article:

> Felipe Mora. *Scale-Dependent Numerical Artifacts in Gaussian Causal Emergence: Riemannian Optimization Can Mimic Dynamical Transitions.*

**Author:** Felipe Mora  
**Affiliation:** Universidad Viña del Mar, Chile  
**Contact:** felipe.mora@uvm.cl  
**ORCID:** [0009-0001-1034-5948](https://orcid.org/0009-0001-1034-5948)

## Overview

This research investigates how fixed-step Riemannian optimization can distort Gaussian causal-emergence estimates when the natural scale of the optimization problem changes.

The repository preserves the original reproducibility materials and provides an extended numerical archive accompanying Revision 1 (R1).

The study examines analytical scaling laws, symmetric benchmarks, directed dynamical networks, empirical industry portfolio systems, and climate time series.

## Revision 1: Scientific extensions

The revised reproducibility package includes:

- Additional checks of the quadratic scaling of the objective, Riemannian gradient, and uniform pullback smoothness bound.
- Numerical experiments supporting the fourth-order bound on objective improvement under scalar contraction with a fixed step and iteration budget.
- Sensitivity analysis of absolute safeguards and stopping tolerances in Riemannian Barzilai–Borwein optimization.
- Comparisons between adaptive step-size configurations and their computational costs.
- Independent numerical bounds for a directed network, including the localization of a change in optimal projection dimension within a linearly stable coupling interval.
- Matched-iteration portfolio comparisons at 12 ridge regularization levels.
- Feasible-witness checks and dimension-exclusion tests.
- Calendar-aware climate analysis across six regularization levels, preprocessing sensitivity checks, and a nine-variable comparison excluding Niño 3.4.
- Four revised figures, numerical tables, fitted systems, projection witnesses, and verification scripts.

The supplementary archive provides 17 additional control tables and 36 stored feasible projection matrices.

## R1 reproducibility archive

Download [Supplement_CNSNS_R1_Final.zip](Supplement_CNSNS_R1_Final.zip).

The archive contains 127 files, including a SHA-256 integrity manifest, source code, numerical results, fitted matrices, and reproducibility documentation.

SHA-256 of the distributed ZIP:

```text
53462e36e321fda2b92c5d3c17e698b632af6b1a68dd507f2f11d1aaed19c2ab
```

## Reproducing the revised results

The revision checks were tested with Python 3.12.16.

On macOS or Linux, extract the supplementary archive and create an isolated Python environment:

```bash
unzip Supplement_CNSNS_R1_Final.zip -d r1-reproduction
cd r1-reproduction/supplement

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Verify the distributed results

```bash
python verify_all.py --reference-only
```

This command verifies file integrity, checks archived control tables, and independently evaluates the deposited projection witnesses.

### Full computational reproduction

```bash
python verify_all.py --full --jobs 4
```

The full workflow recomputes the principal numerical experiments, rebuilds the four figures, reoptimizes the stored portfolio systems, and regenerates the additional numerical controls.

The computations use the supplied inputs and can run offline once the required dependencies have been installed.

Further instructions and numerical tolerances are documented in `supplement/README.md` inside the archive.

## Repository structure

| Path | Description |
| --- | --- |
| `Supplement_CNSNS_R1_Final.zip` | Complete R1 numerical reproducibility archive |
| `code/` | Original estimator and optimization implementations |
| `experiments/` | Original benchmark scripts and numerical outputs |
| `evidence/` | Archived diagnostic tables and independent numerical checks |
| `data/` | Historical climate panel and portfolio data-retrieval tools |
| `formalization/` | Lean 4 formalization of selected mathematical results |
| `RELEASE_NOTES.md` | Version history |

The top-level directories preserve the original reproducibility workflow. The R1 archive provides the updated analysis associated with the revised manuscript.

## Data availability and provenance

The R1 reproducibility archive is identified by
[DOI: 10.5281/zenodo.25701575](https://doi.org/10.5281/zenodo.25701575).

The original replication package is permanently archived at:

[Zenodo — DOI 10.5281/zenodo.22825121](https://doi.org/10.5281/zenodo.22825121)

The original paired records and fitted matrices are documented in the following archived Git snapshot:

[Baseline commit 0b08e49](https://github.com/ShiroMorphy/search-budget-artifacts-clean/tree/0b08e49825c4dc41b54271e98c6bdc2e2772725a)

Raw daily industry portfolio returns from the Kenneth R. French Data Library are excluded from redistribution. The supplied retrieval script documents their source and historical checksum.

The financial experiments in the R1 archive use the distributed fitted systems. Climate data provenance, calendar alignment, and historical source limitations are documented within the supplementary archive.

## Interpretation and limitations

The reported portfolio witness ratios compare feasible objective values with reported estimates. They do not measure the exact relative error with respect to the unknown global optimum.

Agreement between numerical solvers does not establish global optimality. The network dimension tests use analytical inequalities evaluated on numerical inputs with documented tolerances.

The Lean 4 development formalizes the exact closure decomposition and a related Rayleigh–Ritz compression inequality. The quadratic scaling, pullback smoothness, and fixed-budget improvement bounds are established analytically in the manuscript.

## Citation

Please cite the relevant manuscript and the specific version of the reproducibility archive used in your research. Citation metadata are provided in `CITATION.cff`.

## License

Source code and Lean 4 formalization are distributed under the MIT License.

Figures and archived numerical outputs are copyright Felipe Mora. Third-party data retain their original terms and are not relicensed by this repository.

Manuscript submission materials and editorial correspondence are excluded from the public reproducibility archive.
