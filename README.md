<p align="center"><img src="docs/assets/hero.gif" width="100%" alt="Error-Correcting Forecast Redundancy: research method schematic and key findings"></p>

# Error-Correcting Forecast Redundancy

**Optimal stream selection and robust reconciliation**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/) · [Method](#mathematical-framework) · [Reproduction](#reproduction) · [Results](#results) · [Citation](#citation)

## Overview

Choose additional aggregation streams to maximize minimum-support distance in a fixed binary forecast matrix. Separate exact noiseless recovery guarantees from empirical robustness to simulated faults in noisy forecasts.

## Key findings

| Quantity | Result |
|---|---|
| Designs enumerated | **262,144** |
| Minimum streams for d=6 | **21** |
| Noiseless erasures | **5** |

## Mathematical framework

For a matrix S, d(S)=min over nonzero z of support size of Sz. Finite-field rank bounds and real integer witnesses certify the optimal distance for every budget in the candidate family. Unique recovery under arbitrary sparse errors and erasures holds when 2t+e<d. Huber reconciliation is evaluated separately.

## Results

- [exact_exhaustive_frontier.csv](results/exact_exhaustive_frontier.csv)
- [paired_uncertainty.csv](results/paired_uncertainty.csv)
- [optimized_21_matrix.csv](results/optimized_21_matrix.csv)

[Research figure](figures/exact_frontier.png) · [Complete result tables](results/)

## Additional result summaries

- [Forecast paired uncertainty](results/forecast_paired_uncertainty.csv)
- [Forecast severe estimator summary](results/forecast_severe_estimator_summary.csv)

Regenerate these summaries from the included result tables by running summarize_results.py.

## Data and environment

[UCI Bike Sharing](https://doi.org/10.24432/C5W894) and [UCI Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54). Source archives are acquired by the scripts; see result metadata for checksums and chronological splits.

Use Python 3.11 and the supplied dependency file. The source-data instructions are also in [data/README.md](data/README.md).

## Reproduction

From the repository root:

```bash
python -m pip install -r requirements.txt
python verify_snapshot.py
python run.py
python verify_distance.py
python household.py
python matched_failures.py
python design_frontier.py
python full_frontier.py
python exact_frontier.py
python optimized_forecasts.py
python paired_uncertainty.py
python make_figures.py
```

The checksum verifier checks the distributed snapshot before experiments modify output files. Full experiments can require dataset downloads and substantial computation. See [the detailed protocol](docs/reproduction.md).

## Repository structure

- Research scripts: Python files in the repository root
- results/: machine-readable numerical results and provenance
- figures/: research visualizations
- docs/: reproduction instructions and bibliographic metadata
- data/: source acquisition instructions; raw datasets excluded


## Limitations

The 21-stream optimum is restricted to the specified 18-candidate family. The exact recovery condition assumes noiseless coherent observations, not Huber performance. Faults are simulated; 24 streams often outperform 21 in noisy contaminated scenarios.

## Authors

**Associated manuscript:** Error-Correcting Forecast Redundancy: Optimal Stream Selection and Robust Hierarchical Reconciliation (prepared for MCT4SD Cape Town).

1. **Sunilgar Gusai** — corresponding author
2. **Vivek Gondalia**
3. **Mahadityasinh Sarvaiya**
4. **Tejas Chauhan**
5. **Hardik Chavda**
6. **Tirth Bhadesiya**

Affiliations: Faculty of Computer Applications, Marwadi University, Rajkot, India; Mahadityasinh Sarvaiya — Department of Mathematics, Marwadi University, Rajkot, India.

## Citation

Cite the repository and exact commit used. [CITATION.cff](CITATION.cff) records the research companion citation and author order. Bibliographic sources are listed in [references.json](docs/references.json).

## Contact

Sunilgar Gusai — Marwadi University, Rajkot, India. Research correspondence: dr.sunilgargusai@gmail.com.

## Access and reuse

The original datasets remain subject to their respective terms. No license to redistribute third-party data is granted by this repository.
