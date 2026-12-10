---
title: SparseLDV-QA
emoji: 📐
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
license: mit
short_description: Sparse vibrometry, sensor placement and FRF recovery
pinned: false
---

# SparseLDV-QA Interactive Explorer v0.1

Browser-based companion to [SparseLDV-QA](https://github.com/bkullukcu/SparseLDV-QA), software authors Berkay Kullukcu and Dina Hannebauer. Uses the deterministic synthetic example in `examples/make_readme_figures.py` (main README identifies v0.8.3). No experimental data or pretrained models are included.

The 6×6 grid, four training scans, held-out scan, 350 frequencies, greedy log-det order (ridge 0.05), and Gaussian symmetric 5-neighbor graph are derived from that example. The graph and training-only selection order are precomputed; complex reconstruction and withheld-point metrics are calculated in the browser. The browser port uses unit observation weights. The geometric maximin layout is an additional illustrative baseline with deterministic start at point 1. Zero-fill and training-mean comparisons use the same omitted positions. Parameter adjustment on this known synthetic test case is exploratory, not independent hyperparameter validation.

Software citation: [CITATION.cff](https://github.com/bkullukcu/SparseLDV-QA/blob/main/CITATION.cff). Archived v0.8.2: [Zenodo](https://doi.org/10.5281/zenodo.23661585). That DOI does not identify this Space or v0.8.3.

No network calls, dependencies or uploads are needed. Open `index.html` alongside `data.js`. MIT license; original rights of third-party material remain unchanged.

## Maintenance
The Space payload is maintained in the linked GitHub repository under `huggingface/space/`. Changes are synchronized from the current `main` branch after successful CI. The Space contains only the explicitly documented synthetic demonstration assets.
