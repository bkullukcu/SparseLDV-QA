# Changelog

## Unreleased — reject unobserved graph components

- `reconstruct` and `graph_operator` now raise `ValueError` when the k-nearest-neighbour graph
  has a connected component without any observed point (new helper
  `require_observed_component`). Previously, such points were silently reconstructed as
  zero vibration by the 1e-10 diagonal shift.
- Behaviour change: inputs that used to return near-zero predictions for unobserved
  components now fail explicitly.

## Unreleased — README figures and documentation

- Two README figures generated from deterministic two-resonance FRFs, including training-only spatial selection and held-out complex reconstruction.
- Added a standalone figure regeneration script, a short FAQ and figure validation tests.
- Sensor selection and reconstruction methods unchanged.


## 0.8.2 — release candidate

- Standardized CSV and NumPy input conversion with explicit schemas.
- Added validation of input units, identifiers and output provenance.
- Prepared a standalone repository with installation examples and tests.

Earlier development revisions were maintained privately; this is the first proposed GitHub release.
