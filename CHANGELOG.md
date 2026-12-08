# Changelog

## Unreleased — graph observability and numerical diagnostics

- Reject graph components without a positive observation, remove the fixed diagonal shift, and share the solve between both graph APIs.
- Optional component coverage in `select_points`; explicitly reject non-combinatorial custom Laplacians and warn on poor conditioning.
- Behaviour changes affect graph baseline results; existing published benchmark values are not reinterpreted.

## 0.8.3

- Fix synthetic holdout leakage and plot magnitude and phase at an eligible omitted point on a fixed asymmetric grid.
- Add completed-field and absolute-error metrics and same-layout null predictions.
- Reject non-finite graph, selector and alternative reconstruction parameters.
- Retain real-data numerical operator defaults.

### README figures and documentation

- Two README figures generated from deterministic two-resonance FRFs, including training-only spatial selection and held-out complex reconstruction.
- Added a standalone figure regeneration script, a short FAQ and figure validation tests.
- Sensor selection and reconstruction methods unchanged.


## 0.8.2 — release candidate

- Standardized CSV and NumPy input conversion with explicit schemas.
- Added validation of input units, identifiers and output provenance.
- Prepared a standalone repository with installation examples and tests.

Earlier development revisions were maintained privately; this is the first proposed GitHub release.
