# Predicting Customer Churn in Telecommunications

This is the enhanced analysis. The course PDF report remains to be written.
Use the native results under `outputs/native/` consistently.

Research question: **To what extent can customer demographics, subscription
characteristics, and subscribed services predict customer churn, and which factors
are most strongly associated with churn?** Subscriptions are recorded; actual usage
intensity is not. This is a retrospective classification benchmark, not a validated
future-time forecast or an estimate of causal retention effects.

## Open the KNIME work

Import these archives into a new local KNIME workspace:

- `knime/Telco-Churn-Core.knwf`: the focused main analysis, both native models,
  evaluation, native logistic interpretation and native forest permutation tests.
- `knime/Telco-Training-Diagnostics.knwf`: five-fold, training-only feature-group,
  missing-value and parameter comparisons. This companion keeps the main flow readable.

Open each workflow and execute all nodes. No Python integration or custom builder
extension is required to run the bundled workflows. The original dataset, fixed
customer membership and required auxiliary inputs are embedded. Native exports
are written to the imported workflow's `results/` folder. Verified copies are
already available in `outputs/native/core/` and `outputs/native/diagnostics/`.
Both exported archives were loaded in a separate fresh workspace, reset and executed.
See `outputs/validation/` for the numerical checks.

The model-scoring and interpretation probabilities/AUCs are produced by native KNIME
nodes. A deterministic Python helper creates the auxiliary permutation input table;
it fits no model, supplies no predictions and selects no features. Its source,
input data and fingerprints are included.

## Report evidence

`outputs/report_assets/` contains:

- `figures/`: eleven native-result/topology figures, PNG and SVG.
- CSV tables for feature/missing sensitivity, test metrics, uncertainty, calibration,
  outreach capacity, and hypothetical business benefit/cost scenarios.
- `policy_choice.json`: development-stage pilot candidate chosen from training OOF
  results under the declared 10% contact capacity, not from test results.

The primary native models use the same frozen 19-predictor benchmark. The sensitivity
study explains the retention decision and identifies a simpler future candidate.
The existing test was already examined; no extension is described as a new untouched
confirmation. Costs, margin and treatment benefit are assumptions, not measured savings.

## Reproduce checks and figures

KNIME was tested as Analytics Platform 5.12.0 on macOS arm64. Python reference/checks
use Python 3.12 and the packages pinned in `uv.lock`. From this folder:

```sh
uv sync --locked
uv run --locked python -m unittest discover -v
uv run --locked python -m src.audit_project
uv run --locked --with-requirements requirements-reporting.txt python -m src.report_analysis
uv run --locked --with-requirements requirements-reporting.txt python -m src.make_figures_extra
uv run --locked python -m src.write_evidence_notes
```

With the existing Nix environment, use `nix develop` and `just sync`.
Run `just` for the available audit, test, viewer, report and packaging commands.

The figure commands are postprocessing of native exports; they fit no models.
All paths are resolved within this project. Plotting dependencies are pinned separately
in `requirements-reporting.txt` so the modelling environment is not silently changed.

To repeat the fixed Python reference, choose a **new, unused** output directory:

```sh
uv run --locked python -m src.reproduce_reference --output outputs/reproduction
```

The delivered Python reference is in `outputs/python_reference/`, clearly separated
from the authoritative KNIME results. It contains saved fitted pipelines, the exact
executed model source archive, input/settings hashes and a numerical-environment record.
Existing frozen outputs are protected against accidental overwrites. Source data are
preserved unchanged. Native and Python implementations have distinct solvers/penalties
and random-number generators; matching numeric settings do not imply identical fits.

## Package and finish the submission

```sh
uv run --locked python -m src.package_project
```

This creates the complete analysis ZIP with dataset, native workflows, code, verified
exports and evidence figures. It excludes intermediate authoring folders and caches.
The archive is `telco-analysis.zip` in the repository root; `just package custom.zip`
chooses another filename. Existing ZIP archives and local environments are excluded.
It is not the course submission until your PDF report is added. Include group names
and student IDs in that report and complete the required Blackboard submission.
No material has been submitted or sent to the professor by these scripts.

The earlier Python results remain unchanged under `outputs/modelling/` for historical
traceability. They are not the current KNIME evidence or the new Python reference.

Source: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d).
The included CSV exactly matches that source.
