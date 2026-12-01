# Running the native KNIME analysis

Import `Telco-Churn-Core.knwf` and `Telco-Training-Diagnostics.knwf` into a local KNIME workspace using the workflow import command. Tested with Analytics Platform 5.12.0 on macOS arm64. Open a workflow, reset if desired, and execute all nodes. The core contains the main analysis; the larger companion contains training-only diagnostics. Open the named metanodes to inspect individual steps.

The archives embed the original data, fixed membership and auxiliary tables. They use workflow-relative paths. New exports appear in the imported workflow's `results` folder. Verified delivered exports are also in `../outputs/native/`. No Python integration or custom authoring extension is required for execution.

The core includes native model fitting, predictions, evaluation, logistic coefficient contrasts and forest permutation scoring. The deterministic permutation input was generated offline by `legacy/src/prepare_native_inputs.py`; it fits no model and supplies no prediction. Required auxiliary inputs are embedded in the workflow archive. Regeneration and audit scripts are retained in `legacy/`; generated tables and native exports are intentionally not duplicated in the repository. The forest predictor and AUC calculation are native KNIME nodes.

Use the native results for the report. The Python reference is a distinct implementation and should not be silently substituted. Numerical checks are in `../outputs/validation/`.
