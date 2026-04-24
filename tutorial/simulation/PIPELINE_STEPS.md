Minimal Panel Workflow

This file maps the retained scripts to the main dissertation workflow.

Step 0. Overall simulation
- `simulation_code.py`
- `run_25pairs_simulation.sh`
- Purpose: generate the simulated ligand-receptor interaction outputs used by later panels.

Step 1. Panel 1 / simulation validation
- `run_auroc_validation.py`
- Purpose: connect simulated ligand signals to SpatialDM scoring and AUROC-based validation.

Step 2. Panel 2 / classification
- `run_condition_multiclass_score_only.py`
- Purpose: perform the main interaction-state classification analysis.

Step 3. Panel 3 / exploratory feature analysis
- `run_13feature_followup_analysis.py`
- Purpose: derive and summarize the exploratory feature panel used for downstream prioritization.

Step 4. Panel 4 / ROI1 analysis
- `p7_roi_seed_prep/convert_roi_h5ad_to_sim_input.py`
- `run_condition_auroc_nested_bootstraps.py`
- Purpose: convert ROI1 `.h5ad` input and run the main nested-bootstrap ROI analysis.

Step 5. Panel 5 / ROI2 cross-validation
- `roi2_seed_prep/run_roi_prioritized_simulation_py36.py`
- Purpose: rerun the prioritized simulation workflow in ROI2 for internal cross-validation.

Not included
- bulky outputs
- panel figure assembly scripts
- manuscript export helpers
- old archives and intermediate debug folders
