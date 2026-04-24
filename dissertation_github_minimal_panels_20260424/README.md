Dissertation Minimal Panel Scripts

This is a lightweight GitHub version of the dissertation code. It keeps only the core scripts needed to run the main simulation workflow and the primary analysis entry point for each dissertation panel.

Included
- `tutorial/simulation/simulation_code.py`: core simulation engine
- `tutorial/simulation/run_25pairs_simulation.sh`: batch simulation launcher
- `tutorial/simulation/run_auroc_validation.py`: main simulation-to-AUROC validation workflow
- `tutorial/simulation/run_condition_multiclass_score_only.py`: main classification script
- `tutorial/simulation/run_13feature_followup_analysis.py`: Panel 3 exploratory feature analysis
- `tutorial/simulation/run_condition_auroc_nested_bootstraps.py`: ROI1 nested bootstrap analysis
- `tutorial/simulation/p7_roi_seed_prep/convert_roi_h5ad_to_sim_input.py`: convert ROI `.h5ad` to simulation input format
- `tutorial/simulation/roi2_seed_prep/run_roi_prioritized_simulation_py36.py`: ROI2 prioritized simulation runner

Notes
- This is intentionally not the full project archive.
- Large outputs, figure-building utilities, notebooks, and manuscript helper files were removed.
- Some scripts depend on external packages such as `spatialdm`, `svca`, `anndata`, and the original data inputs.

Start here
- Read `tutorial/simulation/PIPELINE_STEPS.md` for the panel-by-panel mapping.
