# HSDI Experimental Scripts & Reproduction Artifacts

Code, supplementary scripts, environment specifications, and ablation manifest for our *Journal of Systems and Software* (JSS) manuscript.

## Directory Structure

- `src/`: Core HSDI scripts (`check_hsdi_inputs.py`, `innovation_hsdi_router_v5_multiobjective.py`, `innovation_hsdi_router_v3_crossfit.py`, `innovation_hsdi_sprc_single.py`, `innovation_hsdi_sprc_paired.py`, `innovation_hsdi_threshold_probe.py`).
- `supplement/`: Supplementary experiment scripts (`run_adaptive_stress_test.py`, `run_anomaly_baselines.py`, `run_unsupervised_calibration.py`) and `protocol.json`.
- `env/`: Conda environment file (`hagde_original.yml`).
- `requirements.txt`: Python dependencies.
- `ablation_manifest_portable.csv`: Ablation experiment manifest.

## Usage

1. Create the environment from `env/hagde_original.yml` or install packages from `requirements.txt`.
2. Update dataset paths in scripts or arguments to match your environment before running.
3. Large raw datasets, checkpoints, and logs are excluded from this repository.