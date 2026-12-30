#!/bin/bash
set -euo pipefail

PARAMS_PATH="$1"
PYTHON_BIN="/ems/elsc-labs/adam-y/michal.rubin1/anaconda3/envs/caiman/bin/python"
WORKER="/ems/elsc-labs/adam-y/Adam-Lab-Shared/Data/Michal_Rubin/code/cal_vol_soma/pca_ica_worker.py"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
"$PYTHON_BIN" "$WORKER" "$PARAMS_PATH"
