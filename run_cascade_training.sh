#!/usr/bin/env bash
set -euo pipefail
module load cuda/12.1


# Run this file AFTER logging into the ELSC login server:
#   ssh michal.rubin1@loginserver.elsc.huji.ac.il
#   cd /path/to/cal_vol_soma
#   bash run_cascade_training.sh
SHARED_DIR="/ems/elsc-labs/adam-y/Adam-Lab-Shared/Data/Michal_Rubin"

REPO_DIR="${SHARED_DIR}/code/cal_vol_soma"
CASCADE_REPO="${REPO_DIR}/_cascade_ref_repo"

CSV_PATH="${SHARED_DIR}/Dendrites/PyrLowFR.csv"

# Translate Windows paths stored inside the CSV to the Linux cluster mount.
PATH_MAP_FROM='Z:\Adam-Lab-Shared\Data\Michal_Rubin'
PATH_MAP_TO="${SHARED_DIR}"
export CASCADE_PATH_MAP_FROM="${PATH_MAP_FROM}"
export CASCADE_PATH_MAP_TO="${PATH_MAP_TO}"

BASE_OUT="${SHARED_DIR}/data_summery/2026/Pyr/cascade_training_cluster/transfer_trained"
MODEL_OUT="${BASE_OUT}/models_leave_one_cell"
REPORT_OUT="${BASE_OUT}/reports_leave_one_cell"

CONDA_ENV="CascadeGPU"
export CASCADE_BATCH_SIZE="${CASCADE_BATCH_SIZE:-256}"
export CASCADE_USE_TRANSFER_LEARNING="${CASCADE_USE_TRANSFER_LEARNING:-1}"
export CASCADE_TRANSFER_TEMPLATE_MODEL="${CASCADE_TRANSFER_TEMPLATE_MODEL:-GC8_EXC_30Hz_smoothing25ms_high_noise}"
export CASCADE_NR_OF_EPOCHS="${CASCADE_NR_OF_EPOCHS:-20}"
export CASCADE_NOISE_LEVELS="${CASCADE_NOISE_LEVELS:-2,6,10,19}"
export CASCADE_RETRAIN_MODELS_BEFORE="${CASCADE_RETRAIN_MODELS_BEFORE:-2026-06-07}"
export CASCADE_FORCE_REWRITE_MATS="${CASCADE_FORCE_REWRITE_MATS:-1}"
export CASCADE_FORCE_REWRITE_SPLITS="${CASCADE_FORCE_REWRITE_SPLITS:-1}"
cd "${REPO_DIR}"
# First test only one variant. After it works, change this to all variants:
# VARIANTS="f01_p8,f02_p10,f03_p15,f04_p20,f05_p8_rw6s,f06_p8_rw15s"
VARIANTS="f01_p8"

bash scripts/submit_cascade_training_slurm.sh \
  --job-name cascade_training_pyr \
  --partition gpu.q \
  --gpu 1 \
  --nodes 1 \
  --cpus-per-task 16 \
  --mem 128G \
  --time 6-00:00:00 \
  -- \
  --repo "${REPO_DIR}" \
  --notebook "${REPO_DIR}/cascade_training_local.ipynb" \
  --cascade-repo "${CASCADE_REPO}" \
  --csv "${CSV_PATH}" \
  --base-out "${BASE_OUT}" \
  --model-out "${MODEL_OUT}" \
  --report-out "${REPORT_OUT}" \
  --model-family GC8m_EX_30hz_smothing50ms_CA1 \
  --run-name cascade_training_local \
  --variants "${VARIANTS}" \
  --noise-levels "${CASCADE_NOISE_LEVELS}" \
  --ensemble-size 5 \
  --batch-size "${CASCADE_BATCH_SIZE}" \
  --epochs "${CASCADE_NR_OF_EPOCHS}" \
  --use-transfer-learning \
  --transfer-template-model "${CASCADE_TRANSFER_TEMPLATE_MODEL}" \
  --kernel CascadeGPU \
  --conda-env "${CONDA_ENV}"
