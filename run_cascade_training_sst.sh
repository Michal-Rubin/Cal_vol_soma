#!/usr/bin/env bash
set -euo pipefail

module load cuda/12.1

# Run this file after logging into the ELSC login server:
#   ssh michal.rubin1@loginserver.elsc.huji.ac.il
#   cd /ems/elsc-labs/adam-y/Adam-Lab-Shared/Data/Michal_Rubin/code/cal_vol_soma
#   bash run_cascade_training_sst.sh
SHARED_DIR="/ems/elsc-labs/adam-y/Adam-Lab-Shared/Data/Michal_Rubin"

REPO_DIR="${SHARED_DIR}/code/cal_vol_soma"
CASCADE_REPO="${REPO_DIR}/_cascade_ref_repo"
NOTEBOOK="${REPO_DIR}/cascade_training_sst.ipynb"

CSV_PATH="${SHARED_DIR}/Dendrites/SST_Final.csv"

# Translate Windows paths stored inside the CSV/cluster tables to the Linux cluster mount.
PATH_MAP_FROM='Z:\Adam-Lab-Shared\Data\Michal_Rubin'
PATH_MAP_TO="${SHARED_DIR}"
export CASCADE_PATH_MAP_FROM="${PATH_MAP_FROM}"
export CASCADE_PATH_MAP_TO="${PATH_MAP_TO}"

BASE_OUT="${SHARED_DIR}/data_summery/2026/SST/cascade_training_sst/transfer_trained"
MODEL_OUT="${BASE_OUT}/models_leave_one_cell"
REPORT_OUT="${BASE_OUT}/reports_leave_one_cell"

CONDA_ENV="CascadeGPU"
export CASCADE_BATCH_SIZE="${CASCADE_BATCH_SIZE:-256}"
export CASCADE_USE_TRANSFER_LEARNING="${CASCADE_USE_TRANSFER_LEARNING:-1}"
export CASCADE_TRANSFER_TEMPLATE_MODEL="${CASCADE_TRANSFER_TEMPLATE_MODEL:-Interneurons_GC8+_30Hz_smoothing50ms_high_noise}"
export CASCADE_NR_OF_EPOCHS="${CASCADE_NR_OF_EPOCHS:-20}"
export CASCADE_HELDOUT_CELLS_PER_FOLD="${CASCADE_HELDOUT_CELLS_PER_FOLD:-3}"
export CASCADE_SST_ENABLE_CLUSTER_SPLITS="${CASCADE_SST_ENABLE_CLUSTER_SPLITS:-1}"
export CASCADE_SST_RUN_CLUSTER_VARIANTS="${CASCADE_SST_RUN_CLUSTER_VARIANTS:-1}"
export CASCADE_SST_CLUSTER_CSV="${CASCADE_SST_CLUSTER_CSV:-${SHARED_DIR}/data_summery/2026/SST/clustering/sst_cluster_calcium_features_by_cluster_values.csv}"

cd "${REPO_DIR}"

# Base variants are prepared first. The SST notebook then auto-adds matching
# cluster variants like f01_p8_cluster1 and f01_p8_cluster2 for training.
#VARIANTS="${CASCADE_VARIANTS_TO_RUN:-f01_p8,f02_p10,f03_p15,f04_p20,f05_p8_rw6s,f06_p8_rw15s}"
VARIANTS="${CASCADE_VARIANTS_TO_RUN:-f01_p8}"

bash scripts/submit_cascade_training_slurm.sh \
  --job-name cascade_training_sst \
  --partition gpu.q \
  --gpu 1 \
  --nodes 1 \
  --cpus-per-task 16 \
  --mem 128G \
  --time 6-00:00:00 \
  -- \
  --repo "${REPO_DIR}" \
  --notebook "${NOTEBOOK}" \
  --cascade-repo "${CASCADE_REPO}" \
  --csv "${CSV_PATH}" \
  --base-out "${BASE_OUT}" \
  --model-out "${MODEL_OUT}" \
  --report-out "${REPORT_OUT}" \
  --model-family GC8m_SST_30hz_smothing50ms \
  --run-name cascade_training_sst \
  --variants "${VARIANTS}" \
  --noise-levels "${CASCADE_NOISE_LEVELS:-2,6,10,19}" \
  --ensemble-size "${CASCADE_ENSEMBLE_SIZE:-5}" \
  --batch-size "${CASCADE_BATCH_SIZE}" \
  --epochs "${CASCADE_NR_OF_EPOCHS}" \
  --use-transfer-learning \
  --transfer-template-model "${CASCADE_TRANSFER_TEMPLATE_MODEL}" \
  --kernel CascadeGPU \
  --conda-env "${CONDA_ENV}"
