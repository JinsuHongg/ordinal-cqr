#!/usr/bin/env bash
#SBATCH --job-name=step1a-extract
#SBATCH --partition=qDEV
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --array=0-9
#SBATCH --output=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1a/slurm_logs/%x_%A_%a.out
#SBATCH --error=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1a/slurm_logs/%x_%A_%a.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/user/j/jhong36/project/ordinal-cqr}"
PROJ_FILES_DIR="${PROJ_FILES_DIR:-/home/user/j/jhong36/proj_files/ordinal-cqr}"
DATA_BASE="${DATA_BASE:-/scratch/users/jhong36/data}"
STEP1A_OUTPUT_ROOT="${STEP1A_OUTPUT_ROOT:-/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1a}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/j/jhong36/miniforge3/envs/ocqr/bin/python}"

mkdir -p "${STEP1A_OUTPUT_ROOT}/slurm_logs"
cd "${PROJECT_DIR}"

DATASETS=("retinamnist" "utkface")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
DATASET="${DATASETS[$((TASK_ID / 5))]}"
SEED="$((TASK_ID % 5))"

if [[ "${DATASET}" == "retinamnist" ]]; then
  DATA_DIR="${DATA_BASE}/retinamnist"
else
  DATA_DIR="${DATA_BASE}/utkface/extracted/UTKFace"
fi

MANIFEST_PATH="${PROJ_FILES_DIR}/data/manifests/conference_v0_3/${DATASET}/manifest.jsonl"
CKPT_PATH="${PROJ_FILES_DIR}/outputs/conference_v0_3/${DATASET}/lac/seed_${SEED}/checkpoint.pt"

PYTHONPATH=src "${PYTHON_BIN}" scripts/experiments/step1a_eval.py extract \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --data-dir "${DATA_DIR}" \
  --manifest-path "${MANIFEST_PATH}" \
  --checkpoint-path "${CKPT_PATH}" \
  --output-root "${STEP1A_OUTPUT_ROOT}" \
  --batch-size 128 \
  --num-workers 4 \
  --device auto
