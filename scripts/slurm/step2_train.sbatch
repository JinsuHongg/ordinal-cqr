#!/usr/bin/env bash
#SBATCH --job-name=step2-train
#SBATCH --partition=qGPU24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --array=0-19
#SBATCH --output=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step2_pretrained/slurm_logs/%x_%A_%a.out
#SBATCH --error=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step2_pretrained/slurm_logs/%x_%A_%a.err

set -euo pipefail

DEFAULT_PROJECT_DIR="${SLURM_SUBMIT_DIR:-/home/user/j/jhong36/project/ordinal-cqr}"
if [[ -z "${PROJECT_DIR:-}" || ! -d "${PROJECT_DIR}" ]]; then
  PROJECT_DIR="${DEFAULT_PROJECT_DIR}"
fi
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_DIR}/configs/qr/QR_step2_pretrained.yaml}"
STEP2_OUTPUT_ROOT="${STEP2_OUTPUT_ROOT:-/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step2_pretrained}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/j/jhong36/miniforge3/envs/ocqr/bin/python}"

mkdir -p "${STEP2_OUTPUT_ROOT}/slurm_logs"
cd "${PROJECT_DIR}"

FAMILIES=("cls" "mqr")
DATASETS=("retinamnist" "utkface")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
FAMILY="${FAMILIES[$((TASK_ID / 10))]}"
REM="$((TASK_ID % 10))"
DATASET="${DATASETS[$((REM / 5))]}"
SEED="$((REM % 5))"

PYTHONPATH=src "${PYTHON_BIN}" scripts/experiments/step2_pretrained_eval.py train \
  --config "${CONFIG_PATH}" \
  --family "${FAMILY}" \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --output-root "${STEP2_OUTPUT_ROOT}" "$@"
