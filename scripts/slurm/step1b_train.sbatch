#!/usr/bin/env bash
#SBATCH --job-name=step1b-train
#SBATCH --partition=qGPU24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1b/slurm_logs/%x_%A_%a.out
#SBATCH --error=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1b/slurm_logs/%x_%A_%a.err

set -euo pipefail

DEFAULT_PROJECT_DIR="${SLURM_SUBMIT_DIR:-/home/user/j/jhong36/project/ordinal-cqr}"
if [[ -z "${PROJECT_DIR:-}" || ! -d "${PROJECT_DIR}" ]]; then
  PROJECT_DIR="${DEFAULT_PROJECT_DIR}"
fi
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_DIR}/configs/qr/QR_step1b_eval.yaml}"
STEP1B_OUTPUT_ROOT="${STEP1B_OUTPUT_ROOT:-/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1b}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/j/jhong36/miniforge3/envs/ocqr/bin/python}"

mkdir -p "${STEP1B_OUTPUT_ROOT}/slurm_logs"
cd "${PROJECT_DIR}"

DATASETS=("retinamnist" "utkface")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
DATASET="${DATASETS[$((TASK_ID / 5))]}"
SEED="$((TASK_ID % 5))"

PYTHONPATH=src "${PYTHON_BIN}" scripts/experiments/step1b_eval.py train \
  --config "${CONFIG_PATH}" \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --output-root "${STEP1B_OUTPUT_ROOT}" "$@"
