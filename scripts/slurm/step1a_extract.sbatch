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

DEFAULT_PROJECT_DIR="${SLURM_SUBMIT_DIR:-/home/user/j/jhong36/project/ordinal-cqr}"
if [[ -z "${PROJECT_DIR:-}" || ! -d "${PROJECT_DIR}" ]]; then
  PROJECT_DIR="${DEFAULT_PROJECT_DIR}"
fi
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_DIR}/configs/cls/CLS_step1a_eval.yaml}"
STEP1A_OUTPUT_ROOT="${STEP1A_OUTPUT_ROOT:-/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1a}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/j/jhong36/miniforge3/envs/ocqr/bin/python}"

mkdir -p "${STEP1A_OUTPUT_ROOT}/slurm_logs"
cd "${PROJECT_DIR}"

DATASETS=("retinamnist" "utkface")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
DATASET="${DATASETS[$((TASK_ID / 5))]}"
SEED="$((TASK_ID % 5))"

PYTHONPATH=src "${PYTHON_BIN}" scripts/experiments/step1a_eval.py extract \
  --config "${CONFIG_PATH}" \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --output-root "${STEP1A_OUTPUT_ROOT}" "$@"
