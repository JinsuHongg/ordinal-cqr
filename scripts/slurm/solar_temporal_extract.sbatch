#!/usr/bin/env bash
#SBATCH --job-name=solar-extract
#SBATCH --partition=qGPU24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-14
#SBATCH --output=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/solar_temporal/slurm_logs/%x_%A_%a.out
#SBATCH --error=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/solar_temporal/slurm_logs/%x_%A_%a.err

set -euo pipefail

DEFAULT_PROJECT_DIR="${SLURM_SUBMIT_DIR:-/home/user/j/jhong36/project/ordinal-cqr}"
if [[ -z "${PROJECT_DIR:-}" || ! -d "${PROJECT_DIR}" ]]; then
  PROJECT_DIR="${DEFAULT_PROJECT_DIR}"
fi
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_DIR}/configs/qr/QR_solar_temporal.yaml}"
SOLAR_TEMPORAL_OUTPUT_ROOT="${SOLAR_TEMPORAL_OUTPUT_ROOT:-/scratch/users/jhong36/results/ordinal-cqr/journal_v1/solar_temporal}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/j/jhong36/miniforge3/envs/ocqr/bin/python}"

mkdir -p "${SOLAR_TEMPORAL_OUTPUT_ROOT}/slurm_logs"
cd "${PROJECT_DIR}"

FAMILIES=("cls" "copoc" "qr")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
FAMILY="${FAMILIES[$((TASK_ID / 5))]}"
SEED="$((TASK_ID % 5))"

PYTHONPATH=src "${PYTHON_BIN}" scripts/experiments/solar_temporal_eval.py extract \
  --config "${CONFIG_PATH}" \
  --family "${FAMILY}" \
  --seed "${SEED}" \
  --output-root "${SOLAR_TEMPORAL_OUTPUT_ROOT}" "$@"
