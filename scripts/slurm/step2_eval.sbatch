#!/usr/bin/env bash
#SBATCH --job-name=step2-eval
#SBATCH --partition=qCPU24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step2_pretrained/slurm_logs/%x_%j.out
#SBATCH --error=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step2_pretrained/slurm_logs/%x_%j.err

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

PYTHONPATH=src "${PYTHON_BIN}" scripts/experiments/step2_pretrained_eval.py evaluate \
  --config "${CONFIG_PATH}" \
  --output-root "${STEP2_OUTPUT_ROOT}" "$@"
