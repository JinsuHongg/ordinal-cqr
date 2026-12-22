#!/usr/bin/env bash
#SBATCH --job-name=step1a-calibrate
#SBATCH --partition=qCPU24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1a/slurm_logs/%x_%j.out
#SBATCH --error=/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1a/slurm_logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/user/j/jhong36/project/ordinal-cqr}"
STEP1A_OUTPUT_ROOT="${STEP1A_OUTPUT_ROOT:-/scratch/users/jhong36/results/ordinal-cqr/journal_v1/step1a}"
PYTHON_BIN="${PYTHON_BIN:-/home/user/j/jhong36/miniforge3/envs/ocqr/bin/python}"

mkdir -p "${STEP1A_OUTPUT_ROOT}/slurm_logs"
cd "${PROJECT_DIR}"

PYTHONPATH=src "${PYTHON_BIN}" scripts/experiments/step1a_eval.py calibrate \
  --output-root "${STEP1A_OUTPUT_ROOT}" \
  --datasets retinamnist utkface \
  --seeds 0 1 2 3 4 \
  --alphas 0.05 0.10 0.15 0.20
