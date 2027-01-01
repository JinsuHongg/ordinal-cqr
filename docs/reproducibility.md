# Journal Experiment Reproducibility Guide (`journal_v1`)

This guide documents how to reproduce all *Pattern Recognition* extension experiments using the repository's `ocqr` conda environment and YAML configurations. All external outputs stay outside the repository under `JOURNAL_V1_ROOT`.

## 1. Environment Setup

```bash
mamba env create -f environment.yml
conda activate ocqr
pytest -q
basedpyright --pythonpath "$(which python)"
ruff check .
```

Default paths can be overridden with environment variables:

- `DATA_BASE` (vision datasets root)
- `PROJ_FILES_DIR` (conference checkpoints and manifests)
- `TABULAR_DATA_DIR` (tabular CSV directory)
- `JOURNAL_V1_ROOT` (external output root for `journal_v1`)
- `SURYA_ZARR_PATH`, `SURYA_INDEX_DIR`, `SURYA_STATS_PATH`, `SURYA_LIMB_MASK_PATH`

## 2. Tabular Data Acquisition & Verification

```bash
PYTHONPATH=src python scripts/data/fetch_tabular.py --output-dir "${TABULAR_DATA_DIR}"
# Verify existing files without re-downloading:
PYTHONPATH=src python scripts/data/fetch_tabular.py --output-dir "${TABULAR_DATA_DIR}" --verify-only
```

Expected SHA-256 digests:

| File | SHA-256 |
| --- | --- |
| `california_housing.csv` | `94ef369b909f5c725340b512b7c9a05c1550a554b6592d29303990e3ba521a1f` |
| `parkinsons_updrs.csv` | `f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39` |
| `abalone.csv` | `1828b7852a2b37aa922f6c3f18fb9c26613fe5cc3c2e2da2f852b81979cfbef9` |

## 3. Execution Order

1. **Step 1-A (Zero-training classifier baselines & multi-alpha)** — `configs/cls/CLS_step1a_eval.yaml`
   - `EXT=$(sbatch --parsable scripts/slurm/step1a_extract.sbatch)`
   - `sbatch --dependency=afterok:${EXT} scripts/slurm/step1a_calibrate.sbatch`
2. **Step 1-B (Unified 8-quantile ResNet-18 QR & OCQR ablations)** — `configs/qr/QR_step1b_eval.yaml`
   - `TR=$(sbatch --parsable scripts/slurm/step1b_train.sbatch)`
   - `sbatch --dependency=afterok:${TR} scripts/slurm/step1b_calibrate.sbatch`
3. **Solar Flare Temporal Breakdown (2020-2024)** — `configs/qr/QR_solar_temporal.yaml`
   - `EXT=$(sbatch --parsable scripts/slurm/solar_temporal_extract.sbatch)`
   - `sbatch --dependency=afterok:${EXT} scripts/slurm/solar_temporal_eval.sbatch`
   - *Note*: Uses the rebuilt `surya-bench-224-interarea.zarr` (41,898 test rows across 2020-2024) because the original Aug 2026 conference Zarr store (27,620 rows) is no longer available.
4. **Step 2 (Controlled ImageNet-pretrained ResNet-18)** — `configs/qr/QR_step2_pretrained.yaml`
   - Single-factor control (`weights=IMAGENET1K_V1` only; identical image sizes, normalization, manifests, seeds, and constant `AdamW(lr=1e-4, wd=0.01)`).
   - `TR=$(sbatch --parsable scripts/slurm/step2_train.sbatch)`
   - `sbatch --dependency=afterok:${TR} scripts/slurm/step2_eval.sbatch`
5. **Step 3 (Tabular Ordinal Benchmarks)** — `configs/qr/QR_step3_tabular.yaml`
   - `PYTHONPATH=src python scripts/experiments/step3_tabular_eval.py --config configs/qr/QR_step3_tabular.yaml --datasets california_housing parkinsons_updrs`
   - `PYTHONPATH=src python scripts/experiments/step3_tabular_eval.py --config configs/qr/QR_step3_tabular.yaml --datasets abalone --output-root "${JOURNAL_V1_ROOT}/step3_abalone"`
   - *Note*: `parkinsons_updrs` excludes `motor_UPDRS` to prevent leakage and uses strict subject-disjoint splits; resulting accuracy is near-chance (19.2%), so it serves only as a negative stress test.
6. **Track 4 (Sensitivity Analysis & Paper Artifacts)** — `configs/qr/QR_step4_analysis.yaml`
   - `PYTHONPATH=src python scripts/experiments/step4_analysis.py --config configs/qr/QR_step4_analysis.yaml`
   - Produces `nk_sensitivity.csv`, `multi_split.csv`, Markdown/LaTeX tables (`summary/`), and PDF/PNG figures (`figures/`).

## 4. Known Nondeterminism Notes

- GPU training scripts fix `random`, `numpy`, and `torch` seeds and deterministic calibration RNG multipliers, but do not force `cudnn.deterministic = True` or `torch.use_deterministic_algorithms(True)`; minor floating-point variations may occur across GPU architectures without altering 5-seed conclusions.
