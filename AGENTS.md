# Repository Guidelines (`ordinal-cqr`)

## 1. Repository Directory Depth (Max 3 Levels)
Keep tracked project directories to **at most 3 directory levels** from the repository root (`<top>/<sub1>/<sub2>/<file>`):

- `src/ordinal_cqr/`: Allow only **1 subpackage level** under `src/ordinal_cqr/` (`src/ordinal_cqr/<domain>/<module>.py`). Never create deeper nested subpackages.
- `configs/`: Allow only **1 category level** (`configs/<group>/<config>.yaml`).
- `scripts/`: Allow only **1 category level** (`scripts/<category>/<script>.py`).
- `tests/`: Keep **flat** (`tests/test_*.py`) with no subdirectories.
- **Exemptions**: Tooling/VCS caches and build artifacts (`.git/`, `.hydra/`, `.ruff_cache/`, `.pytest_cache/`, `.superpowers/`, `*.egg-info/`).

Before creating a new directory or module, verify that its directory depth does not exceed these limits; prefer well-scoped modules or clear filename prefixes over nested folders.

## 2. Experiment Outputs & Python Script Path Rules
Store new experiment outputs, checkpoints, logs, manifests, and evaluation artifacts outside the git repository under a configured external output base (provided via CLI arguments, config files, or environment variables—never hardcoded path literals).

Keep Python-generated output paths under the configured external output base to **at most 3 directory levels** (`<output_base>/<category>/<experiment>/<target>/<file>`):

- **Encode parameters in filenames, not nested folders**: Put method, model, dataset, `alpha`, `seed`, or timestamp tokens into the filename (e.g., `ocqr_resnet18_alpha0.05_seed42.json`) rather than nesting one subdirectory per parameter (`/<model>/<dataset>/<method>/<alpha>/<seed>/`).
- **Avoid deep logger/Hydra nesting**: When configuring `CSVLogger`, `WandbLogger`, checkpoints, or Hydra output paths in Python scripts, keep subdirectory nesting shallow (at most 1–2 levels below the configured output base).
- **Consolidate per-run files**: Write related run summaries and artifacts into the same shallow experiment/target folder instead of creating per-step or per-metric subdirectories.
