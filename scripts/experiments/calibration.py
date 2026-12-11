import csv
import hashlib
import json
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import hydra
import lightning as L
import torch
from hydra.utils import to_absolute_path
from lightning.fabric.utilities.rank_zero import rank_zero_only
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger
from loguru import logger as lgr_logger
from omegaconf import DictConfig, OmegaConf

from ordinal_cqr.datamodules import build_datamodule
from ordinal_cqr.datasets.flare_cls_datasets import build_ocqr_flare_manifest_audit
from ordinal_cqr.explainability import (
    CPWrapper,
    CQRWrapper,
    LaplaceWrapper,
    OrdinalCQRWrapper,
)
from ordinal_cqr.models import ResNetMCD, ResNetQR

# PyTorch 2.6 security monkey-patch for Hydra dict configs
_original_load = cast(Any, torch.load)


def safe_load(*args: Any, **kwargs: Any) -> Any:
    kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)


cast(Any, torch).load = safe_load


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _split_provenance(
    cfg: DictConfig, split_name: str = "cal"
) -> dict[str, str | None]:
    flare_index = cfg.data.get("flare_index")
    if flare_index is not None and flare_index.get(split_name) is not None:
        configured = Path(str(flare_index.path)) / str(flare_index.get(split_name))
        resolved = Path(to_absolute_path(str(configured)))
        if resolved.is_file():
            return {
                "identifier": str(configured),
                "sha256": _sha256_file(resolved),
                "hash_status": "available",
                "hash_kind": "source_index_file",
            }
        return {
            "identifier": str(configured),
            "sha256": None,
            "hash_status": "file_not_found",
            "hash_kind": None,
        }
    return {
        "identifier": f"{cfg.data.get('repo', 'unknown')}:{split_name}",
        "sha256": None,
        "hash_status": "stable_manifest_unavailable",
        "hash_kind": None,
    }


def _configuration_sha256(cfg: DictConfig) -> str:
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    canonical_config = json.dumps(
        resolved_config, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical_config.encode("utf-8")).hexdigest()


def build_solar_manifest_audit(cfg: DictConfig) -> dict[str, Any]:
    """Build the declared source-to-retained audit for every solar CSV split."""
    flare_index = cfg.data.get("flare_index")
    if flare_index is None:
        raise ValueError("Solar manifest audit requires data.flare_index.")
    split_files = {
        "train": flare_index.get("train"),
        "validation": flare_index.get("val"),
        "calibration": flare_index.get("cal"),
        "test": flare_index.get("test"),
    }
    if any(filename is None for filename in split_files.values()):
        raise ValueError("Solar manifest audit requires train/val/cal/test split files.")
    source_root = Path(to_absolute_path(str(flare_index.path)))
    ordinal_label_column = str(cfg.data.get("ordinal_label_type", "max_goes_class"))
    numeric_target_column = str(
        cfg.data.get("filter_numeric_target_column", "max_intensity")
    )
    fq_threshold = cfg.data.get("fq_max_intensity_exclusion_threshold")
    excluded_goes_classes = tuple(
        str(value) for value in cfg.data.get("excluded_goes_classes", [])
    )
    policy: dict[str, Any] = {
        "ordinal_label_column": ordinal_label_column,
        "numeric_target_column": numeric_target_column,
        "fq_max_intensity_exclusion_threshold": fq_threshold,
        "excluded_goes_classes": list(excluded_goes_classes),
        "filter_stage": "before_image_availability_filtering",
    }
    return {
        "schema_version": "ocqr-solar-manifest-audit-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "policy": policy,
        "splits": {
            split_name: build_ocqr_flare_manifest_audit(
                str(source_root / str(filename)),
                split_name=split_name,
                ordinal_label_column=ordinal_label_column,
                numeric_target_column=numeric_target_column,
                fq_max_intensity=cast(float | None, fq_threshold),
                excluded_goes_classes=excluded_goes_classes,
            )
            for split_name, filename in split_files.items()
        },
    }


def _atomic_write_json(file_path: Path, payload: dict[str, Any]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = file_path.with_suffix(file_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary_path, file_path)


@rank_zero_only
def save_ordinal_cqr_calibration_metadata(
    file_path: Path, payload: dict[str, Any]
) -> None:
    """Atomically persist strict JSON metadata from global rank zero."""
    _atomic_write_json(file_path, payload)


@rank_zero_only
def save_ordinal_cqr_evaluation_metrics(
    file_path: Path, payload: dict[str, Any]
) -> None:
    """Atomically persist strict JSON evaluation metrics from global rank zero."""
    _atomic_write_json(file_path, payload)


@rank_zero_only
def save_solar_manifest_audit(file_path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist strict JSON source-to-retained solar provenance."""
    _atomic_write_json(file_path, payload)


def _json_float(value: torch.Tensor) -> float | None:
    number = float(value.detach().cpu())
    return number if math.isfinite(number) else None


def build_ordinal_cqr_evaluation_payload(
    wrapper: OrdinalCQRWrapper,
    calibration_metadata_path: Path,
    configuration_hash: str,
    cfg: DictConfig,
) -> dict[str, Any]:
    """Build strict-JSON evaluation metrics linked to calibration metadata."""
    metrics = wrapper.get_evaluation_metrics()
    num_samples = int(float(metrics["num_samples"].detach().cpu()))
    if num_samples == 0:
        raise RuntimeError("Cannot persist OCQR metrics for an empty test set.")
    vector_keys = {
        "per_class_count",
        "per_class_coverage",
        "per_class_avg_set_size",
    }
    aggregate = {
        name: _json_float(value)
        for name, value in metrics.items()
        if name not in vector_keys and name != "num_samples"
    }
    counts = [int(v.item()) for v in metrics["per_class_count"].detach().cpu()]
    coverage = metrics["per_class_coverage"].detach().cpu()
    set_sizes = metrics["per_class_avg_set_size"].detach().cpu()
    per_class = [
        {
            "class_id": class_id,
            "class_name": class_name,
            "count": counts[class_id],
            "coverage": _json_float(coverage[class_id]),
            "avg_set_size": _json_float(set_sizes[class_id]),
        }
        for class_id, class_name in enumerate(wrapper.class_names)
    ]
    calibration_hash = (
        _sha256_file(calibration_metadata_path)
        if calibration_metadata_path.is_file()
        else None
    )
    return {
        "schema_version": "ocqr-evaluation-metrics-v1",
        "method": "ocqr",
        "method_version": "0.3.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "alpha": wrapper.alpha,
        "num_classes": wrapper.num_classes,
        "class_mapping": wrapper.class_mapping,
        "thresholds": wrapper.thresholds,
        "interval_convention": "left_closed_right_open",
        "num_samples": num_samples,
        "aggregate": aggregate,
        "per_class": per_class,
        "metric_definitions": {
            "raw_empty_rate": "Pr(|C_raw| = 0)",
            "raw_fragmented_rate": "Pr(SFS(C_raw) > 1)",
            "avg_fallback_inflation": "mean(|C_fallback| - |C_raw|), labels per sample",
            "avg_hull_inflation": "mean(|C_final| - |C_fallback|), labels per sample",
            "avg_total_inflation": "mean(|C_final| - |C_raw|), labels per sample",
            "normalized_inflation": "corresponding mean added labels divided by K",
            "full_set_rate": "Pr(|C_final| = K)",
        },
        "calibration_metadata": {
            "filename": calibration_metadata_path.name,
            "sha256": calibration_hash,
            "status": "available" if calibration_hash is not None else "unavailable",
        },
        "configuration_sha256": configuration_hash,
        "test_split": _split_provenance(cfg, "test"),
    }


def build_ordinal_cqr_calibration_payload(
    wrapper: OrdinalCQRWrapper,
    cfg: DictConfig,
    checkpoint_identifier: str,
    solar_manifest_audit_path: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Combine method-owned calibration state with run-level provenance."""
    config_hash = _configuration_sha256(cfg)
    code_commit, code_dirty = _git_state()
    metadata = wrapper.get_calibration_metadata() if wrapper.class_wise else None
    corrections = metadata.corrections if metadata is not None else wrapper.q_hat.reshape(1)
    finite_negative = torch.isfinite(corrections) & (corrections < 0)
    negative_correction_count = int(finite_negative.sum().item())
    clipped_correction_count = (
        negative_correction_count if wrapper.clip_corrections_nonnegative else 0
    )
    payload: dict[str, Any] = {
        "schema_version": "ocqr-calibration-metadata-v1",
        "method": "ocqr",
        "method_version": "0.3.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "alpha": wrapper.alpha,
        "calibration_mode": "true_label_mondrian" if wrapper.class_wise else "pooled",
        "rank_rule": "ceil_n_plus_1",
        "num_classes": wrapper.num_classes,
        "class_mapping": wrapper.class_mapping,
        "thresholds": wrapper.thresholds,
        "interval_convention": "left_closed_right_open",
        "lower_idx": wrapper.lower_idx,
        "upper_idx": wrapper.upper_idx,
        "postprocessing": {
            "apply_empty_set_fallback": wrapper.apply_empty_set_fallback,
            "enforce_ordinal_hull": wrapper.enforce_ordinal_hull,
            "clip_corrections_nonnegative": wrapper.clip_corrections_nonnegative,
            "negative_calibrated_correction_count": negative_correction_count,
            "clipped_correction_count": clipped_correction_count,
            "clipped_correction_fraction": (
                clipped_correction_count / wrapper.num_classes
            ),
        },
        "target_bin_contract": {
            "version": cfg.data.get("target_bin_contract_version"),
            "status": (
                "available"
                if cfg.data.get("target_bin_contract_version") is not None
                else "unavailable"
            ),
        },
        "classes": (
            metadata.to_class_records(wrapper.class_names)
            if metadata is not None
            else []
        ),
        "pooled": (
            None
            if wrapper.class_wise
            else {
                "count": int(wrapper.pooled_calibration_count.item()),
                "requested_rank": int(wrapper.pooled_calibration_rank.item()),
                "rank_attainable": bool(wrapper.pooled_calibration_rank_attainable.item()),
                "q_hat": _json_float(wrapper.q_hat),
                "q_hat_is_infinite": bool(torch.isinf(wrapper.q_hat).item()),
                "score_min": _json_float(wrapper.pooled_calibration_score_min),
                "score_max": _json_float(wrapper.pooled_calibration_score_max),
                "tie_count": int(wrapper.pooled_calibration_tie_count.item()),
            }
        ),
        "provenance": {
            "seed": int(cfg.get("seed", 42)),
            "checkpoint_identifier": checkpoint_identifier,
            "configuration_sha256": config_hash,
            "code_commit": code_commit,
            "code_dirty": code_dirty,
            "dataset": str(cfg.data.get("repo", "unknown")),
            "numeric_target_field": str(cfg.data.get("label_type", "unknown")),
            "ordinal_label_field": str(
                cfg.data.get("ordinal_label_type", "class_index")
            ),
            "target_transform": str(cfg.data.get("target_norm_type", "identity")),
            "calibration_split": _split_provenance(cfg),
            "solar_manifest_audit": (
                {
                    "filename": solar_manifest_audit_path.name,
                    "sha256": _sha256_file(solar_manifest_audit_path),
                    "status": "available",
                }
                if solar_manifest_audit_path is not None
                and solar_manifest_audit_path.is_file()
                else {"status": "not_applicable"}
            ),
        },
    }
    return payload, config_hash


def save_batch_to_csv(
    file_path: str, batch_dict: dict[str, Any], header_written: bool = False
) -> None:
    """
    Helper to save a batch of dictionary results to CSV.
    Handles both vectors (per-sample) and scalars (constants).
    """
    keys = list(batch_dict.keys())

    # Determine Batch Size from the first VECTOR found
    batch_size = 1
    for k in keys:
        val = batch_dict[k]
        if hasattr(val, "ndim") and val.ndim > 0 or isinstance(val, list):
            batch_size = len(cast(list[Any], val) if isinstance(val, list) else val)
            break

    rows: list[dict[str, Any]] = []
    for idx in range(batch_size):
        row: dict[str, Any] = {}
        for k in keys:
            val = batch_dict[k]

            if (
                hasattr(val, "ndim")
                and val.ndim == 0
                or not hasattr(val, "__getitem__")
                or isinstance(val, (int, float))
            ):
                item = val
            else:
                if len(val) > idx:
                    item = val[idx]
                else:
                    item = None

            if isinstance(item, torch.Tensor):
                if item.ndim == 0:
                    item = item.item()
                else:
                    item = cast(Any, item).tolist()

            row[k] = item
        rows.append(row)

    # Write to CSV
    mode = "a" if header_written else "w"
    with open(file_path, mode=mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if not header_written:
            writer.writeheader()
        writer.writerows(rows)


@hydra.main(
    config_path="../../configs/",
    config_name="resnet34_calibration.yaml",
    version_base=None,
)
def run_uc_cal(cfg: DictConfig) -> None:
    L.seed_everything(int(cfg.get("seed", 42)), workers=True)
    methods = list(cfg.uc.get("methods", ["mcd", "cp", "cqr", "lp"]))

    datamodule = build_datamodule(
        cfg, include_thresholds=True, fallback_helioviewer=True
    )
    datamodule.setup(stage="calibrate")
    datamodule.setup(stage="test")

    if hasattr(datamodule, "cal_dataloader"):
        calibration_loader = cast(Any, datamodule).cal_dataloader()
    else:
        lgr_logger.warning("No cal_dataloader found, using val_dataloader.")
        calibration_loader = datamodule.val_dataloader()

    test_loader = datamodule.test_dataloader()

    # Load Models
    base_path = str(cfg.check_point.base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mcd: ResNetMCD | None = None
    qr: ResNetQR | None = None
    qr_pretrained_path: str | None = None
    ordinal_metadata_path: Path | None = None
    ordinal_config_hash: str | None = None
    solar_manifest_audit_path: Path | None = None

    if "ordinal_cqr" in methods and "input_zarr_path" in cfg.data:
        audit_config_hash = _configuration_sha256(cfg)
        solar_manifest_audit_path = Path(to_absolute_path(str(cfg.uc.csv_path))) / (
            f"solar_manifest_audit_{audit_config_hash[:12]}.json"
        )
        save_solar_manifest_audit(
            solar_manifest_audit_path, build_solar_manifest_audit(cfg)
        )
        lgr_logger.info(f"Solar manifest audit saved to {solar_manifest_audit_path}.")

    if any(m in methods for m in ["mcd", "cp", "lp"]):
        if cfg.check_point.mcd is None:
            lgr_logger.warning(
                "MCD checkpoint is null, skipping MCD-dependent methods."
            )
        else:
            mcd_pretrained_path = os.path.join(base_path, "mcd", str(cfg.check_point.mcd))
            match cfg.check_point.model_type:
                case "resnet":
                    mcd = cast(
                        ResNetMCD,
                        cast(Any, ResNetMCD).load_from_checkpoint(
                            mcd_pretrained_path, strict=False, weights_only=False
                        ),
                    )
                    mcd.to(device)
                case _:
                    raise ValueError(f"Wrong model type: {cfg.check_point.model_type}")

    if "cqr" in methods or "ordinal_cqr" in methods:
        qr_ckpt = cfg.check_point.get("qr", cfg.check_point.get("resnet18_qr", None))
        if qr_ckpt is None:
            lgr_logger.warning("QR checkpoint is null, skipping CQR.")
        else:
            qr_pretrained_path = os.path.join(base_path, str(qr_ckpt))
            match cfg.check_point.model_type:
                case "resnet":
                    qr = cast(
                        ResNetQR,
                        cast(Any, ResNetQR).load_from_checkpoint(
                            qr_pretrained_path, strict=False, weights_only=False
                        ),
                    )
                    qr.to(device)
                case _:
                    raise ValueError(f"Wrong model type: {cfg.check_point.model_type}")

    # Initialize Wrappers
    alpha = float(cfg.uc.significance_level)

    wrappers: dict[str, L.LightningModule] = {}

    if "cp" in methods and mcd is not None:
        wrappers["cp"] = CPWrapper(
            trained_model=mcd, score_type=cfg.uc.cp.score_type, alpha=alpha
        ).to(device)

    if "cqr" in methods and qr is not None:
        wrappers["cqr"] = CQRWrapper(
            trained_model=qr,
            alpha=alpha,
            lower_idx=cfg.uc.cqr.lower_idx,
            upper_idx=cfg.uc.cqr.upper_idx,
        ).to(device)

    if "ordinal_cqr" in methods and qr is not None:
        if not cfg.uc.get("class_wise", False) and not cfg.uc.get("ordinal_cqr", {}).get(
            "allow_pooled_ablation", False
        ):
            raise ValueError(
                "Canonical OrdinalCQR requires uc.class_wise=true. Set "
                "uc.ordinal_cqr.allow_pooled_ablation=true only for an explicitly "
                "noncanonical pooled ablation."
            )
        wrappers["ordinal_cqr"] = OrdinalCQRWrapper(
            qr,
            num_classes=cfg.uc.num_classes,  # Assuming num_classes is in cfg.data
            class_mapping=cfg.uc.class_mapping,
            thresholds=cfg.uc.thresholds,  # Assuming thresholds are defined in config
            alpha=alpha,
            lower_idx=cfg.uc.cqr.lower_idx,
            upper_idx=cfg.uc.cqr.upper_idx,
            class_wise=cfg.uc.get("class_wise", False),
            apply_empty_set_fallback=cfg.uc.get("ordinal_cqr", {}).get(
                "apply_empty_set_fallback", True
            ),
            enforce_ordinal_hull=cfg.uc.get("ordinal_cqr", {}).get(
                "enforce_ordinal_hull", True
            ),
            clip_corrections_nonnegative=cfg.uc.get("ordinal_cqr", {}).get(
                "clip_corrections_nonnegative", False
            ),
        ).to(device)

    if "lp" in methods and mcd is not None:
        wrappers["lp"] = LaplaceWrapper(
            trained_model=mcd,
            alpha=alpha,
            subset_size=cfg.uc.lp.subset_size,
        ).to(device)

    # Calibration -------------------------------------------------------------
    lgr_logger.info(f"Running Calibration for methods: {methods}")

    if "cp" in wrappers:
        cp_wrapper = cast(CPWrapper, wrappers["cp"])
        cp_wrapper.calibrate(calibration_loader)
        lgr_logger.info(f"CP Q_hat: {cp_wrapper.q_hat.item():.4f}")

    if "cqr" in wrappers:
        cqr_wrapper = cast(CQRWrapper, wrappers["cqr"])
        cqr_wrapper.calibrate(calibration_loader)
        lgr_logger.info(f"CQR Q_hat: {cqr_wrapper.q_hat.item():.4f}")

    if "ordinal_cqr" in wrappers:
        ordinal_wrapper = cast(OrdinalCQRWrapper, wrappers["ordinal_cqr"])
        ordinal_wrapper.calibrate(calibration_loader)
        checkpoint_identifier = os.path.basename(str(qr_pretrained_path))
        payload, config_hash = build_ordinal_cqr_calibration_payload(
            ordinal_wrapper,
            cfg,
            checkpoint_identifier,
            solar_manifest_audit_path=solar_manifest_audit_path,
        )
        metadata_path = Path(to_absolute_path(str(cfg.uc.csv_path))) / (
            f"ordinal_cqr_alpha{alpha}_{config_hash[:12]}_calibration_metadata.json"
        )
        save_ordinal_cqr_calibration_metadata(metadata_path, payload)
        ordinal_metadata_path = metadata_path
        ordinal_config_hash = config_hash
        lgr_logger.info(f"OrdinalCQR calibrated; metadata saved to {metadata_path}.")

    if "lp" in wrappers:
        cast(LaplaceWrapper, wrappers["lp"]).fit_laplace(calibration_loader)

    # Prediction --------------------------------------------------------------
    lgr_logger.info("Running Prediction on Test Set...")

    # Initialize Loggers
    loggers: list[Logger] = []

    # Wandb Logger (optional; offline by default when enabled)
    if cfg.get("wandb") and cfg.wandb.get("enabled", True):
        wandb_logger = WandbLogger(
            project=str(cfg.wandb.get("project", "ordinal-cqr")),
            entity=cfg.wandb.get("entity", None),
            offline=bool(cfg.wandb.get("offline", True)),
            name=f"calibration_run_{cfg.experiment.task}",
            save_dir=str(cfg.wandb.get("save_dir", "./wandb_logs")),
        )
        loggers.append(wandb_logger)

    # CSV Logger
    csv_logger = CSVLogger(save_dir=str(cfg.uc.csv_path), name="summary")
    loggers.append(csv_logger)

    trainer = L.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        logger=loggers,  # Pass the list of loggers
    )

    results: dict[str, list[dict[str, Any]]] = {}

    if "mcd" in methods and mcd is not None:
        results["mcd"] = cast(
            list[dict[str, Any]], trainer.predict(mcd, test_loader) or []
        )

    if "cp" in wrappers:
        results["cp"] = cast(
            list[dict[str, Any]], trainer.predict(wrappers["cp"], test_loader) or []
        )

    if "cqr" in wrappers:
        results["cqr"] = cast(
            list[dict[str, Any]], trainer.predict(wrappers["cqr"], test_loader) or []
        )

    if "ordinal_cqr" in wrappers:
        ordinal_wrapper = cast(OrdinalCQRWrapper, wrappers["ordinal_cqr"])
        trainer.test(ordinal_wrapper, test_loader)
        if ordinal_metadata_path is None or ordinal_config_hash is None:
            raise RuntimeError("OrdinalCQR calibration metadata linkage is missing.")
        evaluation_payload = build_ordinal_cqr_evaluation_payload(
            ordinal_wrapper,
            ordinal_metadata_path,
            ordinal_config_hash,
            cfg,
        )
        evaluation_path = Path(to_absolute_path(str(cfg.uc.csv_path))) / (
            f"ordinal_cqr_alpha{alpha}_{ordinal_config_hash[:12]}_evaluation_metrics.json"
        )
        save_ordinal_cqr_evaluation_metrics(evaluation_path, evaluation_payload)
        lgr_logger.info(f"OrdinalCQR evaluation metrics saved to {evaluation_path}.")
        results["ordinal_cqr"] = cast(
            list[dict[str, Any]],
            trainer.predict(ordinal_wrapper, test_loader) or [],
        )

    if "lp" in wrappers:
        results["lp"] = cast(
            list[dict[str, Any]], trainer.predict(wrappers["lp"], test_loader) or []
        )

    # Save Results ---
    lgr_logger.info("Saving results to CSV...")

    for method, preds in results.items():
        path = os.path.join(
            str(cfg.uc.csv_path), f"{method}_alpha{alpha}_result_testset.csv"
        )
        for i, batch_res in enumerate(preds):
            save_batch_to_csv(path, batch_res, header_written=(i > 0))

    lgr_logger.info("Done.")


if __name__ == "__main__":
    run_uc_cal()
