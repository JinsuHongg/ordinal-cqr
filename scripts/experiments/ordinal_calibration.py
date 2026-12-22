import csv
import os
from typing import Any, cast

import hydra
import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger
from loguru import logger as lgr_logger
from omegaconf import DictConfig
from torch import nn

from ordinal_cqr.datamodules import build_datamodule
from ordinal_cqr.explainability import (
    APSWrapper,
    BinomialLACWrapper,
    ClsCPWrapper,
    COPOCWrapper,
    MinCPSWrapper,
    MinRCPSWrapper,
    OrdinalAPSWrapper,
    RiskControlWrapper,
)
from ordinal_cqr.models import ResNet18COPOC, ResNetCls

# PyTorch 2.6 security monkey-patch for Hydra dict configs
_original_load = cast(Any, torch.load)


def safe_load(*args: Any, **kwargs: Any) -> Any:
    kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)


cast(Any, torch).load = safe_load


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


def build_classifier_uq_wrapper(
    method_name: str, model: nn.Module, cfg: DictConfig
) -> L.LightningModule:
    """Instantiate a classification-backbone conformal/UQ wrapper by method name."""
    alpha = float(cfg.uc.significance_level)
    num_classes = int(cfg.uc.num_classes)
    class_wise = bool(cfg.uc.get("class_wise", False))
    class_mapping = cast(
        dict[str, int],
        cfg.uc.get("class_mapping", {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}),
    )
    thresholds = cast(list[float] | None, cfg.uc.get("thresholds", None))

    match method_name:
        case "lac":
            return ClsCPWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                class_wise=class_wise,
                class_mapping=class_mapping,
                thresholds=thresholds,
            )
        case "aps":
            return APSWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                class_wise=class_wise,
                class_mapping=class_mapping,
                thresholds=thresholds,
                randomized=bool(cfg.uc.get("aps_randomized", True)),
                disallow_zero_sets=bool(cfg.uc.get("aps_disallow_zero_sets", False)),
            )
        case "oaps":
            return OrdinalAPSWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                class_wise=False,
                class_mapping=class_mapping,
            )
        case "min_cps":
            return MinCPSWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                class_mapping=class_mapping,
            )
        case "min_rcps":
            return MinRCPSWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                reg_weight=cfg.uc.get("reg_weight", 0.01),
                class_mapping=class_mapping,
            )
        case "copoc":
            return COPOCWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                class_mapping=class_mapping,
                numerical_tolerance=cfg.uc.get("numerical_tolerance", 1e-5),
            )
        case "binomial_lac":
            return BinomialLACWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                class_mapping=class_mapping,
                numerical_tolerance=cfg.uc.get("numerical_tolerance", 1e-5),
            )
        case "risk_control":
            return RiskControlWrapper(
                trained_model=model,
                num_classes=num_classes,
                alpha=alpha,
                class_mapping=class_mapping,
                delta=cfg.uc.get("delta", 0.1),
            )
        case _:
            raise ValueError(f"Unknown method: {method_name}")


@hydra.main(
    config_path="../../configs/",
    config_name="CLS_resnet18_calibration_surya_bench.yaml",
    version_base=None,
)
def run_ordinal_uc_cal(cfg: DictConfig) -> None:
    L.seed_everything(int(cfg.get("seed", 42)), workers=True)
    methods = list(
        cfg.uc.get("methods", ["oaps", "min_cps", "min_rcps", "copoc", "risk_control"])
    )
    datamodule = build_datamodule(cfg)
    datamodule.setup(stage="calibrate")
    datamodule.setup(stage="test")

    calibration_loader = cast(Any, datamodule).cal_dataloader()
    test_loader = datamodule.test_dataloader()

    # Load Model
    ckpt_name = str(
        cfg.check_point.get(
            "resnet18_copoc_cls",
            cfg.check_point.get(
                "resnet18_binomial_cls", cfg.check_point.get("resnet18_cls", "")
            ),
        )
    )
    cls_pretrained_path = os.path.join(str(cfg.check_point.base), ckpt_name)
    model = cast(
        ResNetCls,
        cast(Any, ResNetCls).load_from_checkpoint(
            cls_pretrained_path, strict=False, weights_only=False
        ),
    )
    if "copoc" in methods and not isinstance(model.base_model, ResNet18COPOC):
        raise RuntimeError(
            "Method 'copoc' requires a fresh resnet18_copoc checkpoint; Binomial "
            "and standard ResNet checkpoints are separate baselines."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    wrappers: dict[str, Any] = {}
    for method_name in methods:
        lgr_logger.info(f"Initializing and calibrating Ordinal UQ method: {method_name}")
        wrapper = build_classifier_uq_wrapper(str(method_name), model, cfg)

        # Calibration
        wrapper.to(device)
        cast(Any, wrapper).calibrate(calibration_loader)
        wrappers[str(method_name)] = wrapper

    # Loggers
    loggers: list[Logger] = []
    if cfg.get("wandb") and cfg.wandb.get("enabled", True):
        wandb_logger = WandbLogger(
            project=str(cfg.wandb.get("project", "ordinal-cqr")),
            entity=cfg.wandb.get("entity", None),
            offline=bool(cfg.wandb.get("offline", True)),
            name=f"calibration_ordinal_run_{cfg.experiment.task}",
            save_dir=str(cfg.wandb.get("save_dir", "./wandb_logs")),
        )
        loggers.append(wandb_logger)

    csv_logger = CSVLogger(save_dir=str(cfg.uc.csv_path), name="summary_ordinal")
    loggers.append(csv_logger)

    trainer = L.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        logger=loggers,
    )

    lgr_logger.info("Running Evaluation on Test Set...")
    results: dict[str, list[dict[str, Any]]] = {}

    for method_name, wrapper in wrappers.items():
        lgr_logger.info(f"Running Metrics Evaluation for {method_name}...")
        trainer.test(wrapper, test_loader)

        lgr_logger.info(f"Running Prediction for {method_name}...")
        preds = trainer.predict(wrapper, test_loader)
        results[method_name] = cast(list[dict[str, Any]], preds or [])

    lgr_logger.info("Saving results to CSV...")
    for method, preds in results.items():
        path = os.path.join(
            str(cfg.uc.csv_path),
            f"{method}_ordinal_alpha{cfg.uc.significance_level}_result_testset.csv",
        )
        for i, batch_res in enumerate(preds):
            save_batch_to_csv(path, batch_res, header_written=(i > 0))

    lgr_logger.info("All Ordinal UQ methods processed.")


if __name__ == "__main__":
    run_ordinal_uc_cal()
