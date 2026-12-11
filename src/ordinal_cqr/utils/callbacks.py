from collections.abc import Mapping
from typing import Any, cast

from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf


def _as_dict(cfg: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert an OmegaConf or mapping config to a plain string-keyed dict."""
    if isinstance(cfg, DictConfig):
        raw = OmegaConf.to_container(cfg, resolve=True)
        return cast(dict[str, Any], raw) if isinstance(raw, dict) else {}
    return dict(cfg)


def build_callbacks(
    cfg: DictConfig | Mapping[str, Any],
    wandb_logger: WandbLogger | None,
) -> list[Callback]:
    """Build Lightning training callbacks from experiment configuration."""
    cfg_dict = _as_dict(cfg)
    run_id = (
        str(cast(Any, wandb_logger).experiment.id)
        if wandb_logger is not None
        else "local"
    )

    model_cfg = cast(dict[str, Any], cfg_dict["model"])
    experiment_cfg = cast(dict[str, Any], cfg_dict["experiment"])
    scheduler_cfg = cast(dict[str, Any], cfg_dict["scheduler"])
    trainer_cfg = cast(dict[str, Any], cfg_dict.get("trainer") or {})

    if model_cfg["module_type"] == "qr":
        qr_cfg = cast(dict[str, Any], model_cfg["qr"])
        quantiles = [float(q) for q in cast(list[Any], qr_cfg["quantiles"])]
        cf_level = int((quantiles[2] - quantiles[0]) * 100)
        ckpt_name = (
            f"{run_id}_"
            f"{experiment_cfg['ckpt_file_name']}_q{cf_level}_"
            "{epoch}-{val_loss:.4f}"
        )
    else:
        ckpt_name = (
            f"{run_id}_"
            f"{experiment_cfg['ckpt_file_name']}_"
            "{epoch}-{val_loss:.4f}"
        )

    callbacks: list[Callback] = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            monitor=str(scheduler_cfg["monitor"]),
            dirpath=str(model_cfg["save_ckpt_path"]),
            filename=ckpt_name,
            save_top_k=3,
            save_last=True,
            verbose=True,
            mode="min",
        ),
    ]
    early_stopping = cast(dict[str, Any] | None, trainer_cfg.get("early_stopping"))
    if early_stopping and bool(early_stopping.get("enabled", False)):
        callbacks.append(
            EarlyStopping(
                monitor=str(early_stopping.get("monitor", scheduler_cfg["monitor"])),
                mode=str(early_stopping.get("mode", "min")),
                patience=int(early_stopping.get("patience", 3)),
                min_delta=float(early_stopping.get("min_delta", 0.0)),
            )
        )
    return callbacks
