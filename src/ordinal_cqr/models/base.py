from collections.abc import Mapping
from typing import Any, cast

import lightning as L
import torch
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from loguru import logger as lgr_logger
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import get_cosine_schedule_with_warmup


def _as_dict(config: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert an OmegaConf or mapping object to a plain dict."""
    if isinstance(config, DictConfig):
        resolved = OmegaConf.to_container(config, resolve=True)
        return cast(dict[str, Any], resolved) if isinstance(resolved, dict) else {}
    return dict(config)


class BaseModule(L.LightningModule):
    """Base LightningModule for FlareTorch models.

    This class provides a common interface for configuring optimizers and
    learning rate schedulers based on dictionary configurations.

    Args:
        optimizer_dict: Configuration for the optimizer.
            Expected keys: 'type' (adam, adamw), 'lr', 'weight_decay'.
        scheduler_dict: Configuration for the learning rate scheduler.
            Expected keys: 'use' (cosine_warmup, plateau), 'monitor',
            and scheduler-specific hyperparameters.

    Attributes:
        optimizer_dict: Configuration for the optimizer.
        scheduler_dict: Configuration for the learning rate scheduler.
    """

    def __init__(
        self,
        optimizer_dict: DictConfig | Mapping[str, Any],
        scheduler_dict: DictConfig | Mapping[str, Any],
    ) -> None:
        super().__init__()
        self.optimizer_dict = optimizer_dict
        self.scheduler_dict = scheduler_dict

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Configures the optimizer and scheduler for training.

        Returns:
            The optimizer or a dictionary containing the optimizer and scheduler.
        """
        opt_cfg = _as_dict(self.optimizer_dict)
        sched_cfg = _as_dict(self.scheduler_dict)

        opt_type = str(opt_cfg.get("type", "adamw"))
        lr = float(opt_cfg.get("lr", 1e-4))
        weight_decay = float(opt_cfg.get("weight_decay", 0.01))

        params = filter(lambda p: p.requires_grad, self.parameters())

        match opt_type.lower():
            case "adam":
                optimizer: torch.optim.Optimizer = torch.optim.Adam(
                    params, lr=lr, weight_decay=weight_decay
                )
            case "adamw":
                optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
            case _:
                raise ValueError(f"Unknown optimizer type: {opt_type}")

        sched_use = sched_cfg.get("use", None)
        monitor = str(sched_cfg.get("monitor", "val_loss"))
        if not sched_use:
            return optimizer

        sched_key = str(sched_use)
        hyper_params = cast(dict[str, Any], sched_cfg.get(sched_key) or {})

        if sched_key == "cosine_warmup":
            warmup_ratio = float(hyper_params.get("warmup_ratio", 0.1))

            total_steps = self.trainer.estimated_stepping_batches
            lgr_logger.debug(f"Scheduler initialized with TOTAL_STEPS = {total_steps}")
            if (isinstance(total_steps, float) and total_steps == float("inf")) or total_steps <= 0:
                lgr_logger.warning("Warning: Could not calculate total steps automatically.")
                total_steps_int = int(opt_cfg["total_steps"])
            else:
                total_steps_int = int(total_steps)

            num_warmup_steps = int(total_steps_int * warmup_ratio)
            scheduler = get_cosine_schedule_with_warmup(  # pyright: ignore[reportUnknownVariableType]
                optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps_int,
            )

            return cast(
                OptimizerLRScheduler,
                {
                    "optimizer": optimizer,
                    "lr_scheduler": {
                        "scheduler": scheduler,
                        "interval": "step",
                        "frequency": 1,
                    },
                },
            )

        if sched_key == "plateau":
            plateau_scheduler = ReduceLROnPlateau(optimizer, **hyper_params)
            return cast(
                OptimizerLRScheduler,
                {
                    "optimizer": optimizer,
                    "lr_scheduler": {
                        "scheduler": plateau_scheduler,
                        "monitor": monitor,
                        "interval": "epoch",
                        "frequency": 1,
                    },
                },
            )

        return optimizer
