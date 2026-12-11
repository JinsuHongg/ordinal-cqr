import datetime
from collections.abc import Mapping
from typing import Any, cast

from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf


def build_wandb(cfg: DictConfig | Mapping[str, Any]) -> WandbLogger | None:
    """Build a WandbLogger when wandb is configured and enabled, else return None."""
    if isinstance(cfg, DictConfig):
        resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        cfg_dict = cast(dict[str, Any], resolved) if isinstance(resolved, dict) else {}
    else:
        cfg_dict = dict(cfg)

    wandb_cfg = cast(dict[str, Any] | None, cfg_dict.get("wandb"))
    if not wandb_cfg or not bool(wandb_cfg.get("enabled", True)):
        return None

    model_cfg = cast(dict[str, Any], cfg_dict["model"])
    optimizer_cfg = cast(dict[str, Any], cfg_dict["optimizer"])
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{model_cfg['type']}_lr{optimizer_cfg['lr']}_{timestamp}"

    entity_val = wandb_cfg.get("entity")
    tags_val = wandb_cfg.get("tag")
    return WandbLogger(
        entity=str(entity_val) if entity_val is not None else None,
        project=str(wandb_cfg.get("project", "ordinal-cqr")),
        save_dir=str(wandb_cfg.get("save_dir", "./assets")),
        offline=bool(wandb_cfg.get("offline", True)),
        log_model=bool(wandb_cfg.get("log_model", False)),
        save_code=bool(wandb_cfg.get("save_code", False)),
        notes=str(wandb_cfg.get("notes", "")),
        tags=[str(tag) for tag in cast(list[Any], tags_val)] if tags_val is not None else None,
        name=name,
        config=cfg_dict,
    )
