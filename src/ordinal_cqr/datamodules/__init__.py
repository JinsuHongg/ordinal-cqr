from collections.abc import Mapping
from typing import Any, cast

import lightning as L
from omegaconf import DictConfig, OmegaConf

from .adience import AdienceDataModule
from .flare import FlareHelioviewerRegDataModule, FlareSuryaBenchDataModule
from .retina_mnist import RetinaMNISTDataModule


def _as_dict(cfg: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Convert an OmegaConf or mapping object to a plain dict."""
    if isinstance(cfg, DictConfig):
        resolved = OmegaConf.to_container(cfg, resolve=True)
        return cast(dict[str, Any], resolved) if isinstance(resolved, dict) else {}
    return dict(cfg)


def build_datamodule(
    cfg: DictConfig | Mapping[str, Any],
    *,
    include_thresholds: bool = False,
    include_sampling_strategy: bool = False,
    fallback_helioviewer: bool = False,
) -> L.LightningDataModule:
    """Instantiate the configured LightningDataModule from a Hydra config."""
    cfg_dict = _as_dict(cfg)
    data_cfg = cast(dict[str, Any], cfg_dict["data"])
    repo = data_cfg.get("repo")
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])

    if repo == "retinamnist":
        return RetinaMNISTDataModule(
            data_dir=str(data_cfg.get("data_dir", "./data/medmnist")),
            batch_size=batch_size,
            num_workers=num_workers,
        )
    if repo == "adience":
        model_cfg = cast(dict[str, Any], cfg_dict.get("model") or {})
        default_label = "continuous" if model_cfg.get("module_type") == "qr" else "ordinal"
        return AdienceDataModule(
            data_dir=str(data_cfg.get("data_dir", "./data/adience")),
            batch_size=batch_size,
            num_workers=num_workers,
            label_type=str(data_cfg.get("label_type", default_label)),
        )
    if repo == "utkface":
        from .utkface import UTKFaceDataModule

        thresholds: list[float] | None = None
        if include_thresholds:
            uc_cfg = cast(dict[str, Any], cfg_dict.get("uc") or {})
            raw_thresholds = cast(
                list[Any], uc_cfg.get("thresholds", [20.0, 40.0, 60.0, 80.0])
            )
            thresholds = [float(t) for t in raw_thresholds]
        return UTKFaceDataModule(
            data_dir=str(data_cfg.get("data_dir", "./data/utkface")),
            batch_size=batch_size,
            num_workers=num_workers,
            thresholds=thresholds,
            label_type=str(data_cfg.get("label_type", "ordinal")),
        )
    if repo == "eyepacs":
        from .eyepacs import EyePACSDataModule

        sampling_strategy = (
            str(data_cfg.get("sampling_strategy", "inverse_frequency"))
            if include_sampling_strategy
            else "inverse_frequency"
        )
        return EyePACSDataModule(
            data_dir=str(data_cfg.get("data_dir", "./data/eyepacs/train")),
            csv_path=str(data_cfg.get("csv_path", "./data/eyepacs/trainLabels.csv")),
            batch_size=batch_size,
            num_workers=num_workers,
            label_type=str(data_cfg.get("label_type", "ordinal")),
            sampling_strategy=sampling_strategy,
        )
    if fallback_helioviewer and "input_zarr_path" not in data_cfg:
        return FlareHelioviewerRegDataModule(cfg=cfg)
    return FlareSuryaBenchDataModule(cfg=cfg)


__all__ = [
    "AdienceDataModule",
    "FlareHelioviewerRegDataModule",
    "FlareSuryaBenchDataModule",
    "RetinaMNISTDataModule",
    "build_datamodule",
]
