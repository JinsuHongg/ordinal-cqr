from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, cast

import lightning as L
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from ..datasets import FlareHelioviewerRegDataset, FlareSuryaBenchDataset

FlareBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]


def _extract_data_cfg(cfg: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Extract the ``data`` subsection as a plain dict."""
    if isinstance(cfg, DictConfig):
        resolved = OmegaConf.to_container(cfg, resolve=True)
        root = cast(dict[str, Any], resolved) if isinstance(resolved, dict) else {}
    else:
        root = dict(cfg)
    return cast(dict[str, Any], root["data"])


class FlareHelioviewerRegDataModule(L.LightningDataModule):
    """PyTorch Lightning DataModule for FlareHelioviewerRegDataset."""

    train_ds: FlareHelioviewerRegDataset
    val_ds: FlareHelioviewerRegDataset
    test_ds: FlareHelioviewerRegDataset
    pred_ds: FlareHelioviewerRegDataset
    cal_ds: FlareHelioviewerRegDataset

    def __init__(self, cfg: DictConfig | Mapping[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self._data_cfg = _extract_data_cfg(cfg)
        self.batch_size = int(self._data_cfg["batch_size"])

    def get_dataset(self, phase: str, flare_index_path: str) -> FlareHelioviewerRegDataset:
        """Create a FlareHelioviewerRegDataset instance."""
        d = self._data_cfg
        return FlareHelioviewerRegDataset(
            input_index_path=str(d["input_index_path"]),
            input_time_delta=[int(dt) for dt in cast(list[Any], d["input_time_delta"])],
            input_stat_path=str(d["input_stat_path"]),
            flare_index_path=flare_index_path,
            limb_mask_path=str(d["limb_mask_path"]),
            scaler_mul=float(d["scaler_mul"]),
            scaler_shift=float(d["scaler_shift"]),
            scaler_div=float(d["scaler_div"]),
            label_type=str(d["label_type"]),
            target_norm_type=str(d["target_norm_type"]),
            phase=phase,
            ordinal_label_type=str(d.get("ordinal_label_type", "max_goes_class")),
        )

    def setup(self, stage: str | None = None) -> None:
        """Set up datasets for the requested Lightning stage."""
        flare_index = cast(dict[str, Any], self._data_cfg["flare_index"])
        base_path = str(flare_index["path"])

        if stage in (None, "fit"):
            self.train_ds = self.get_dataset(
                "train", os.path.join(base_path, str(flare_index["train"]))
            )
        if stage in ("fit", "validate", None):
            self.val_ds = self.get_dataset(
                "validation", os.path.join(base_path, str(flare_index["val"]))
            )
        if stage in (None, "test", "predict"):
            self.test_ds = self.get_dataset(
                "test", os.path.join(base_path, str(flare_index["test"]))
            )
        if stage in (None, "predict"):
            self.pred_ds = self.get_dataset(
                "test", os.path.join(base_path, str(flare_index["test"]))
            )
        if stage in (None, "calibrate"):
            self.cal_ds = self.get_dataset(
                "calibration", os.path.join(base_path, str(flare_index["cal"]))
            )

    def _build_loader(
        self, dataset: FlareHelioviewerRegDataset, *, shuffle: bool
    ) -> DataLoader[FlareBatch]:
        return DataLoader(
            dataset,
            num_workers=int(self._data_cfg["num_workers"]),
            batch_size=self.batch_size,
            shuffle=shuffle,
            pin_memory=bool(self._data_cfg["pin_memory"]),
        )

    def train_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.train_ds, shuffle=True)

    def val_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.val_ds, shuffle=False)

    def test_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.test_ds, shuffle=False)

    def predict_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.pred_ds, shuffle=False)

    def cal_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.cal_ds, shuffle=False)


class FlareSuryaBenchDataModule(L.LightningDataModule):
    """PyTorch Lightning DataModule for FlareSuryaBenchDataset."""

    train_ds: FlareSuryaBenchDataset
    val_ds: FlareSuryaBenchDataset
    test_ds: FlareSuryaBenchDataset
    pred_ds: FlareSuryaBenchDataset
    cal_ds: FlareSuryaBenchDataset

    def __init__(self, cfg: DictConfig | Mapping[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        self._data_cfg = _extract_data_cfg(cfg)
        self.batch_size = int(self._data_cfg["batch_size"])

    def get_dataset(self, phase: str, flare_index_path: str) -> FlareSuryaBenchDataset:
        """Create a FlareSuryaBenchDataset instance."""
        d = self._data_cfg
        raw_channels = d.get("channels")
        raw_expected_size = d.get("expected_image_size")
        raw_fq_threshold = d.get("fq_max_intensity_exclusion_threshold")
        return FlareSuryaBenchDataset(
            input_zarr_path=str(d["input_zarr_path"]),
            input_time_delta=[int(dt) for dt in cast(list[Any], d["input_time_delta"])],
            input_stat_path=str(d["input_stat_path"]),
            flare_index_path=flare_index_path,
            limb_mask_path=str(d["limb_mask_path"]),
            label_type=str(d["label_type"]),
            target_norm_type=str(d["target_norm_type"]),
            phase=phase,
            channel=str(d.get("channel", "hmi_m")),
            channels=[str(c) for c in cast(list[Any], raw_channels)] if raw_channels is not None else None,
            expected_channels=(
                int(d["expected_channels"]) if d.get("expected_channels") is not None else None
            ),
            expected_image_size=(
                [int(x) for x in cast(list[Any], raw_expected_size)]
                if raw_expected_size is not None
                else None
            ),
            require_per_channel_stats=bool(d.get("require_per_channel_stats", False)),
            apply_limb_mask=bool(d.get("apply_limb_mask", False)),
            limb_mask_channels=[
                str(c) for c in cast(list[Any], d.get("limb_mask_channels") or [])
            ],
            limb_mask_channel_prefixes=[
                str(p) for p in cast(list[Any], d.get("limb_mask_channel_prefixes") or [])
            ],
            ordinal_label_type=str(d.get("ordinal_label_type", "max_goes_class")),
            filter_numeric_target_column=str(
                d.get("filter_numeric_target_column", "max_intensity")
            ),
            fq_max_intensity=(
                float(raw_fq_threshold) if raw_fq_threshold is not None else None
            ),
            excluded_goes_classes=tuple(
                str(c) for c in cast(list[Any], d.get("excluded_goes_classes") or [])
            ),
        )

    def setup(self, stage: str | None = None) -> None:
        """Set up datasets for the requested Lightning stage."""
        flare_index = cast(dict[str, Any], self._data_cfg["flare_index"])
        base_path = str(flare_index["path"])

        if stage in (None, "fit"):
            self.train_ds = self.get_dataset(
                "train", os.path.join(base_path, str(flare_index["train"]))
            )
        if stage in ("fit", "validate", None):
            self.val_ds = self.get_dataset(
                "validation", os.path.join(base_path, str(flare_index["val"]))
            )
        if stage in (None, "test", "predict"):
            self.test_ds = self.get_dataset(
                "test", os.path.join(base_path, str(flare_index["test"]))
            )
        if stage in (None, "predict"):
            self.pred_ds = self.get_dataset(
                "test", os.path.join(base_path, str(flare_index["test"]))
            )
        if stage in (None, "calibrate"):
            self.cal_ds = self.get_dataset(
                "calibration", os.path.join(base_path, str(flare_index["cal"]))
            )

    def _build_loader(
        self, dataset: FlareSuryaBenchDataset, *, shuffle: bool
    ) -> DataLoader[FlareBatch]:
        return DataLoader(
            dataset,
            num_workers=int(self._data_cfg["num_workers"]),
            batch_size=self.batch_size,
            shuffle=shuffle,
            pin_memory=bool(self._data_cfg["pin_memory"]),
        )

    def train_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.train_ds, shuffle=True)

    def val_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.val_ds, shuffle=False)

    def test_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.test_ds, shuffle=False)

    def predict_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.pred_ds, shuffle=False)

    def cal_dataloader(self) -> DataLoader[FlareBatch]:
        return self._build_loader(self.cal_ds, shuffle=False)
