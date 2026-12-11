from __future__ import annotations

import os
from typing import Any, cast

import lightning as L
import torch
from loguru import logger as lgr_logger
from sklearn import model_selection  # pyright: ignore[reportMissingTypeStubs]
from torch.utils.data import DataLoader
from torchvision import transforms  # pyright: ignore[reportMissingTypeStubs]

from ordinal_cqr.datasets.utkface import UTKFaceDataset

UTKFaceBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class UTKFaceDataModule(L.LightningDataModule):
    """LightningDataModule for the UTKFace age estimation benchmark."""

    train_dataset: UTKFaceDataset
    val_dataset: UTKFaceDataset
    cal_dataset: UTKFaceDataset
    test_dataset: UTKFaceDataset

    def __init__(
        self,
        data_dir: str = "./data/utkface",
        batch_size: int = 256,
        num_workers: int = 4,
        thresholds: list[float] | None = None,
        label_type: str = "ordinal",
        random_seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.thresholds = [20.0, 40.0, 60.0, 80.0] if thresholds is None else thresholds
        self.label_type = label_type
        self.random_seed = random_seed

        self.transform_train = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
            [
                transforms.Resize((128, 128)),  # pyright: ignore[reportUnknownMemberType]
                transforms.RandomHorizontalFlip(),  # pyright: ignore[reportUnknownMemberType]
                transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),  # pyright: ignore[reportUnknownMemberType]
            ]
        )

        self.transform_val = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
            [
                transforms.Resize((128, 128)),  # pyright: ignore[reportUnknownMemberType]
                transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),  # pyright: ignore[reportUnknownMemberType]
            ]
        )

    def _get_class_idx(self, age: float) -> int:
        if age < self.thresholds[0]:
            return 0
        for i in range(len(self.thresholds) - 1):
            if self.thresholds[i] <= age < self.thresholds[i + 1]:
                return i + 1
        return len(self.thresholds)

    def setup(self, stage: str | None = None) -> None:
        """Scan UTKFace directory and create stratified train/val/cal/test splits."""
        lgr_logger.info("Setting up UTKFace dataset...")
        # Directory iteration order is filesystem-dependent. Sorting is required
        # for the declared seed to identify a reproducible split membership.
        all_files = sorted(f for f in os.listdir(self.data_dir) if f.endswith(".jpg"))

        stratify_labels: list[int] = []
        valid_files: list[str] = []
        for f in all_files:
            try:
                age = float(f.split("_")[0])
                cls_idx = self._get_class_idx(age)
                stratify_labels.append(cls_idx)
                valid_files.append(f)
            except (ValueError, IndexError) as exc:
                lgr_logger.debug(f"Skipping invalid UTKFace filename {f}: {exc}")
                continue

        lgr_logger.info(f"Found {len(valid_files)} valid UTKFace samples.")

        train_files, temp_files, _train_y, temp_y = cast(
            tuple[list[str], list[str], list[int], list[int]],
            cast(Any, model_selection).train_test_split(
                valid_files,
                stratify_labels,
                test_size=0.4,
                stratify=stratify_labels,
                random_state=self.random_seed,
            ),
        )
        val_files, rem_files, _val_y, rem_y = cast(
            tuple[list[str], list[str], list[int], list[int]],
            cast(Any, model_selection).train_test_split(
                temp_files,
                temp_y,
                test_size=0.75,
                stratify=temp_y,
                random_state=self.random_seed,
            ),
        )
        cal_files, test_files, _cal_y, _test_y = cast(
            tuple[list[str], list[str], list[int], list[int]],
            cast(Any, model_selection).train_test_split(
                rem_files,
                rem_y,
                test_size=0.3333,
                stratify=rem_y,
                random_state=self.random_seed,
            ),
        )

        self.train_dataset = UTKFaceDataset(
            self.data_dir,
            train_files,
            self.thresholds,
            self.label_type,
            self.transform_train,
        )
        self.val_dataset = UTKFaceDataset(
            self.data_dir,
            val_files,
            self.thresholds,
            self.label_type,
            self.transform_val,
        )
        self.cal_dataset = UTKFaceDataset(
            self.data_dir,
            cal_files,
            self.thresholds,
            self.label_type,
            self.transform_val,
        )
        self.test_dataset = UTKFaceDataset(
            self.data_dir,
            test_files,
            self.thresholds,
            self.label_type,
            self.transform_val,
        )

    def train_dataloader(self) -> DataLoader[UTKFaceBatch]:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader[UTKFaceBatch]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def cal_dataloader(self) -> DataLoader[UTKFaceBatch]:
        return DataLoader(
            self.cal_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader[UTKFaceBatch]:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
