from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import lightning as L
import medmnist  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import torch
from medmnist import INFO  # pyright: ignore[reportMissingTypeStubs]
from sklearn import model_selection  # pyright: ignore[reportMissingTypeStubs]
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms  # pyright: ignore[reportMissingTypeStubs]

RetinaBatch = tuple[torch.Tensor, int, int]


class OrdinalTargetDataset(Dataset[RetinaBatch]):
    """Adapt class-only samples to the canonical ``(X, Z, Y_ord)`` contract."""

    def __init__(self, ds: Dataset[tuple[torch.Tensor, int]]) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(cast(Any, self.ds))

    def __getitem__(self, idx: int) -> RetinaBatch:
        x, y = self.ds[idx]
        # Add dummy time dimension (C, T, H, W)
        return x.unsqueeze(1), y, y


class RetinaMNISTDataModule(L.LightningDataModule):
    """LightningDataModule for Retina-MNIST dataset.

    Retina-MNIST contains 28x28 RGB images with 5 ordinal classes.
    """

    train_dataset: OrdinalTargetDataset
    cal_dataset: OrdinalTargetDataset
    val_dataset: OrdinalTargetDataset
    test_dataset: OrdinalTargetDataset

    def __init__(
        self,
        data_dir: str = "./data/medmnist",
        batch_size: int = 128,
        num_workers: int = 4,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.data_flag = "retinamnist"

        self.info = cast(dict[str, Any], INFO[self.data_flag])
        self.DataClass: type[Any] = getattr(medmnist, str(self.info["python_class"]))

        self.transform = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
            [
                transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                transforms.Normalize(mean=[0.5], std=[0.5]),  # pyright: ignore[reportUnknownMemberType]
            ]
        )
        self.target_transform: Callable[[Any], int] = lambda x: int(x[0])

    def prepare_data(self) -> None:
        """Download RetinaMNIST splits if absent."""
        self.DataClass(split="train", download=True, root=self.data_dir)
        self.DataClass(split="val", download=True, root=self.data_dir)
        self.DataClass(split="test", download=True, root=self.data_dir)

    def setup(self, stage: str | None = None) -> None:
        """Build train/cal/val/test datasets for the requested stage."""
        if stage in ("fit", "calibrate", None):
            full_train = cast(
                Dataset[tuple[torch.Tensor, int]],
                self.DataClass(
                    split="train",
                    transform=self.transform,
                    target_transform=self.target_transform,
                    root=self.data_dir,
                ),
            )
            num_samples = len(cast(Any, full_train))
            targets = [full_train[i][1] for i in range(num_samples)]
            indices = np.arange(num_samples)
            train_idx, cal_idx = cast(
                tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
                cast(Any, model_selection).train_test_split(
                    indices, test_size=0.30, stratify=targets, random_state=42
                ),
            )
            self.train_dataset = OrdinalTargetDataset(
                Subset(full_train, [int(i) for i in train_idx])
            )
            self.cal_dataset = OrdinalTargetDataset(
                Subset(full_train, [int(i) for i in cal_idx])
            )
            self.val_dataset = OrdinalTargetDataset(
                cast(
                    Dataset[tuple[torch.Tensor, int]],
                    self.DataClass(
                        split="val",
                        transform=self.transform,
                        target_transform=self.target_transform,
                        root=self.data_dir,
                    ),
                )
            )

        if stage in ("test", None):
            self.test_dataset = OrdinalTargetDataset(
                cast(
                    Dataset[tuple[torch.Tensor, int]],
                    self.DataClass(
                        split="test",
                        transform=self.transform,
                        target_transform=self.target_transform,
                        root=self.data_dir,
                    ),
                )
            )

    def train_dataloader(self) -> DataLoader[RetinaBatch]:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self) -> DataLoader[RetinaBatch]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def cal_dataloader(self) -> DataLoader[RetinaBatch]:
        return DataLoader(
            self.cal_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> DataLoader[RetinaBatch]:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
