from __future__ import annotations

import os
from typing import Any, cast

import lightning as L
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import torch
from loguru import logger as lgr_logger
from sklearn import model_selection  # pyright: ignore[reportMissingTypeStubs]
from torch.utils.data import DataLoader
from torchvision import transforms  # pyright: ignore[reportMissingTypeStubs]

from ..datasets.adience import AdienceDataset

VALID_AGES = [
    "(0, 2)",
    "(4, 6)",
    "(8, 12)",
    "(15, 20)",
    "(25, 32)",
    "(38, 43)",
    "(48, 53)",
    "(60, 100)",
]
AGE_TO_ORDINAL = {k: v for v, k in enumerate(VALID_AGES)}
AGE_TO_CONTINUOUS = {
    "(0, 2)": 1.0,
    "(4, 6)": 5.0,
    "(8, 12)": 10.0,
    "(15, 20)": 17.5,
    "(25, 32)": 28.5,
    "(38, 43)": 40.5,
    "(48, 53)": 50.5,
    "(60, 100)": 65.0,
}

AdienceBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class AdienceDataModule(L.LightningDataModule):
    """LightningDataModule for the Adience ordinal age benchmark."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    cal_df: pd.DataFrame
    test_df: pd.DataFrame
    train_dataset: AdienceDataset
    val_dataset: AdienceDataset
    cal_dataset: AdienceDataset
    test_dataset: AdienceDataset

    def __init__(
        self,
        data_dir: str = "./data/adience",
        batch_size: int = 32,
        label_type: str = "ordinal",
        num_workers: int = 4,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.label_type = label_type
        self.num_workers = num_workers

        self.transform_train = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
            [
                transforms.Resize((224, 224)),  # pyright: ignore[reportUnknownMemberType]
                transforms.RandomHorizontalFlip(),  # pyright: ignore[reportUnknownMemberType]
                transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),  # pyright: ignore[reportUnknownMemberType]
            ]
        )

        self.transform_eval = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
            [
                transforms.Resize((224, 224)),  # pyright: ignore[reportUnknownMemberType]
                transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),  # pyright: ignore[reportUnknownMemberType]
            ]
        )

    def setup(self, stage: str | None = None) -> None:
        """Load fold metadata and build train/val/cal/test splits."""
        lgr_logger.info("Setting up Adience dataset...")
        dfs: list[pd.DataFrame] = []
        for fold in range(5):
            fold_file = os.path.join(self.data_dir, f"fold_{fold}_data.txt")
            if not os.path.exists(fold_file):
                raise FileNotFoundError(f"Missing fold file: {fold_file}")
            dfs.append(cast(pd.DataFrame, cast(Any, pd).read_csv(fold_file, sep="\t")))

        full_df = cast(pd.DataFrame, cast(Any, pd).concat(dfs, ignore_index=True))
        full_df = cast(
            pd.DataFrame,
            cast(Any, full_df).dropna(subset=["age", "user_id", "face_id", "original_image"]),
        )
        age_series = cast(Any, full_df["age"]).astype(str).str.strip()
        full_df["age"] = age_series
        full_df = cast(pd.DataFrame, cast(Any, full_df[age_series.isin(VALID_AGES)]).copy())

        full_df["image_path"] = [
            f"faces/{row['user_id']}/coarse_tilt_aligned_face.{row['face_id']}.{row['original_image']}"
            for _, row in cast(Any, full_df).iterrows()
        ]
        full_df["label"] = cast(Any, full_df["age"]).map(AGE_TO_ORDINAL)
        full_df["continuous_label"] = cast(Any, full_df["age"]).map(AGE_TO_CONTINUOUS)

        valid_rows: list[Any] = [
            row
            for _, row in cast(Any, full_df).iterrows()
            if os.path.exists(os.path.join(self.data_dir, str(row["image_path"])))
        ]
        full_df = pd.DataFrame(valid_rows)
        lgr_logger.info(
            f"Loaded {len(full_df)} valid Adience samples matching canonical age brackets."
        )

        train_cal, val_test = cast(
            tuple[pd.DataFrame, pd.DataFrame],
            cast(Any, model_selection).train_test_split(
                full_df, test_size=0.20, stratify=full_df["label"], random_state=42
            ),
        )
        self.val_df, self.test_df = cast(
            tuple[pd.DataFrame, pd.DataFrame],
            cast(Any, model_selection).train_test_split(
                val_test, test_size=0.50, stratify=val_test["label"], random_state=42
            ),
        )
        self.train_df, self.cal_df = cast(
            tuple[pd.DataFrame, pd.DataFrame],
            cast(Any, model_selection).train_test_split(
                train_cal, test_size=0.25, stratify=train_cal["label"], random_state=42
            ),
        )

        self.train_dataset = AdienceDataset(
            self.train_df,
            self.data_dir,
            transform=self.transform_train,
            label_type=self.label_type,
        )
        self.val_dataset = AdienceDataset(
            self.val_df,
            self.data_dir,
            transform=self.transform_eval,
            label_type=self.label_type,
        )
        self.cal_dataset = AdienceDataset(
            self.cal_df,
            self.data_dir,
            transform=self.transform_eval,
            label_type=self.label_type,
        )
        self.test_dataset = AdienceDataset(
            self.test_df,
            self.data_dir,
            transform=self.transform_eval,
            label_type=self.label_type,
        )

    def train_dataloader(self) -> DataLoader[AdienceBatch]:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self) -> DataLoader[AdienceBatch]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> DataLoader[AdienceBatch]:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def cal_dataloader(self) -> DataLoader[AdienceBatch]:
        return DataLoader(
            self.cal_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
