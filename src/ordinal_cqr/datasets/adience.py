from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as tvf  # pyright: ignore[reportMissingTypeStubs]

if TYPE_CHECKING:
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs]


class AdienceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Adience Age Dataset."""

    def __init__(
        self,
        data_df: pd.DataFrame,
        image_dir: str,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        label_type: str = "ordinal",
    ) -> None:
        self.data_df = data_df
        self.image_dir = image_dir
        self.transform = transform
        self.label_type = label_type

    def __len__(self) -> int:
        return len(self.data_df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = cast(Any, self.data_df).iloc[idx]
        img_path = os.path.join(self.image_dir, str(row["image_path"]))

        try:
            pil_image = Image.open(img_path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to load image: {img_path}") from exc

        tensor_image = (
            self.transform(pil_image)
            if self.transform is not None
            else tvf.to_tensor(pil_image)  # pyright: ignore[reportUnknownMemberType]
        )
        ordinal_label = torch.tensor(int(row["label"]), dtype=torch.long)

        if self.label_type == "continuous":
            target = torch.tensor(float(row["continuous_label"]), dtype=torch.float32)
        else:
            target = ordinal_label

        # Add dummy time dimension (C, T, H, W) to match model expectations.
        return tensor_image.unsqueeze(1), target, ordinal_label
