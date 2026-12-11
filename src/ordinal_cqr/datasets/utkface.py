from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as tvf  # pyright: ignore[reportMissingTypeStubs]


class UTKFaceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """UTKFace Dataset for Age Estimation.

    Filenames are formatted as: ``[age]_[gender]_[race]_[date].jpg``.
    Emits canonical ``(X, Z, Y_ord)`` batches. For continuous mode, ``Z``
    is exact age; for ordinal mode, ``Z = Y_ord``.
    """

    def __init__(
        self,
        data_dir: str,
        image_paths: list[str],
        thresholds: list[float],
        label_type: str = "ordinal",
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.image_paths = image_paths
        self.thresholds = thresholds
        self.label_type = label_type
        self.transform = transform

    def _get_class_idx(self, age: float) -> int:
        """Map continuous age to discrete ordinal bin based on provided thresholds."""
        if age < self.thresholds[0]:
            return 0
        for i in range(len(self.thresholds) - 1):
            if self.thresholds[i] <= age < self.thresholds[i + 1]:
                return i + 1
        return len(self.thresholds)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_name = self.image_paths[idx]
        img_path = self.data_dir / img_name
        age = float(img_name.split("_")[0])

        pil_image = Image.open(img_path).convert("RGB")
        tensor_image = (
            self.transform(pil_image)
            if self.transform is not None
            else tvf.to_tensor(pil_image)  # pyright: ignore[reportUnknownMemberType]
        )

        class_idx = self._get_class_idx(age)
        if self.label_type == "continuous":
            target = torch.tensor(age, dtype=torch.float32)
        elif self.label_type == "ordinal":
            target = torch.tensor(class_idx, dtype=torch.long)
        else:
            raise ValueError(f"Unknown label_type: {self.label_type}")

        # Add dummy time dimension (C, T, H, W) to match model expectations.
        return tensor_image.unsqueeze(1), target, torch.tensor(class_idx, dtype=torch.long)
