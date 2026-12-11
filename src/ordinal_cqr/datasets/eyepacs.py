from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as tvf  # pyright: ignore[reportMissingTypeStubs]


class EyePACSDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """EyePACS Dataset for Diabetic Retinopathy.

    Emits canonical ``(X, Z, Y_ord)`` batches. EyePACS has no separate numeric
    measurement, so continuous mode uses the floating class-index embedding.
    """

    def __init__(
        self,
        data_dir: str,
        image_paths: list[str],
        labels: list[int],
        label_type: str = "ordinal",
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.image_paths = image_paths
        self.labels = labels
        self.label_type = label_type
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_name = self.image_paths[idx]
        img_path = self.data_dir / img_name
        label = self.labels[idx]

        pil_image = Image.open(img_path).convert("RGB")
        tensor_image = (
            self.transform(pil_image)
            if self.transform is not None
            else tvf.to_tensor(pil_image)  # pyright: ignore[reportUnknownMemberType]
        )

        if self.label_type == "continuous":
            target = torch.tensor(float(label), dtype=torch.float32)
        elif self.label_type == "ordinal":
            target = torch.tensor(label, dtype=torch.long)
        else:
            raise ValueError(f"Unknown label_type: {self.label_type}")

        # Add dummy time dimension (C, T, H, W) to match model expectations.
        return tensor_image.unsqueeze(1), target, torch.tensor(label, dtype=torch.long)
