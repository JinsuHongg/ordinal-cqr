import math
from typing import Any

import torch
from torch import nn
from torchvision import models  # pyright: ignore[reportMissingTypeStubs]


def _merge_time_steps(x: torch.Tensor) -> torch.Tensor:
    """Merge temporal and channel dimensions from ``(B, C, T, H, W)`` to ``(B, C*T, H, W)``."""
    b, c, t, h, w = x.shape
    return x.permute(0, 2, 1, 3, 4).contiguous().view(b, c * t, h, w)


class ResNet18Regressor(nn.Module):
    """ResNet18-based regressor for image sequences.

    This model uses a ResNet18 backbone modified to handle multiple time steps
    by merging them into the channel dimension.

    Args:
        in_channels: Number of input channels per time step.
        time_steps: Number of time steps in the input sequence.
        num_classes: Number of output regression values.
        dropout: Dropout probability for the final layer.
        weights: Optional torchvision weights enum member name.

    Attributes:
        resnet: Modified ResNet18 backbone.
        dropout: Dropout layer.
        regressor: Final linear regression layer.
    """

    resnet: nn.Sequential
    dropout: nn.Dropout
    regressor: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 1,
        dropout: float = 0.1,
        weights: str | None = None,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        merged_channels = in_channels * time_steps
        resolved_weights: Any = None
        if weights is not None:
            try:
                resolved_weights = getattr(models.ResNet18_Weights, weights)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
            except AttributeError as error:
                valid = [member.name for member in models.ResNet18_Weights]  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
                raise ValueError(
                    f"Unknown ResNet18 weights {weights!r}; expected DEFAULT or one of {valid}."
                ) from error
            if merged_channels != 3:
                raise ValueError(
                    "Pretrained ResNet18 weights require in_channels * time_steps == 3."
                )

        backbone: Any = models.resnet18(weights=resolved_weights)  # pyright: ignore[reportUnknownMemberType]
        if resolved_weights is None:
            # Preserve the historical randomly initialized input layer exactly.
            backbone.conv1 = nn.Conv2d(
                merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model."""
        features = self.resnet(_merge_time_steps(x))
        features = torch.mean(features, dim=[2, 3])
        features = self.dropout(features)
        output = self.regressor(features)
        return output.squeeze(-1)


class ResNet34Regressor(nn.Module):
    """ResNet34-based regressor for image sequences."""

    resnet: nn.Sequential
    dropout: nn.Dropout
    regressor: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.resnet34(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.conv1 = nn.Conv2d(
            merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model."""
        features = self.resnet(_merge_time_steps(x))
        features = torch.mean(features, dim=[2, 3])
        features = self.dropout(features)
        output = self.regressor(features)
        return output.squeeze(-1)


class ResNet50Regressor(nn.Module):
    """ResNet50-based regressor for image sequences."""

    resnet: nn.Sequential
    dropout: nn.Dropout
    regressor: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.resnet50(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.conv1 = nn.Conv2d(
            merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model."""
        features = self.resnet(_merge_time_steps(x))
        features = torch.mean(features, dim=[2, 3])
        features = self.dropout(features)
        output = self.regressor(features)
        return output.squeeze(-1)


class AlexNetRegressor(nn.Module):
    """AlexNet-based regressor for image sequences."""

    alexnet: nn.Sequential
    dropout: nn.Dropout
    adaptive_pool: nn.AdaptiveAvgPool2d
    regressor: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.alexnet(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.features[0] = nn.Conv2d(
            merged_channels, 64, kernel_size=11, stride=4, padding=2
        )
        self.alexnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.regressor = nn.Linear(9216, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model."""
        batch_size = x.shape[0]
        features = self.alexnet(_merge_time_steps(x))
        features = self.adaptive_pool(features)
        features = features.view(batch_size, -1)
        features = self.dropout(features)
        output = self.regressor(features)
        return output.squeeze(-1)


class MobileNetRegressor(nn.Module):
    """MobileNetV2-based regressor for image sequences."""

    mobilenet: nn.Sequential
    dropout: nn.Dropout
    regressor: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.mobilenet_v2(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.features[0][0] = nn.Conv2d(
            merged_channels, 32, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.mobilenet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(1280, num_classes)


class ResNet18Cls(nn.Module):
    """ResNet18-based classifier for image sequences."""

    resnet: nn.Sequential
    dropout: nn.Dropout
    classifier: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.resnet18(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.conv1 = nn.Conv2d(
            merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the classifier."""
        features = self.resnet(_merge_time_steps(x))
        features = torch.mean(features, dim=[2, 3])
        features = self.dropout(features)
        return self.classifier(features)


class ResNet34Cls(nn.Module):
    """ResNet34-based classifier for image sequences."""

    resnet: nn.Sequential
    dropout: nn.Dropout
    classifier: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.resnet34(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.conv1 = nn.Conv2d(
            merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the classifier."""
        features = self.resnet(_merge_time_steps(x))
        features = torch.mean(features, dim=[2, 3])
        features = self.dropout(features)
        return self.classifier(features)


class ResNet50Cls(nn.Module):
    """ResNet50-based classifier for image sequences."""

    resnet: nn.Sequential
    dropout: nn.Dropout
    classifier: nn.Linear

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.resnet50(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.conv1 = nn.Conv2d(
            merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the classifier."""
        features = self.resnet(_merge_time_steps(x))
        features = torch.mean(features, dim=[2, 3])
        features = self.dropout(features)
        return self.classifier(features)


class ResNet18BinomialCls(nn.Module):
    """ResNet18 classifier using parametric Binomial unimodal logits."""

    resnet: nn.Sequential
    dropout: nn.Dropout
    regressor: nn.Linear
    log_comb: torch.Tensor
    k_vals: torch.Tensor

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.resnet18(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.conv1 = nn.Conv2d(
            merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(512, 1)

        coeffs = [math.log(math.comb(num_classes - 1, k)) for k in range(num_classes)]
        self.register_buffer("log_comb", torch.tensor(coeffs, dtype=torch.float32))

        k_vals = [float(k) for k in range(num_classes)]
        self.register_buffer("k_vals", torch.tensor(k_vals, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass producing Binomial-parameterized class logits."""
        features = self.resnet(_merge_time_steps(x))
        features = torch.mean(features, dim=[2, 3])
        features = self.dropout(features)
        z = self.regressor(features)
        return self.log_comb.unsqueeze(0) + self.k_vals.unsqueeze(0) * z


class COPOCUnimodalHead(nn.Module):
    """Canonical non-parametric COPOC head from Dey et al. (Eq. 5).

    Given an unconstrained ``K``-vector ``eta``, this head creates a
    non-decreasing latent sequence using absolute increments and maps it to
    unimodal logits with the even map ``psi_E(r) = -abs(r)``.  It deliberately
    does not use a parametric Binomial (or other parametric ordinal) family.
    """

    phi_name = "abs"
    psi_even_name = "negative_abs"

    def forward(self, eta: torch.Tensor) -> torch.Tensor:
        """Transform unconstrained scores into unimodal logits."""
        if eta.ndim != 2:
            raise ValueError("COPOC head expects a [batch_size, num_classes] tensor.")
        # Eq. (5): v_1 = eta_1 and v_k = |eta_k| for k >= 2.
        v = torch.cat((eta[:, :1], eta[:, 1:].abs()), dim=1)
        # Eq. (5): r_k = sum_{j<=k} v_j and z_k = -|r_k|.
        return -torch.cumsum(v, dim=1).abs()


def is_unimodal_probabilities(
    probs: torch.Tensor, tolerance: float = 1e-6
) -> torch.Tensor:
    """Return one Boolean value per row indicating discrete unimodality."""
    if probs.ndim != 2:
        raise ValueError("Expected probabilities with shape [batch_size, num_classes].")
    if probs.shape[1] <= 2:
        return torch.ones(probs.shape[0], dtype=torch.bool, device=probs.device)
    mode = probs.argmax(dim=1, keepdim=True)
    diffs = probs[:, 1:] - probs[:, :-1]
    boundaries = torch.arange(probs.shape[1] - 1, device=probs.device).unsqueeze(0)
    increasing = boundaries < mode
    decreasing = boundaries >= mode
    return (
        (~increasing | (diffs >= -tolerance)) & (~decreasing | (diffs <= tolerance))
    ).all(dim=1)


class ResNet18COPOC(nn.Module):
    """ResNet-18 with the canonical non-parametric COPOC Eq. (5) head."""

    resnet: nn.Sequential
    dropout: nn.Dropout
    latent: nn.Linear
    unimodal_head: COPOCUnimodalHead

    def __init__(
        self,
        in_channels: int = 3,
        time_steps: int = 1,
        num_classes: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        backbone: Any = models.resnet18(weights=None)  # pyright: ignore[reportUnknownMemberType]
        merged_channels = in_channels * time_steps
        backbone.conv1 = nn.Conv2d(
            merged_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.resnet = nn.Sequential(*list(backbone.children())[:-1])
        self.dropout = nn.Dropout(dropout)
        self.latent = nn.Linear(512, num_classes)
        self.unimodal_head = COPOCUnimodalHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass producing unimodal class logits."""
        features = torch.mean(self.resnet(_merge_time_steps(x)), dim=[2, 3])
        eta = self.latent(self.dropout(features))
        return self.unimodal_head(eta)
