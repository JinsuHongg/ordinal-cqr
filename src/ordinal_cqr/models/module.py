from collections.abc import Mapping
from typing import Any, cast

import torch
from loguru import logger as lgr_logger
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torchmetrics.regression import R2Score

from ..metrics.classification_metrics import MultiClassClassificationMetrics
from ..metrics.regression_metrics import PerClassQRValidationMetrics
from ..utils.losses import PinballLoss
from .backbone import (
    ResNet18BinomialCls,
    ResNet18Cls,
    ResNet18COPOC,
    ResNet18Regressor,
    ResNet34Cls,
    ResNet34Regressor,
    ResNet50Cls,
)
from .base import BaseModule

ConfigDict = DictConfig | Mapping[str, Any]


def _to_plain_dict(config: ConfigDict | None) -> dict[str, Any]:
    """Convert an OmegaConf or mapping configuration into a plain dict."""
    if config is None:
        return {}
    if isinstance(config, DictConfig):
        resolved = OmegaConf.to_container(config, resolve=True)
        return cast(dict[str, Any], resolved) if isinstance(resolved, dict) else {}
    return dict(config)


class ResNetMCD(BaseModule):
    """ResNet with Monte Carlo Dropout for uncertainty estimation."""

    base_model: nn.Module
    loss_fn: nn.Module

    def __init__(
        self,
        model_type: str,
        module_dict: ConfigDict,
        base_model_dict: ConfigDict,
        loss_type: str,
        optimizer_dict: ConfigDict,
        scheduler_dict: ConfigDict,
    ) -> None:
        super().__init__(optimizer_dict=optimizer_dict, scheduler_dict=scheduler_dict)
        self.save_hyperparameters()
        mod_cfg = _to_plain_dict(module_dict)
        base_cfg = _to_plain_dict(base_model_dict)
        self.num_forwards = int(mod_cfg.get("num_forwards", 100))

        match model_type:
            case "resnet34":
                self.base_model = ResNet34Regressor(
                    in_channels=int(base_cfg["in_channels"]),
                    time_steps=int(base_cfg["time_steps"]),
                    num_classes=1,
                    dropout=float(base_cfg["p_drop"]),
                )
            case "resnet18":
                self.base_model = ResNet18Regressor(
                    in_channels=int(base_cfg["in_channels"]),
                    time_steps=int(base_cfg["time_steps"]),
                    num_classes=1,
                    dropout=float(base_cfg["p_drop"]),
                )
            case _:
                raise ValueError(f"Unsupported model_type: {model_type}")

        match loss_type:
            case "mse":
                self.loss_fn = nn.MSELoss()
            case _:
                raise ValueError(f"Unsupported loss_type: {loss_type}")

        self.train_r2 = R2Score()
        self.val_r2 = R2Score()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model."""
        return cast(torch.Tensor, self.base_model(x))

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Custom prediction step for MC Dropout."""
        x = batch[0]
        self.base_model.train()
        for module in self.base_model.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                module.eval()

        mc_samples: list[torch.Tensor] = []
        for _ in range(self.num_forwards):
            with torch.no_grad():
                mc_samples.append(cast(torch.Tensor, self.base_model(x)))

        stacked = torch.stack(mc_samples)
        return {
            "mean": stacked.mean(dim=0),
            "std": stacked.std(dim=0),
        }

    def training_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Compute training loss and update R2."""
        x, y = batch[0], batch[1]
        y_hat = self(x)
        loss = cast(torch.Tensor, self.loss_fn(y_hat.view(-1), y))
        self.train_r2(y_hat, y)
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        self.log("train_r2", self.train_r2, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Compute validation loss and update R2."""
        x, y = batch[0], batch[1]
        y_hat = self(x)
        loss = cast(torch.Tensor, self.loss_fn(y_hat.view(-1), y))
        self.val_r2(y_hat, y)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        self.log("val_r2", self.val_r2, on_step=False, on_epoch=True, prog_bar=True)
        return loss


class ResNetQR(BaseModule):
    """ResNet with Quantile Regression for uncertainty estimation."""

    base_model: nn.Module
    quantiles: list[float]
    validation_diagnostics: PerClassQRValidationMetrics | None

    def __init__(
        self,
        model_type: str,
        base_model_dict: ConfigDict,
        optimizer_dict: ConfigDict,
        scheduler_dict: ConfigDict,
        module_dict: ConfigDict,
    ) -> None:
        super().__init__(optimizer_dict=optimizer_dict, scheduler_dict=scheduler_dict)
        self.save_hyperparameters()
        mod_cfg = _to_plain_dict(module_dict)
        base_cfg = _to_plain_dict(base_model_dict)

        raw_quantiles = cast(list[Any], mod_cfg.get("quantiles", [0.025, 0.5, 0.975]))
        self.quantiles = [float(q) for q in raw_quantiles]
        self.loss_fn = PinballLoss(quantiles=self.quantiles)

        diagnostics = cast(dict[str, Any], mod_cfg.get("validation_diagnostics") or {})
        self.validation_diagnostics = None
        if bool(diagnostics.get("enabled", False)):
            self.validation_diagnostics = PerClassQRValidationMetrics(
                quantiles=self.quantiles,
                num_classes=int(diagnostics["num_classes"]),
            )

        try:
            self.median_idx = self.quantiles.index(0.5)
        except ValueError:
            self.median_idx = len(self.quantiles) // 2
            lgr_logger.warning(
                f"0.5 quantile not found. Using index {self.median_idx} for R2."
            )

        self.train_r2 = R2Score()
        self.val_r2 = R2Score()

        weights_raw = base_cfg.get("weights")
        weights = str(weights_raw) if weights_raw is not None else None
        match model_type:
            case "resnet34":
                self.base_model = ResNet34Regressor(
                    in_channels=int(base_cfg["in_channels"]),
                    time_steps=int(base_cfg["time_steps"]),
                    num_classes=len(self.quantiles),
                    dropout=float(base_cfg["p_drop"]),
                )
            case "resnet18":
                self.base_model = ResNet18Regressor(
                    in_channels=int(base_cfg["in_channels"]),
                    time_steps=int(base_cfg["time_steps"]),
                    num_classes=len(self.quantiles),
                    dropout=float(base_cfg["p_drop"]),
                    weights=weights,
                )
            case _:
                raise ValueError(f"Unsupported model_type: {model_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass producing quantile predictions."""
        return cast(torch.Tensor, self.base_model(x))

    def training_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Compute pinball loss and training R2."""
        x, z = batch[0], batch[1]
        preds = self(x)
        z = z.view(-1).to(dtype=preds.dtype)
        loss = self.loss_fn(preds, z)
        self.train_r2(preds[:, self.median_idx], z)
        self.log("train_r2", self.train_r2, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Compute validation pinball loss, R2, and optional per-class diagnostics."""
        x, z = batch[0], batch[1]
        preds = self(x)
        z = z.view(-1).to(dtype=preds.dtype)
        loss = self.loss_fn(preds, z)
        self.val_r2(preds[:, self.median_idx], z)
        if self.validation_diagnostics is not None:
            if len(batch) < 3:
                raise ValueError(
                    "Per-class QR validation diagnostics require (X, Z, Y_ord) batches."
                )
            self.validation_diagnostics.update(preds, z, batch[2])
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        self.log("val_r2", self.val_r2, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        """Log per-class QR validation diagnostics if enabled."""
        if self.validation_diagnostics is None:
            return
        metrics = self.validation_diagnostics.compute()
        logged: dict[str, torch.Tensor] = {
            "val_pinball_macro": metrics["macro_pinball"],
            "val_pinball_worst_class": metrics["worst_class_pinball"],
        }
        for class_id in range(self.validation_diagnostics.num_classes):
            logged[f"val_class_{class_id}_raw_coverage"] = metrics[
                "per_class_coverage"
            ][class_id]
            logged[f"val_class_{class_id}_raw_width"] = metrics["per_class_width"][
                class_id
            ]
            for quantile_idx, quantile in enumerate(self.quantiles):
                quantile_name = str(quantile).replace(".", "p")
                logged[f"val_class_{class_id}_q{quantile_name}_pinball"] = metrics[
                    "per_class_pinball"
                ][class_id, quantile_idx]
        self.log_dict(logged, on_step=False, on_epoch=True, sync_dist=False)
        self.validation_diagnostics.reset()

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Return a mapping from quantile labels to predicted tensors."""
        x = batch[0]
        preds = self(x)
        return {str(q): preds[:, i] for i, q in enumerate(self.quantiles)}


class ResNetCls(BaseModule):
    """ResNet for classification."""

    base_model: nn.Module
    class_weights: torch.Tensor

    def __init__(
        self,
        model_type: str,
        base_model_dict: ConfigDict,
        optimizer_dict: ConfigDict,
        scheduler_dict: ConfigDict,
        loss_dict: ConfigDict | None = None,
    ) -> None:
        super().__init__(optimizer_dict=optimizer_dict, scheduler_dict=scheduler_dict)
        self.save_hyperparameters()
        base_cfg = _to_plain_dict(base_model_dict)
        loss_cfg = _to_plain_dict(loss_dict)

        if "class_weights" in loss_cfg:
            weights = torch.tensor(
                cast(list[float], loss_cfg["class_weights"]), dtype=torch.float
            )
            self.register_buffer("class_weights", weights)
            self.loss_fn = nn.CrossEntropyLoss(weight=weights)
        else:
            self.loss_fn = nn.CrossEntropyLoss()

        num_classes = int(base_cfg["num_classes"])
        self.val_metrics = MultiClassClassificationMetrics(num_classes=num_classes)
        self.train_metrics = MultiClassClassificationMetrics(num_classes=num_classes)
        self.test_metrics = MultiClassClassificationMetrics(num_classes=num_classes)

        in_channels = int(base_cfg["in_channels"])
        time_steps = int(base_cfg["time_steps"])
        dropout = float(base_cfg["p_drop"])

        match model_type:
            case "resnet18_copoc":
                self.base_model = ResNet18COPOC(
                    in_channels=in_channels,
                    time_steps=time_steps,
                    num_classes=num_classes,
                    dropout=dropout,
                )
            case "resnet18_binomial":
                self.base_model = ResNet18BinomialCls(
                    in_channels=in_channels,
                    time_steps=time_steps,
                    num_classes=num_classes,
                    dropout=dropout,
                )
            case "resnet18":
                self.base_model = ResNet18Cls(
                    in_channels=in_channels,
                    time_steps=time_steps,
                    num_classes=num_classes,
                    dropout=dropout,
                )
            case "resnet34":
                self.base_model = ResNet34Cls(
                    in_channels=in_channels,
                    time_steps=time_steps,
                    num_classes=num_classes,
                    dropout=dropout,
                )
            case "resnet50":
                self.base_model = ResNet50Cls(
                    in_channels=in_channels,
                    time_steps=time_steps,
                    num_classes=num_classes,
                    dropout=dropout,
                )
            case _:
                raise ValueError(f"Unsupported model_type: {model_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass producing class logits."""
        return cast(torch.Tensor, self.base_model(x))

    def training_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Compute training cross-entropy loss and update metrics."""
        x, y = batch[0], batch[1]
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.train_metrics.update(logits, y)
        self.log(
            "train_loss", loss, prog_bar=True, sync_dist=True, on_step=True, on_epoch=True
        )
        return loss

    def on_train_epoch_end(self) -> None:
        """Log and reset training classification metrics."""
        metrics = self.train_metrics.compute()
        self.log_dict(
            {f"train_{k}": v for k, v in metrics.items()}, prog_bar=True, sync_dist=True
        )
        self.train_metrics.reset()

    def validation_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Compute validation cross-entropy loss and update metrics."""
        x, y = batch[0], batch[1]
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.val_metrics.update(logits, y)
        self.log(
            "val_loss", loss, prog_bar=True, sync_dist=True, on_step=False, on_epoch=True
        )
        return loss

    def on_validation_epoch_end(self) -> None:
        """Log and reset validation classification metrics."""
        metrics = self.val_metrics.compute()
        self.log_dict(
            {f"val_{k}": v for k, v in metrics.items()}, prog_bar=True, sync_dist=True
        )
        self.val_metrics.reset()

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        """Compute test cross-entropy loss and update metrics."""
        x, y = batch[0], batch[1]
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.test_metrics.update(logits, y)
        self.log(
            "test_loss", loss, prog_bar=True, sync_dist=True, on_step=False, on_epoch=True
        )
        return loss

    def on_test_epoch_end(self) -> None:
        """Log and reset test classification metrics."""
        metrics = self.test_metrics.compute()
        self.log_dict(
            {f"test_{k}": v for k, v in metrics.items()}, prog_bar=True, sync_dist=True
        )
        self.test_metrics.reset()
