import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import lightning as L
import numpy as np
import torch
import torch.utils.data
from loguru import logger as lgr_logger
from torch import nn
from torch.utils.data import DataLoader

from ..metrics.classification_metrics import ClassificationUQMetrics, OrdinalCQRMetrics
from ..models.backbone import is_unimodal_probabilities

try:
    from laplace import Laplace  # pyright: ignore[reportUnknownVariableType]
except ModuleNotFoundError:  # Optional dependency for Laplace-only wrappers.
    Laplace = None


@dataclass(frozen=True)
class OrdinalCQRCalibrationMetadata:
    """Exact tensor-backed state produced by Mondrian OCQR calibration."""

    counts: torch.Tensor
    requested_ranks: torch.Tensor
    corrections: torch.Tensor
    supported: torch.Tensor
    empty: torch.Tensor
    rank_attainable: torch.Tensor
    score_min: torch.Tensor
    score_max: torch.Tensor
    tie_counts: torch.Tensor

    def to_class_records(self, class_names: list[str]) -> list[dict[str, Any]]:
        """Convert metadata to strict-JSON-safe per-class records."""
        counts = [int(v.item()) for v in self.counts.detach().cpu()]
        ranks = [int(v.item()) for v in self.requested_ranks.detach().cpu()]
        corrections = [float(v.item()) for v in self.corrections.detach().cpu()]
        supported = [bool(v.item()) for v in self.supported.detach().cpu()]
        empty = [bool(v.item()) for v in self.empty.detach().cpu()]
        attainable = [bool(v.item()) for v in self.rank_attainable.detach().cpu()]
        score_mins = [float(v.item()) for v in self.score_min.detach().cpu()]
        score_maxs = [float(v.item()) for v in self.score_max.detach().cpu()]
        ties = [int(v.item()) for v in self.tie_counts.detach().cpu()]
        if len(class_names) != len(counts):
            raise ValueError("class_names length must match calibration metadata.")

        records: list[dict[str, Any]] = []
        for class_id, class_name in enumerate(class_names):
            correction = float(corrections[class_id])
            score_min = float(score_mins[class_id])
            score_max = float(score_maxs[class_id])
            records.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "n_k": int(counts[class_id]),
                    "requested_rank": int(ranks[class_id]),
                    "rank_attainable": bool(attainable[class_id]),
                    "supported": bool(supported[class_id]),
                    "empty": bool(empty[class_id]),
                    "q_hat": correction if math.isfinite(correction) else None,
                    "q_hat_is_infinite": math.isinf(correction),
                    "score_min": score_min if math.isfinite(score_min) else None,
                    "score_max": score_max if math.isfinite(score_max) else None,
                    "tie_count": int(ties[class_id]),
                }
            )
        return records


class SafeLaplaceModel(nn.Module):
    """A lightweight adapter to decouple standard PyTorch nn.Module architectures
    from PyTorch Lightning structural hooks.

    The laplace-torch library inspects model parameter structures and forward signatures.
    Passing a raw LightningModule container directly can trigger attribute routing
    conflicts during Kronecker-factored Hessian matrix computation.
    """

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.backbone = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.backbone(x))


class LaplaceWrapper(L.LightningModule):
    """Laplace Approximation wrapper for epistemic uncertainty quantification.

    Estimates a post-hoc Gaussian posterior over network weights by fitting
    the curvature (Hessian) on a calibration subset.

    Attributes:
        base_model (nn.Module): The underlying pre-trained model.
        subset_size (int): Max number of samples for Hessian matrix construction.
        alpha (float): Target miscoverage rate.
        la (Optional[Laplace]): Fitted Laplace approximation instance.
    """

    base_model: nn.Module
    alpha: float

    def __init__(
        self,
        trained_model: nn.Module,
        subset_size: int = 2000,
        alpha: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.subset_size = subset_size
        self.alpha = alpha
        self.la: Any = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard deterministic forward pass using MAP point estimates."""
        return cast(torch.Tensor, self.base_model(x))

    def fit_laplace(self, train_dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Fits the Laplace Approximation post-hoc on a data subset."""
        lgr_logger.info("Initializing post-hoc Laplace Approximation fitting...")
        if Laplace is None:
            raise RuntimeError("laplace-torch is required for LaplaceWrapper.")

        # Extract the raw nn.Module from the Lightning container
        raw_model = cast(nn.Module, getattr(self.base_model, "base_model", self.base_model))
        safe_model = SafeLaplaceModel(raw_model).to(self.device)
        safe_model.eval()

        # Initialize Last-Layer Laplace Approximation (LLLA)
        self.la = Laplace(
            safe_model,
            likelihood="regression",
            subset_of_weights="last_layer",
            hessian_structure="kron",
        )

        x_collect: list[torch.Tensor] = []
        y_collect: list[torch.Tensor] = []
        count = 0

        with torch.no_grad():
            for batch in train_dataloader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                x_collect.append(x)
                y_collect.append(y)
                count += x.size(0)
                if count >= self.subset_size:
                    break

        x_subset = torch.cat(x_collect, dim=0)[: self.subset_size]
        y_subset = torch.cat(y_collect, dim=0)[: self.subset_size]

        # Ensure target tensor is 2D for regression likelihood format: [N, 1]
        if y_subset.ndim == 1:
            y_subset = y_subset.unsqueeze(-1)

        dataset = torch.utils.data.TensorDataset(x_subset, y_subset)
        loader = DataLoader(dataset, batch_size=128, shuffle=True)

        self.la.fit(loader)
        self.la.optimize_prior_precision(method="marglik")
        lgr_logger.info("Laplace Approximation Hessian fitting completed successfully.")

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Returns predictive mean and epistemic + aleatoric standard deviation."""
        if self.la is None:
            raise RuntimeError(
                "Fatal Error: You must execute .fit_laplace() prior to inference!"
            )

        x = batch[0]
        f_mean, f_var = self.la(x)

        # Incorporate learned observational noise sigma^2 into total variance
        sigma_noise = self.la.sigma_noise.item()
        total_std = torch.sqrt(f_var + (sigma_noise**2)).squeeze(-1)
        f_mean = f_mean.squeeze(-1)

        return {
            "mean": f_mean,
            "std": total_std,
        }


class OrdinalCQRWrapper(L.LightningModule):
    """Ordinal Conformalized Quantile Regression (OrdinalCQR) wrapper.

    Bridges continuous regression intervals [L, U] to discrete ordinal classes
    by evaluating interval intersection against continuous class thresholds.
    """

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    threshold_tensor: torch.Tensor
    q_hat: torch.Tensor
    q_hats: torch.Tensor
    class_supported: torch.Tensor
    calibration_counts: torch.Tensor
    calibration_ranks: torch.Tensor
    calibration_empty: torch.Tensor
    calibration_rank_attainable: torch.Tensor
    calibration_score_min: torch.Tensor
    calibration_score_max: torch.Tensor
    calibration_tie_counts: torch.Tensor
    calibration_complete: torch.Tensor
    pooled_calibration_count: torch.Tensor
    pooled_calibration_rank: torch.Tensor
    pooled_calibration_rank_attainable: torch.Tensor
    pooled_calibration_score_min: torch.Tensor
    pooled_calibration_score_max: torch.Tensor
    pooled_calibration_tie_count: torch.Tensor
    test_uq_metrics: OrdinalCQRMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int,
        class_mapping: dict[str, int],
        thresholds: list[float],
        alpha: float = 0.1,
        class_wise: bool = False,
        lower_idx: int = 0,
        upper_idx: int = -1,
        allow_derived_labels: bool = False,
        apply_empty_set_fallback: bool = True,
        enforce_ordinal_hull: bool = True,
        clip_corrections_nonnegative: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        if num_classes < 1:
            raise ValueError("num_classes must be positive.")
        if len(thresholds) != num_classes - 1:
            raise ValueError(
                "OrdinalCQR requires exactly num_classes - 1 thresholds."
            )
        if not all(np.isfinite(threshold) for threshold in thresholds):
            raise ValueError("OrdinalCQR thresholds must be finite.")
        if any(left >= right for left, right in pairwise(thresholds)):
            raise ValueError("OrdinalCQR thresholds must be strictly increasing.")
        if sorted(class_mapping.values()) != list(range(num_classes)):
            raise ValueError("class_mapping values must be exactly 0..num_classes-1.")

        self.base_model = trained_model
        self.alpha = alpha
        self.lower_idx = lower_idx
        self.upper_idx = upper_idx
        self.class_mapping = dict(class_mapping)
        self.class_names = [
            next(name for name, index in class_mapping.items() if index == class_index)
            for class_index in range(num_classes)
        ]
        self.num_classes = num_classes
        self.thresholds = list(thresholds)
        self.register_buffer(
            "threshold_tensor", torch.tensor(thresholds, dtype=torch.float32)
        )

        self.class_wise = class_wise
        self.allow_derived_labels = allow_derived_labels
        self.apply_empty_set_fallback = apply_empty_set_fallback
        self.enforce_ordinal_hull = enforce_ordinal_hull
        self.clip_corrections_nonnegative = clip_corrections_nonnegative

        # An unsupported class must be conservative: +inf makes that candidate
        # always eligible instead of silently assigning an anti-conservative zero.
        self.register_buffer(
            "q_hats", torch.full((num_classes,), float("inf"), dtype=torch.float32)
        )
        self.register_buffer(
            "class_supported", torch.zeros(num_classes, dtype=torch.bool)
        )
        self.register_buffer(
            "calibration_counts", torch.zeros(num_classes, dtype=torch.long)
        )
        self.register_buffer(
            "calibration_ranks", torch.zeros(num_classes, dtype=torch.long)
        )
        self.register_buffer(
            "calibration_empty", torch.ones(num_classes, dtype=torch.bool)
        )
        self.register_buffer(
            "calibration_rank_attainable",
            torch.zeros(num_classes, dtype=torch.bool),
        )
        self.register_buffer(
            "calibration_score_min",
            torch.full((num_classes,), torch.nan, dtype=torch.float32),
        )
        self.register_buffer(
            "calibration_score_max",
            torch.full((num_classes,), torch.nan, dtype=torch.float32),
        )
        self.register_buffer(
            "calibration_tie_counts", torch.zeros(num_classes, dtype=torch.long)
        )
        self.register_buffer(
            "calibration_complete", torch.tensor(False, dtype=torch.bool)
        )
        self.register_buffer("q_hat", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("pooled_calibration_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("pooled_calibration_rank", torch.tensor(0, dtype=torch.long))
        self.register_buffer("pooled_calibration_rank_attainable", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("pooled_calibration_score_min", torch.tensor(torch.nan, dtype=torch.float32))
        self.register_buffer("pooled_calibration_score_max", torch.tensor(torch.nan, dtype=torch.float32))
        self.register_buffer("pooled_calibration_tie_count", torch.tensor(0, dtype=torch.long))
        self.test_uq_metrics = OrdinalCQRMetrics(num_classes=num_classes)
        self.evaluation_metrics: dict[str, torch.Tensor] | None = None

    def _class_indices(self, values: torch.Tensor) -> torch.Tensor:
        """Map continuous values to ordinal bins without device synchronization."""
        comparison_dtype = (
            torch.promote_types(values.dtype, self.threshold_tensor.dtype)
            if values.is_floating_point()
            else self.threshold_tensor.dtype
        )
        return torch.bucketize(
            values.to(dtype=comparison_dtype).contiguous(),
            self.threshold_tensor.to(device=values.device, dtype=comparison_dtype),
            right=True,
        )

    def _unpack_ordinal_batch(
        self, batch: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return canonical ``(X, Z, Y_ord)`` tensors.

        Two-item class-only batches are supported only through the explicit
        ``allow_derived_labels`` compatibility option.
        """
        if len(batch) < 2:
            raise ValueError("OrdinalCQR batches must contain at least (X, Z).")
        x, z = batch[0], batch[1]
        z_flat = z.view(-1)
        if len(batch) >= 3:
            y_ord = batch[2].view(-1)
        elif self.allow_derived_labels:
            y_ord = self._class_indices(z_flat)
        else:
            raise ValueError(
                "OrdinalCQR requires (X, Z, Y_ord); set allow_derived_labels=True "
                "only for a documented class-only derived-label interface."
            )
        if z_flat.numel() != y_ord.numel():
            raise ValueError("Z and Y_ord must contain the same number of samples.")
        return x, z_flat, y_ord

    def _validate_targets(
        self, z: torch.Tensor, y_ord: torch.Tensor
    ) -> torch.Tensor:
        """Validate finite targets, ordinal labels, and target/bin consistency."""
        torch._assert_async(torch.isfinite(z).all(), "OrdinalCQR Z must be finite.")  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
        if y_ord.is_floating_point():
            torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                (y_ord == torch.round(y_ord)).all(),
                "OrdinalCQR Y_ord must contain integer-valued labels.",
            )
        y_long = y_ord.to(dtype=torch.long)
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            ((y_long >= 0) & (y_long < self.num_classes)).all(),
            "OrdinalCQR Y_ord labels must be in [0, num_classes).",
        )
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            (self._class_indices(z) == y_long).all(),
            "OrdinalCQR target-label-bin consistency failed.",
        )
        return y_long

    def _ordered_finite_endpoints(
        self, predictions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract, validate, and deterministically order quantile endpoints."""
        raw_lo = predictions[:, self.lower_idx]
        raw_hi = predictions[:, self.upper_idx]
        torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            (torch.isfinite(raw_lo) & torch.isfinite(raw_hi)).all(),
            "OrdinalCQR quantile endpoints must be finite.",
        )
        return torch.minimum(raw_lo, raw_hi), torch.maximum(raw_lo, raw_hi)

    def get_calibration_metadata(self) -> OrdinalCQRCalibrationMetadata:
        """Return exact per-class calibration state as detached tensor copies."""
        if not self.class_wise:
            raise RuntimeError("Per-class metadata requires class_wise=True.")
        if not bool(self.calibration_complete):
            raise RuntimeError("OrdinalCQR must be calibrated before reading metadata.")
        return OrdinalCQRCalibrationMetadata(
            counts=self.calibration_counts.detach().clone(),
            requested_ranks=self.calibration_ranks.detach().clone(),
            corrections=self.q_hats.detach().clone(),
            supported=self.class_supported.detach().clone(),
            empty=self.calibration_empty.detach().clone(),
            rank_attainable=self.calibration_rank_attainable.detach().clone(),
            score_min=self.calibration_score_min.detach().clone(),
            score_max=self.calibration_score_max.detach().clone(),
            tie_counts=self.calibration_tie_counts.detach().clone(),
        )

    def get_prediction_set(
        self,
        L: torch.Tensor,
        U: torch.Tensor,
        target_classes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Construct boolean sets from interval/bin overlap, then take the ordinal hull."""
        del target_classes  # Kept for backward compatibility with the former API.
        return self._ordinal_hull(self._raw_interval_bin_sets(L, U))

    def _raw_interval_bin_sets(
        self, L: torch.Tensor, U: torch.Tensor
    ) -> torch.Tensor:
        """Map numeric intervals to raw ordinal bin-intersection sets."""
        dtype, device = L.dtype, L.device
        thresholds = self.threshold_tensor.to(device=device, dtype=dtype)
        bin_starts = torch.cat((L.new_tensor([-torch.inf]), thresholds))
        bin_ends = torch.cat((thresholds, L.new_tensor([torch.inf])))
        valid_intervals = L <= U
        return (
            valid_intervals[:, None]
            & (L[:, None] < bin_ends)
            & (U[:, None] >= bin_starts)
        )

    def get_evaluation_metrics(self) -> dict[str, torch.Tensor]:
        """Return cached test metrics after ``Trainer.test`` completes."""
        if self.evaluation_metrics is None:
            raise RuntimeError("OrdinalCQR evaluation metrics are not available yet.")
        return {
            name: value.detach().clone()
            for name, value in self.evaluation_metrics.items()
        }

    def _ordinal_hull(self, raw_sets: torch.Tensor) -> torch.Tensor:
        """Canonical fallback followed by ordinal gap filling."""
        fallback_sets = torch.where(
            raw_sets.any(dim=1)[:, None], raw_sets, torch.ones_like(raw_sets)
        )
        return self._fill_ordinal_gaps(fallback_sets)

    def _fill_ordinal_gaps(self, prediction_sets: torch.Tensor) -> torch.Tensor:
        """Fill gaps in nonempty sets while preserving empty rows."""
        active = prediction_sets.any(dim=1)
        left = prediction_sets.to(torch.int64).argmax(dim=1)
        right = (
            self.num_classes
            - 1
            - prediction_sets.flip(dims=(1,)).to(torch.int64).argmax(dim=1)
        )
        class_ids = torch.arange(self.num_classes, device=prediction_sets.device)
        hull = (class_ids[None, :] >= left[:, None]) & (
            class_ids[None, :] <= right[:, None]
        )
        return torch.where(active[:, None], hull, prediction_sets)

    def _postprocess_sets(
        self, raw_sets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply configured empty-set fallback and ordinal-hull policies."""
        fallback_sets = (
            torch.where(
                raw_sets.any(dim=1)[:, None], raw_sets, torch.ones_like(raw_sets)
            )
            if self.apply_empty_set_fallback
            else raw_sets
        )
        final_sets = (
            self._fill_ordinal_gaps(fallback_sets)
            if self.enforce_ordinal_hull
            else fallback_sets
        )
        return fallback_sets, final_sets

    def _effective_corrections(self, corrections: torch.Tensor) -> torch.Tensor:
        """Return calibrated corrections after the configured robustness policy."""
        return (
            corrections.clamp_min(0)
            if self.clip_corrections_nonnegative
            else corrections
        )

    def calibrate(
        self, calibration_dataloader: Iterable[tuple[Any, ...]]
    ) -> None:
        """Executes CQR calibration (Mondrian or Marginal)."""
        lgr_logger.info("Initializing OrdinalCQR Calibration...")
        self.base_model.eval()
        self.calibration_complete.fill_(False)

        score_batches: list[torch.Tensor] = []
        class_batches: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in calibration_dataloader:
                device_batch = tuple(
                    value.to(self.device) if isinstance(value, torch.Tensor) else value
                    for value in batch[:3]
                )
                x, z, y_ord = self._unpack_ordinal_batch(device_batch)
                y_ord = self._validate_targets(z, y_ord)
                preds = cast(torch.Tensor, self.base_model(x))

                pred_lo, pred_hi = self._ordered_finite_endpoints(preds)

                # CQR non-conformity score uses the numeric target Z.
                scores = torch.max(pred_lo - z, z - pred_hi)
                torch._assert_async(  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                    torch.isfinite(scores).all(),
                    "OrdinalCQR nonconformity scores must be finite.",
                )

                score_batches.append(scores)
                if self.class_wise:
                    class_batches.append(y_ord)

        if not score_batches:
            raise ValueError("OrdinalCQR calibration loader produced no samples.")
        all_scores = torch.cat(score_batches)

        if self.class_wise:
            all_classes = torch.cat(class_batches)
            self.class_supported.zero_()
            self.q_hats.fill_(float("inf"))
            self.calibration_score_min.fill_(torch.nan)
            self.calibration_score_max.fill_(torch.nan)
            self.calibration_tie_counts.zero_()
            counts = torch.bincount(all_classes, minlength=self.num_classes)
            ranks = torch.ceil(
                (counts + 1).to(dtype=torch.float64) * (1.0 - self.alpha)
            ).to(dtype=torch.long)
            self.calibration_counts.copy_(counts)
            self.calibration_ranks.copy_(ranks)
            self.calibration_empty.copy_(counts == 0)
            self.calibration_rank_attainable.copy_((counts > 0) & (ranks <= counts))
            for c in range(self.num_classes):
                class_mask = all_classes == c
                class_scores = all_scores[class_mask]
                n = class_scores.numel()
                if n > 0:
                    self.calibration_score_min[c] = class_scores.min()
                    self.calibration_score_max[c] = class_scores.max()
                    requested_rank = int(
                        np.ceil((n + 1) * (1.0 - self.alpha))
                    )
                    safe_rank = min(max(requested_rank, 1), n)
                    if requested_rank <= n:
                        selected_correction = class_scores.kthvalue(safe_rank).values
                        self.q_hats[c] = selected_correction
                        self.class_supported[c] = True
                        self.calibration_tie_counts[c] = (
                            class_scores == selected_correction
                        ).sum()
                    else:
                        lgr_logger.warning(
                            f"Class {self.class_names[c]} has only {n} calibration "
                            "samples, so the nominal conformal rank is unattainable. "
                            "Using an infinite correction."
                        )
                else:
                    lgr_logger.warning(
                        f"Class {self.class_names[c]} has 0 calibration samples. "
                        "Using an infinite correction for conservative candidate inclusion."
                    )

            lgr_logger.info(
                "OrdinalCQR class-wise calibration successfully completed."
            )
            self.calibration_complete.fill_(True)
        else:
            self.calibration_counts.zero_()
            self.calibration_ranks.zero_()
            n = all_scores.numel()
            requested_rank = int(np.ceil((n + 1) * (1.0 - self.alpha)))
            safe_rank = min(max(requested_rank, 1), n)
            self.pooled_calibration_count.fill_(n)
            self.pooled_calibration_rank.fill_(requested_rank)
            self.pooled_calibration_rank_attainable.fill_(requested_rank <= n)
            self.pooled_calibration_score_min.copy_(all_scores.min())
            self.pooled_calibration_score_max.copy_(all_scores.max())
            self.pooled_calibration_tie_count.zero_()
            if requested_rank <= n:
                selected_correction = all_scores.kthvalue(safe_rank).values
                self.q_hat.copy_(selected_correction)
                self.pooled_calibration_tie_count.copy_(
                    (all_scores == selected_correction).sum()
                )
            else:
                self.q_hat.fill_(float("inf"))
                lgr_logger.warning(
                    "The nominal marginal conformal rank is unattainable; using "
                    "an infinite correction."
                )
            self.calibration_complete.fill_(True)
            lgr_logger.info("OrdinalCQR marginal calibration successfully completed.")

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, Any]:
        """Returns CQR interval bounds and mapped ordinal prediction sets."""
        x, z, y_ord = self._unpack_ordinal_batch(batch)
        z = z.to(x.device)
        y_ord = self._validate_targets(z, y_ord.to(x.device))
        preds = cast(torch.Tensor, self.base_model(x))

        pred_lo, pred_hi = self._ordered_finite_endpoints(preds)
        
        if self.class_wise:
            # Invert every true-class Mondrian rule. Candidate k is selected
            # using q_k, after which the ordinal hull guarantees contiguity.
            q_corr = self._effective_corrections(self.q_hats).to(
                dtype=pred_lo.dtype
            )[None, :]
            candidate_lo = pred_lo[:, None] - q_corr
            candidate_hi = pred_hi[:, None] + q_corr
            thresholds = self.threshold_tensor.to(dtype=pred_lo.dtype)
            bin_starts = torch.cat((pred_lo.new_tensor([-torch.inf]), thresholds))
            bin_ends = torch.cat((thresholds, pred_lo.new_tensor([torch.inf])))
            valid_intervals = candidate_lo <= candidate_hi
            raw_sets = (
                valid_intervals
                & (candidate_lo < bin_ends[None, :])
                & (candidate_hi >= bin_starts[None, :])
            )
            fallback_sets, prediction_sets = self._postprocess_sets(raw_sets)
            output_lo = pred_lo
            output_hi = pred_hi
        else:
            q_corr = self._effective_corrections(self.q_hat)
            output_lo = pred_lo - q_corr
            output_hi = pred_hi + q_corr
            raw_sets = self._raw_interval_bin_sets(output_lo, output_hi)
            fallback_sets, prediction_sets = self._postprocess_sets(raw_sets)

        return {
            "lower": output_lo,
            "upper": output_hi,
            "raw_prediction_set": raw_sets,
            "fallback_prediction_set": fallback_sets,
            "prediction_set": prediction_sets,
            "target": y_ord,
            "numeric_target": z,
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, Any]:
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(
            out["raw_prediction_set"],
            out["prediction_set"],
            out["target"],
            fallback_prediction_sets=out["fallback_prediction_set"],
        )
        return out

    def on_test_epoch_end(self) -> None:
        results = self.test_uq_metrics.compute()
        self.evaluation_metrics = {
            name: value.detach().clone() for name, value in results.items()
        }
        scalar_logs = {
            f"test_{name}": value
            for name, value in results.items()
            if value.ndim == 0
        }
        for class_id, class_name in enumerate(self.class_names):
            scalar_logs[f"test_coverage_{class_name}"] = results[
                "per_class_coverage"
            ][class_id]
            scalar_logs[f"test_set_size_{class_name}"] = results[
                "per_class_avg_set_size"
            ][class_id]
        self.log_dict(scalar_logs, prog_bar=True)
        self.test_uq_metrics.reset()


class CPWrapper(L.LightningModule):
    """Split Conformal Prediction wrapper for standard regression models."""

    base_model: nn.Module
    alpha: float
    q_hat: torch.Tensor
    score_metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

    def __init__(
        self,
        trained_model: nn.Module,
        score_type: str = "l1",
        alpha: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.alpha = alpha
        self.score_metric = (
            (lambda y, y_hat: torch.abs(y - y_hat))
            if score_type == "l1"
            else (lambda y, y_hat: torch.square(y - y_hat))
        )
        self.register_buffer("q_hat", torch.tensor(float("inf")))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.base_model(x))

    def calibrate(
        self, calibration_dataloader: Iterable[tuple[torch.Tensor, ...]]
    ) -> None:
        lgr_logger.info("Initializing Regression Split CP Calibration...")
        self.base_model.eval()
        scores: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in calibration_dataloader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                preds = cast(torch.Tensor, self.base_model(x))

                # Enforce 1D tensor view to preserve structural stability during inference
                preds_flat = preds.view(-1)
                y_flat = y.view(-1)
                scores.append(self.score_metric(y_flat, preds_flat))

        all_scores = torch.cat(scores, dim=0)
        n = all_scores.numel()
        q_level = float(min(max(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 0.0), 1.0))
        self.q_hat = torch.quantile(all_scores, q_level)
        lgr_logger.info(f"Calibration completed. Q_hat = {self.q_hat.item():.4f}")

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        x = batch[0]
        preds = cast(torch.Tensor, self.base_model(x)).view(-1)
        return {
            "y_hat": preds,
            "lower": preds - self.q_hat,
            "upper": preds + self.q_hat,
        }


class CQRWrapper(L.LightningModule):
    """Conformalized Quantile Regression (CQR) wrapper."""

    base_model: nn.Module
    alpha: float
    q_hat: torch.Tensor

    def __init__(
        self,
        trained_model: nn.Module,
        alpha: float = 0.1,
        lower_idx: int = 0,
        upper_idx: int = -1,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.alpha = alpha
        self.lower_idx = lower_idx
        self.upper_idx = upper_idx
        self.register_buffer("q_hat", torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using the base model."""
        return cast(torch.Tensor, self.base_model(x))

    def calibrate(
        self, calibration_dataloader: Iterable[tuple[torch.Tensor, ...]]
    ) -> None:
        """Runs calibration to find the scalar 'q_hat' correction factor."""
        lgr_logger.info("Starting CQR Calibration...")
        self.base_model.eval()

        scores: list[torch.Tensor] = []
        device = self.device

        with torch.no_grad():
            for batch in calibration_dataloader:
                x, y = batch[0], batch[1]
                x = x.to(device)
                y = y.to(device)

                preds = cast(torch.Tensor, self.base_model(x))
                y = y.squeeze()
                pred_lo = preds[:, self.lower_idx]
                pred_hi = preds[:, self.upper_idx]
                score = torch.max(pred_lo - y, y - pred_hi)
                scores.append(score)

        all_scores = torch.cat(scores)
        n = len(all_scores)
        q_level = float(min(1.0, max(0.0, np.ceil((n + 1) * (1 - self.alpha)) / n)))
        q_val = torch.quantile(all_scores, q_level)

        self.q_hat = q_val
        lgr_logger.info("CQR Calibration Complete.")
        lgr_logger.info(f"Correction Factor (Q_hat) = {self.q_hat.item():.4f}")
        lgr_logger.info(
            "Logic: Final_Lower = Pred_Lower - Q_hat, Final_Upper = Pred_Upper + Q_hat"
        )

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Returns the Conformalized Quantile Interval."""
        x = batch[0]
        preds = cast(torch.Tensor, self.base_model(x))

        pred_lo = preds[:, self.lower_idx]
        pred_hi = preds[:, self.upper_idx]
        pred_median = preds[:, 1] if preds.shape[1] > 2 else (pred_lo + pred_hi) / 2

        corrected_lo = pred_lo - self.q_hat
        corrected_hi = pred_hi + self.q_hat

        return {
            "median": pred_median,
            "lower": corrected_lo,
            "upper": corrected_hi,
            "raw_lower": pred_lo,
            "raw_upper": pred_hi,
        }


class ClsCPWrapper(L.LightningModule):
    """Conformal Prediction wrapper for Classification (LAC)."""

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    q_hat: torch.Tensor
    q_hats: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.05,
        class_wise: bool = False,
        class_mapping: dict[str, int] | None = None,
        thresholds: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.alpha = alpha
        self.class_wise = class_wise
        self.num_classes = num_classes
        self.class_mapping = class_mapping or {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}
        self.thresholds = thresholds or [2.0, 3.0, 4.0, 5.0]

        if self.class_wise:
            self.register_buffer("q_hats", torch.ones(num_classes) * 1.0)
        else:
            self.register_buffer("q_hat", torch.tensor(1.0))
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

    def _get_class_idx_from_value(self, value: torch.Tensor) -> int:
        v = float(value.item())
        if v < self.thresholds[0]:
            return 0
        for i in range(len(self.thresholds) - 1):
            if self.thresholds[i] <= v < self.thresholds[i + 1]:
                return i + 1
        return len(self.thresholds)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using the base model."""
        return cast(torch.Tensor, self.base_model(x))

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Runs calibration to find the scalar 'q_hat'."""
        lgr_logger.info("Starting Classification CP (LAC) Calibration...")
        self.base_model.eval()
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        device = self.device
        with torch.no_grad():
            for batch in dataloader:
                x, y = batch[0], _classification_labels(batch)
                x, y = x.to(device), y.to(device)
                logits = cast(torch.Tensor, self.base_model(x))
                probs = torch.softmax(logits, dim=1)
                true_probs = probs.gather(1, y.view(-1, 1)).squeeze(1)
                score = 1.0 - true_probs
                scores.append(score)
                labels.append(y)

        all_scores = torch.cat(scores)
        all_labels = torch.cat(labels)

        if self.class_wise:
            for i in range(self.num_classes):
                class_scores = all_scores[all_labels == i]
                self.q_hats[i] = _exact_augmented_quantile(
                    class_scores, self.alpha
                )
                if class_scores.numel() == 0:
                    lgr_logger.warning(f"Class {i} has no samples. Using +inf.")
            lgr_logger.info(f"Calibration Complete. Q_hats = {self.q_hats}")
        else:
            self.q_hat = _exact_augmented_quantile(all_scores, self.alpha)
            lgr_logger.info(f"Calibration Complete. Q_hat = {self.q_hat.item():.4f}")

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Returns the Conformal Prediction Set."""
        x, y = batch[0], _classification_labels(batch)
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=1)

        if self.class_wise:
            prediction_sets = torch.zeros(
                probs.shape, dtype=torch.bool, device=probs.device
            )
            for k in range(self.num_classes):
                prediction_sets[:, k] = probs[:, k] >= (1.0 - self.q_hats[k])
        else:
            prediction_sets = probs >= (1.0 - self.q_hat)

        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=1),
            "target": y,
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        y = batch[1]
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], y)
        return out

    def on_test_epoch_end(self) -> None:
        results = self.test_uq_metrics.compute()
        self.log_dict({f"test_{k}": v for k, v in results.items()}, prog_bar=True)
        self.test_uq_metrics.reset()


class APSWrapper(L.LightningModule):
    """Adaptive Prediction Sets (APS / M-APS) following Romano et al. (2020)."""

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    randomized: bool
    disallow_zero_sets: bool
    q_hat: torch.Tensor
    q_hats: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.05,
        class_wise: bool = False,
        class_mapping: dict[str, int] | None = None,
        thresholds: list[float] | None = None,
        randomized: bool = True,
        disallow_zero_sets: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.alpha = alpha
        self.class_wise = class_wise
        self.num_classes = num_classes
        self.class_mapping = class_mapping or {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}
        self.thresholds = thresholds or [2.0, 3.0, 4.0, 5.0]
        self.randomized = randomized
        self.disallow_zero_sets = disallow_zero_sets
        self._generator: torch.Generator | None = (
            torch.Generator().manual_seed(seed) if seed is not None else None
        )

        if self.class_wise:
            self.register_buffer("q_hats", torch.ones(num_classes) * 1.0)
        else:
            self.register_buffer("q_hat", torch.tensor(1.0))
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

    def _get_class_idx_from_value(self, value: torch.Tensor) -> int:
        v = float(value.item())
        if v < self.thresholds[0]:
            return 0
        for i in range(len(self.thresholds) - 1):
            if self.thresholds[i] <= v < self.thresholds[i + 1]:
                return i + 1
        return len(self.thresholds)

    def _sample_u(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor | None:
        if not self.randomized:
            return None
        if self._generator is not None:
            return torch.rand(
                (batch_size, 1), generator=self._generator, dtype=dtype
            ).to(device)
        return torch.rand((batch_size, 1), dtype=dtype, device=device)

    def _compute_class_aps_scores(self, probs: torch.Tensor) -> torch.Tensor:
        u = self._sample_u(probs.shape[0], probs.dtype, probs.device)
        return _aps_scores(probs, u=u)

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Calibrate APS or Mondrian M-APS threshold(s) from calibration data."""
        lgr_logger.info("Starting APS Calibration...")
        self.base_model.eval()
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        device = self.device
        with torch.no_grad():
            for batch in dataloader:
                x, y = batch[0], _classification_labels(batch)
                x, y = x.to(device), y.to(device)
                logits = cast(torch.Tensor, self.base_model(x))
                probs = torch.softmax(logits, dim=1)
                aps_scores = self._compute_class_aps_scores(probs)
                scores.append(aps_scores.gather(1, y.view(-1, 1)).squeeze(1))
                labels.append(y)

        all_scores = torch.cat(scores)
        all_labels = torch.cat(labels)

        if self.class_wise:
            for i in range(self.num_classes):
                class_scores = all_scores[all_labels == i]
                self.q_hats[i] = _exact_augmented_quantile(
                    class_scores, self.alpha
                )
                if class_scores.numel() == 0:
                    lgr_logger.warning(f"Class {i} has no samples. Using +inf.")
            lgr_logger.info(f"Calibration Complete. Q_hats = {self.q_hats}")
        else:
            self.q_hat = _exact_augmented_quantile(all_scores, self.alpha)
            lgr_logger.info(f"Calibration Complete. Q_hat = {self.q_hat.item():.4f}")

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Return the Adaptive Prediction Set using Romano et al. (2020)."""
        x, y = batch[0], _classification_labels(batch)
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=1)
        u = self._sample_u(probs.shape[0], probs.dtype, probs.device)
        threshold = self.q_hats if self.class_wise else self.q_hat
        prediction_sets = randomized_aps_prediction_sets(
            probs,
            threshold,
            u=u,
            randomized=self.randomized,
            disallow_zero_sets=self.disallow_zero_sets,
        )

        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=1),
            "target": y,
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        y = _classification_labels(batch)
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], y)
        return out

    def on_test_epoch_end(self) -> None:
        results = self.test_uq_metrics.compute()
        self.log_dict({f"test_{k}": v for k, v in results.items()}, prog_bar=True)
        self.test_uq_metrics.reset()


def oaps_entry_scores(probs: torch.Tensor) -> torch.Tensor:
    """Return entry thresholds for the greedy Ordinal APS set family.

    The set starts at the modal class and grows by adding the more probable of
    the two adjacent classes. A candidate's score is the probability mass of
    the interval immediately before that candidate enters. Therefore,
    ``scores <= lambda`` reproduces the nested prediction-set family while
    always retaining the modal class.

    Modal ties select the lowest class through ``argmax``. Equal-probability
    adjacent candidates select the upper/right class, matching the authors'
    released reference implementation.
    """
    if probs.ndim != 2 or probs.shape[1] < 1:
        raise ValueError("OAPS probabilities must have shape (batch, classes).")
    if not torch.isfinite(probs).all():
        raise ValueError("OAPS probabilities must be finite.")

    batch_size, num_classes = probs.shape
    rows = torch.arange(batch_size, device=probs.device)
    order = torch.empty(
        (batch_size, num_classes), dtype=torch.long, device=probs.device
    )
    modes = probs.argmax(dim=1)
    order[:, 0] = modes
    lower = modes.clone()
    upper = modes.clone()

    for position in range(1, num_classes):
        left = lower - 1
        right = upper + 1
        left_prob = torch.where(
            left >= 0,
            probs[rows, left.clamp_min(0)],
            torch.full_like(probs[:, 0], -torch.inf),
        )
        right_prob = torch.where(
            right < num_classes,
            probs[rows, right.clamp_max(num_classes - 1)],
            torch.full_like(probs[:, 0], -torch.inf),
        )
        choose_left = left_prob > right_prob
        chosen = torch.where(choose_left, left, right)
        order[:, position] = chosen
        lower = torch.where(choose_left, chosen, lower)
        upper = torch.where(choose_left, upper, chosen)

    ordered_probs = probs.gather(1, order)
    ordered_entry_scores = torch.zeros_like(ordered_probs)
    if num_classes > 1:
        ordered_entry_scores[:, 1:] = torch.cumsum(ordered_probs, dim=1)[:, :-1]
    scores = torch.empty_like(probs)
    scores.scatter_(1, order, ordered_entry_scores)
    return scores


def oaps_prediction_sets(
    probs: torch.Tensor, threshold: torch.Tensor | float
) -> torch.Tensor:
    """Construct the non-randomized greedy OAPS sets at ``threshold``."""
    scores = oaps_entry_scores(probs)
    threshold_tensor = torch.as_tensor(
        threshold, dtype=probs.dtype, device=probs.device
    )
    if threshold_tensor.ndim == 1:
        threshold_tensor = threshold_tensor.view(-1, 1)
    return scores <= threshold_tensor


class OrdinalAPSWrapper(L.LightningModule):
    """Ordinal Adaptive Prediction Sets (OAPS) for Ordinal Classification.

    Implements Lu, Angelopoulos, and Pomerantz's greedy Algorithm 1: start at
    the predicted mode and repeatedly add the more probable adjacent class.
    The original method uses pooled marginal calibration.

    Attributes:
        base_model (L.LightningModule): Backbone neural network providing classification logits.
        num_classes (int): Cardinality of the ordinal label space (K).
        alpha (float): Target miscoverage rate (e.g., 0.05 for 95% marginal/class-wise coverage).
        class_wise (bool): Must be False; class-wise threshold selection is not
            part of original OAPS and can destroy the nested set family.
        class_mapping (Dict[str, int]): Mapping from domain-specific string labels to ordinal integers.
    """

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    q_hat: torch.Tensor
    lambda_hat: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.05,
        class_wise: bool = False,
        class_mapping: dict[str, int] | None = None,
        thresholds: list[float] | None = None,
    ) -> None:
        super().__init__()
        if class_wise:
            raise ValueError(
                "Original OAPS uses pooled marginal calibration; "
                "class_wise=True is unsupported."
            )
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.class_wise = class_wise
        self.class_mapping = class_mapping or {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}
        self.thresholds = thresholds or []

        self.register_buffer("q_hat", torch.tensor(1.0, dtype=torch.float32))

        # Placeholder for user-defined metrics (uncomment when integrating metric tracking)
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

    def _compute_nonconformity_scores(
        self, probs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute the greedy-set entry score of each supplied true label.

        Args:
            probs (torch.Tensor): Softmax probability matrix of shape (B, K).
            targets (torch.Tensor): Ground truth ordinal class indices of shape (B,).

        Returns:
            torch.Tensor: Non-conformity scores of shape (B,).
        """
        return oaps_entry_scores(probs).gather(1, targets.view(-1, 1)).squeeze(1)

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Executes finite-sample conformal calibration to establish optimal q_hat thresholds.

        Applies order-statistic sorting to guarantee empirical coverage without relying on
        parametric distributional assumptions.
        """
        lgr_logger.info("Initializing Ordinal APS calibration sequence...")
        self.base_model.eval()

        score_list: list[torch.Tensor] = []

        # Execute forward pass without gradient tracking to conserve GPU VRAM
        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(self.device)
                y = _classification_labels(batch).to(self.device)
                logits = cast(torch.Tensor, self.base_model(x))
                probs = torch.softmax(logits, dim=-1)

                scores = self._compute_nonconformity_scores(probs, y)
                score_list.append(scores)

        # Concatenate memory blocks to perform vectorized GPU operations
        all_scores = torch.cat(score_list, dim=0)

        self.q_hat = _exact_augmented_quantile(all_scores, self.alpha)
        lgr_logger.info(
            f"Marginal calibration completed successfully. Calibrated q_hat: {self.q_hat.item():.4f}"
        )

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Generates contiguous ordinal prediction sets during inference."""
        x = batch[0]
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=-1)
        prediction_sets = oaps_prediction_sets(probs, self.q_hat)
        y = _classification_labels(batch)

        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=-1),
            "target": y,
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        out = self.predict_step(batch, batch_idx)
        # Integrate custom metrics updating here:
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out


class MinCPSWrapper(L.LightningModule):
    """Minimum-Length Conformal Prediction Sets (min-CPS) for Ordinal Classification.

    Frames ordinal prediction as a constrained combinatorial optimization problem.
    It utilizes a sliding-window search across discrete softmax distributions to
    identify the shortest contiguous interval that satisfies empirical coverage guarantees.

    Attributes:
        base_model (L.LightningModule): Backbone neural network.
        num_classes (int): Total number of ordinal classes.
        alpha (float): Target error rate.
    """

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    q_hat: torch.Tensor
    lambda_hat: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.05,
        class_mapping: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.class_mapping = class_mapping or {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

        self.register_buffer("q_hat", torch.tensor(1.0, dtype=torch.float32))

    def _compute_mincps_scores(
        self, probs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Calculates optimal min-CPS non-conformity scores via interval probability evaluation.

        To guarantee minimum-length properties, the non-conformity score is defined as
        (1.0 - max_prob) of the SHORTEST valid interval containing the ground truth target y.
        """
        B, K = probs.shape
        scores = torch.ones(B, device=probs.device)

        # Evaluate intervals dynamically to identify the maximum probability mass
        # assigned to the tightest contiguous bounds surrounding target y
        for i in range(B):
            y_true = int(targets[i].item())
            best_interval_prob = 0.0
            min_len = K + 1

            # Search exhaustive contiguous sub-intervals [start, end] containing y_true
            for start in range(y_true + 1):
                for end in range(y_true, K):
                    interval_len = end - start + 1
                    interval_prob = float(probs[i, start : end + 1].sum().item())

                    # Optimize for shorter length first; tie-break with higher probability mass
                    if interval_len < min_len or (
                        interval_len == min_len and interval_prob > best_interval_prob
                    ):
                        min_len = interval_len
                        best_interval_prob = interval_prob

            # Non-conformity score inversely proportional to the mass of the tightest covering interval
            scores[i] = 1.0 - best_interval_prob

        return scores

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Executes marginal calibration for the min-CPS optimization objective."""
        lgr_logger.info("Initializing min-CPS calibration sequence...")
        self.base_model.eval()

        score_list: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in dataloader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                logits = cast(torch.Tensor, self.base_model(x))
                probs = torch.softmax(logits, dim=-1)

                scores = self._compute_mincps_scores(probs, y)
                score_list.append(scores)

        all_scores = torch.cat(score_list, dim=0)
        n = all_scores.numel()

        # Compute empirical quantile index with boundary safety constraints
        q_idx = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        q_idx = min(max(q_idx, 1), n) - 1

        sorted_scores, _ = torch.sort(all_scores)
        self.q_hat = sorted_scores[q_idx]
        lgr_logger.info(
            f"min-CPS calibration completed successfully. Calibrated q_hat: {self.q_hat.item():.4f}"
        )

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Resolves the minimum-length contiguous interval satisfying the calibrated threshold."""
        x = batch[0]
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=-1)
        B, K = probs.shape

        prediction_sets = torch.zeros((B, K), dtype=torch.bool, device=probs.device)
        threshold_prob = 1.0 - float(self.q_hat.item())

        for i in range(B):
            valid_intervals: list[tuple[int, int, int, float]] = []

            # Exhaustive linear search over discrete probability space
            for start in range(K):
                for end in range(start, K):
                    interval_prob = float(probs[i, start : end + 1].sum().item())

                    # Interval is valid if its probability mass satisfies the conformal constraint
                    if interval_prob >= threshold_prob:
                        valid_intervals.append(
                            (start, end, end - start + 1, interval_prob)
                        )

            if valid_intervals:
                # Sort primarily by interval length (ascending), secondarily by probability (descending)
                valid_intervals.sort(key=lambda item: (item[2], -item[3]))
                best_start, best_end, _, _ = valid_intervals[0]
                prediction_sets[i, best_start : best_end + 1] = True
            else:
                # Fallback to point prediction mode if no valid interval satisfies conservative threshold
                mode_idx = int(torch.argmax(probs[i]).item())
                prediction_sets[i, mode_idx] = True

        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=-1),
            "target": batch[1],
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out


class MinRCPSWrapper(MinCPSWrapper):
    """Minimum-Length Regularized Conformal Prediction Sets (min-RCPS).

    Extends min-CPS by incorporating an explicit length regularization penalty
    into the non-conformity scoring objective. This penalizes wider intervals
    during calibration, incentivizing tighter prediction set sizes while
    strictly preserving marginal coverage guarantees.

    Attributes:
        reg_weight (float): Regularization hyperparameter controlling the penalty
                            applied to interval cardinality (length).
    """

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    q_hat: torch.Tensor
    lambda_hat: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.05,
        reg_weight: float = 0.01,
        class_mapping: dict[str, int] | None = None,
    ) -> None:
        super().__init__(
            trained_model=trained_model,
            num_classes=num_classes,
            alpha=alpha,
            class_mapping=class_mapping,
        )
        self.reg_weight = reg_weight

    def _compute_mincps_scores(
        self, probs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Overrides the base min-CPS scoring to integrate length regularization.

        Score formula: S(x, y) = (1.0 - P(Interval)) + (reg_weight * Interval_Length)
        Evaluates the optimal regularized covering interval for target y.
        """
        B, K = probs.shape
        scores = torch.zeros(B, device=probs.device, dtype=torch.float32)

        for i in range(B):
            y_true = int(targets[i].item())
            best_reg_score = float("inf")

            # Exhaustive evaluation of valid contiguous bounds containing ground truth y_true
            for start in range(y_true + 1):
                for end in range(y_true, K):
                    interval_len = end - start + 1
                    interval_prob = float(probs[i, start : end + 1].sum().item())

                    # Regularized objective: balance coverage probability against set cardinality
                    reg_score = (1.0 - interval_prob) + (self.reg_weight * interval_len)

                    best_reg_score = min(best_reg_score, reg_score)

            scores[i] = best_reg_score

        return scores

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Resolves the shortest regularized interval satisfying the calibrated quantile."""
        x = batch[0]
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=-1)
        B, K = probs.shape

        prediction_sets = torch.zeros((B, K), dtype=torch.bool, device=probs.device)
        threshold_val = float(self.q_hat.item())

        for i in range(B):
            valid_intervals: list[tuple[int, int, int, float]] = []

            for start in range(K):
                for end in range(start, K):
                    interval_len = end - start + 1
                    interval_prob = float(probs[i, start : end + 1].sum().item())
                    reg_score = (1.0 - interval_prob) + (self.reg_weight * interval_len)

                    # Interval is valid if its regularized score falls below the conformal threshold
                    if reg_score <= threshold_val:
                        valid_intervals.append(
                            (start, end, interval_len, interval_prob)
                        )

            if valid_intervals:
                # Sort primarily by interval length (ascending), secondarily by probability mass (descending)
                valid_intervals.sort(key=lambda item: (item[2], -item[3]))
                best_start, best_end, _, _ = valid_intervals[0]
                prediction_sets[i, best_start : best_end + 1] = True
            else:
                # Safe fallback: select point prediction mode to guarantee non-empty sets
                mode_idx = int(torch.argmax(probs[i]).item())
                prediction_sets[i, mode_idx] = True

        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=-1),
            "target": batch[1],
        }


class UnimodalityViolationError(RuntimeError):
    """Custom exception raised when a backbone model violates COPOC unimodality constraints."""


class BinomialLACWrapper(L.LightningModule):
    """Legacy Binomial-unimodal classifier with pooled LAC calibration.

    This preserves the repository's historical implementation.  It is not the
    non-parametric Eq. (5) COPOC construction from Dey et al. (2023).

    When unimodality holds, standard Least Ambiguous Classifier (LAC) thresholding
    mathematically guarantees strictly contiguous (zero-disjoint) prediction sets
    without requiring any post-hoc heuristic gap-filling.

    Attributes:
        base_model (L.LightningModule): Backbone neural network with constrained unimodal heads
                                        (e.g., Poisson ordinal regression or binomial layers).
        num_classes (int): Cardinality of label space.
        alpha (float): Target miscoverage rate.
        tol (float): Numerical floating-point tolerance for monotonicity verification.
    """

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    q_hat: torch.Tensor
    lambda_hat: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.05,
        class_mapping: dict[str, int] | None = None,
        numerical_tolerance: float = 1e-5,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.class_mapping = class_mapping or {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}
        self.tol = numerical_tolerance
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

        self.register_buffer("q_hat", torch.tensor(1.0, dtype=torch.float32))

    def _verify_unimodality(
        self, probs: torch.Tensor, context: str = "Execution"
    ) -> None:
        """Vectorized GPU verification of discrete unimodal distribution constraints.

        A discrete probability distribution is unimodal if there exists a mode index m
        such that probabilities are non-decreasing for k <= m and non-increasing for k >= m.

        Raises:
            UnimodalityViolationError: If any sample in the batch violates monotonicity.
        """
        _B, K = probs.shape
        if K <= 2:
            return  # Distributions with 1 or 2 classes are trivially unimodal

        # Find the mode (peak probability index) for each sample in the batch: shape (B, 1)
        modes = torch.argmax(probs, dim=-1, keepdim=True)

        # Compute adjacent class differences: diffs[i, j] = probs[i, j+1] - probs[i, j]
        # Shape: (B, K-1)
        diffs = probs[:, 1:] - probs[:, :-1]

        # Create positional index matrix for difference boundaries: shape (1, K-1)
        indices = torch.arange(K, device=probs.device).unsqueeze(0)

        # Mask 1: Check boundaries strictly BEFORE the mode (indices[:, 1:] <= modes)
        # In this region, probabilities must be monotonically non-decreasing (diffs >= -tol)
        before_mode_mask = indices[:, 1:] <= modes
        violations_before = before_mode_mask & (diffs < -self.tol)

        # Mask 2: Check boundaries strictly AFTER the mode (indices[:, :-1] >= modes)
        # In this region, probabilities must be monotonically non-increasing (diffs <= tol)
        after_mode_mask = indices[:, :-1] >= modes
        violations_after = after_mode_mask & (diffs > self.tol)

        # Aggregate violations across the batch
        if violations_before.any() or violations_after.any():
            invalid_sample_idx = int(
                torch.where(
                    violations_before.any(dim=-1) | violations_after.any(dim=-1)
                )[0][0].item()
            )
            faulty_dist = probs[invalid_sample_idx].detach().cpu().numpy().round(4)
            mode_idx = int(modes[invalid_sample_idx].item())

            error_msg = (
                f"\n[COPOC Architectural Fatal Error during {context}]\n"
                f"The backbone model output an invalid non-unimodal probability distribution at sample index {invalid_sample_idx}.\n"
                f"Observed Softmax Probabilities: {faulty_dist} (Mode at Class {mode_idx})\n\n"
                f"Reason: COPOC mathematically requires unimodal probability outputs. Standard unconstrained "
                f"Softmax layers (e.g., vanilla ResNet) violate this assumption. You must replace the classification head "
                f"with an order-constrained unimodal architecture (e.g., Binomial/Poisson ordinal regression layer)."
            )
            lgr_logger.error(error_msg)
            raise UnimodalityViolationError(error_msg)

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Executes marginal calibration using standard LAC non-conformity scores."""
        lgr_logger.info(
        "Initializing legacy Binomial-LAC calibration with unimodality assertions..."
        )
        self.base_model.eval()

        score_list: list[torch.Tensor] = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                logits = cast(torch.Tensor, self.base_model(x))
                probs = torch.softmax(logits, dim=-1)

                # STRICT ASSERTION: Verify unimodality before computing calibration scores
                self._verify_unimodality(
                    probs, context=f"Calibration (Batch {batch_idx})"
                )

                # Vectorized LAC score: 1.0 - P(Y_true)
                batch_indices = torch.arange(y.size(0), device=self.device)
                true_probs = probs[batch_indices, y]
                scores = 1.0 - true_probs

                score_list.append(scores)

        all_scores = torch.cat(score_list, dim=0)
        n = all_scores.numel()

        # Finite-sample order statistic indexing with out-of-bounds protection
        q_idx = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        q_idx = min(max(q_idx, 1), n) - 1

        sorted_scores, _ = torch.sort(all_scores)
        self.q_hat = sorted_scores[q_idx]
        lgr_logger.info(
            f"Binomial-LAC calibration completed successfully. Calibrated q_hat: {self.q_hat.item():.4f}"
        )

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Generates contiguous prediction sets via pure level-set LAC thresholding."""
        x = batch[0]
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=-1)

        # STRICT ASSERTION: Verify unimodality during inference
        self._verify_unimodality(probs, context=f"Inference (Batch {batch_idx})")

        # Because unimodality is mathematically guaranteed by the assertion above,
        # level-set thresholding inherently generates strictly contiguous intervals!
        prediction_sets = probs >= (1.0 - self.q_hat)

        # Safety fallback: If threshold is overly conservative and yields an empty set,
        # default to mode prediction to guarantee non-empty sets.
        empty_mask = ~prediction_sets.any(dim=-1)
        if empty_mask.any():
            modes = torch.argmax(probs, dim=-1)
            prediction_sets[empty_mask, modes[empty_mask]] = True

        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=-1),
            "target": batch[1],
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out


def _aps_scores(
    probs: torch.Tensor, u: torch.Tensor | None = None
) -> torch.Tensor:
    """APS cumulative-mass scores with optional uniform tie-breaking.

    When ``u`` is ``None``, returns the deterministic inclusive cumulative mass
    through each class (equivalent to ``u = 1``). When ``u`` is provided with
    shape ``(batch,)`` or ``(batch, 1)``, returns the Romano et al. (2020)
    randomized score ``V_before(x, k) + u * p_k(x)``.
    """
    if probs.ndim != 2 or probs.shape[1] == 0:
        raise ValueError("APS probabilities must have shape (batch, classes).")
    if not torch.isfinite(probs).all():
        raise ValueError("APS probabilities must be finite.")
    batch_size, num_classes = probs.shape
    sorted_probs, sorted_indices = torch.sort(
        probs, dim=1, descending=True, stable=True
    )
    cum_through = torch.cumsum(sorted_probs, dim=1)
    if u is None:
        sorted_scores = cum_through
    else:
        u_tensor = torch.as_tensor(u, dtype=probs.dtype, device=probs.device)
        if u_tensor.ndim == 1:
            u_tensor = u_tensor.unsqueeze(1)
        if u_tensor.shape != (batch_size, 1):
            raise ValueError("APS randomization draw must have shape (batch, 1).")
        cum_before = cum_through - sorted_probs
        sorted_scores = cum_before + u_tensor * sorted_probs
    ranks = torch.empty_like(sorted_indices)
    ranks.scatter_(
        1,
        sorted_indices,
        torch.arange(num_classes, device=probs.device).expand_as(sorted_indices),
    )
    return sorted_scores.gather(1, ranks)


def randomized_aps_prediction_sets(
    probs: torch.Tensor,
    q_hat: float | torch.Tensor,
    *,
    u: torch.Tensor | None = None,
    randomized: bool = True,
    disallow_zero_sets: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return Romano et al. (2020) APS prediction sets for pooled or Mondrian thresholds.

    Evaluates ``V_before(x, k) + u * p_k(x) <= q`` per class, supporting both
    scalar pooled thresholds and per-class Mondrian thresholds ``(num_classes,)``.
    """
    if probs.ndim != 2 or probs.shape[1] == 0:
        raise ValueError("APS probabilities must have shape (batch, classes).")
    batch_size = probs.shape[0]
    if randomized and u is None:
        if generator is not None:
            u = torch.rand(
                (batch_size, 1), generator=generator, dtype=probs.dtype
            ).to(probs.device)
        else:
            u = torch.rand((batch_size, 1), dtype=probs.dtype, device=probs.device)
    elif not randomized:
        u = None
    scores = _aps_scores(probs, u=u)
    threshold = torch.as_tensor(q_hat, dtype=probs.dtype, device=probs.device)
    if threshold.ndim == 1:
        threshold = threshold.unsqueeze(0)
    prediction_sets = scores <= threshold
    if disallow_zero_sets:
        empty_mask = ~prediction_sets.any(dim=1)
        if empty_mask.any():
            top_classes = probs[empty_mask].argmax(dim=1)
            prediction_sets[empty_mask, top_classes] = True
    return prediction_sets


def aps_prediction_sets(
    probs: torch.Tensor, q_hat: float | torch.Tensor
) -> torch.Tensor:
    """Return the smallest stable probability prefix whose mass reaches ``q_hat``.

    This is the deterministic boundary-including APS rule used by the
    conference APS and COPOC baselines. Probability ties retain ascending class
    index. An infinite or numerically unattainable threshold returns all labels.
    """
    if probs.ndim != 2 or probs.shape[1] == 0:
        raise ValueError("APS probabilities must have shape (batch, classes).")
    if not torch.isfinite(probs).all():
        raise ValueError("APS probabilities must be finite.")
    sorted_probs, sorted_indices = torch.sort(
        probs, dim=1, descending=True, stable=True
    )
    cumulative = torch.cumsum(sorted_probs, dim=1)
    threshold = torch.as_tensor(q_hat, dtype=probs.dtype, device=probs.device)
    reached = cumulative >= threshold
    cutoff = reached.to(torch.int64).argmax(dim=1)
    cutoff = torch.where(
        reached.any(dim=1), cutoff, torch.full_like(cutoff, probs.shape[1] - 1)
    )
    ranks = torch.empty_like(sorted_indices)
    ranks.scatter_(
        1,
        sorted_indices,
        torch.arange(probs.shape[1], device=probs.device).expand_as(sorted_indices),
    )
    return ranks <= cutoff.unsqueeze(1)


def _classification_labels(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return supplied ``Y_ord`` from canonical batches, with legacy fallback."""
    if len(batch) < 2:
        raise ValueError("Expected batch with at least 2 elements.")
    return batch[2] if len(batch) >= 3 else batch[1]


def _exact_augmented_quantile(scores: torch.Tensor, alpha: float) -> torch.Tensor:
    """Return the exact split-conformal score quantile with an implicit +inf."""
    if scores.ndim != 1 or scores.numel() == 0:
        return torch.tensor(float("inf"), dtype=torch.float32, device=scores.device)
    rank = int(np.ceil((scores.numel() + 1) * (1.0 - alpha)))
    if rank > scores.numel():
        return torch.tensor(float("inf"), dtype=scores.dtype, device=scores.device)
    return torch.kthvalue(scores, rank).values


class COPOCWrapper(L.LightningModule):
    """Canonical COPOC: Eq. (5) unimodal model plus pooled APS calibration.

    The supplied model must emit logits from the non-parametric COPOC head.  APS
    sorts tied probabilities stably, retaining ascending class index within a
    tie; no ordinal hull or empty-set fallback is applied.
    """

    base_model: nn.Module
    num_classes: int
    alpha: float
    class_mapping: dict[str, int]
    tol: float
    q_hat: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.05,
        class_mapping: dict[str, int] | None = None,
        numerical_tolerance: float = 1e-5,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.class_mapping = class_mapping or {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}
        self.tol = numerical_tolerance
        self.register_buffer("q_hat", torch.tensor(1.0, dtype=torch.float32))
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

    def _probabilities(self, x: torch.Tensor, context: str) -> torch.Tensor:
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=-1)
        if not torch.isfinite(probs).all() or not is_unimodal_probabilities(probs, self.tol).all():
            raise UnimodalityViolationError(
                f"Canonical COPOC requires finite unimodal probabilities ({context})."
            )
        return probs

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        self.base_model.eval()
        scores: list[torch.Tensor] = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                x = batch[0].to(self.device)
                y = _classification_labels(batch).to(self.device)
                aps = _aps_scores(self._probabilities(x, f"calibration batch {batch_idx}"))
                scores.append(aps.gather(1, y.view(-1, 1)).squeeze(1))
        all_scores = torch.cat(scores)
        self.q_hat = _exact_augmented_quantile(all_scores, self.alpha)

    def predict_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> dict[str, torch.Tensor]:
        probs = self._probabilities(batch[0], f"inference batch {batch_idx}")
        # Select the smallest prefix in stable probability order with cumulative
        # mass at least q_hat. This is the APS threshold-crossing rule, not an
        # empty-set fallback, and it never accesses the test label.
        prediction_sets = aps_prediction_sets(probs, self.q_hat)
        top_classes = probs.argmax(dim=1)
        if not is_unimodal_probabilities(probs, self.tol).all():  # defensive invariant
            raise UnimodalityViolationError("COPOC inference probabilities are not unimodal.")
        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": top_classes,
            "target": _classification_labels(batch),
        }

    def test_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> dict[str, torch.Tensor]:
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out

    def on_test_epoch_end(self) -> None:
        results = self.test_uq_metrics.compute()
        self.log_dict({f"test_{key}": value for key, value in results.items()}, prog_bar=True)
        self.test_uq_metrics.reset()


class RiskControlWrapper(L.LightningModule):
    """Conformal Risk Control (CRC) for Ordinal Classification.

    Implements the CRC framework (Angelopoulos et al., 2024; Xu et al., 2023) to bound
    the expected ordinal misclassification severity (e.g., Mean Absolute Error distance)
    rather than standard marginal miscoverage.

    Attributes:
        base_model (L.LightningModule): Backbone neural network.
        num_classes (int): Cardinality of the ordinal label space (K).
        alpha (float): Target expected risk bound (e.g., MAE <= 0.5 class distance).
        max_penalty (float): Maximum possible ordinal distance loss (K - 1).
        delta (float): Confidence level for finite-sample Hoeffding bound correction.
    """

    base_model: nn.Module
    alpha: float
    num_classes: int
    class_mapping: dict[str, int]
    thresholds: list[float]
    q_hat: torch.Tensor
    lambda_hat: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.5,
        class_mapping: dict[str, int] | None = None,
        delta: float = 0.1,  # 90% confidence that expected risk is strictly bounded by alpha
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.class_mapping = class_mapping or {"FQ": 0, "B": 1, "C": 2, "M": 3, "X": 4}

        # In ordinal distance loss, the maximum possible distance between classes is K - 1
        self.max_penalty = float(num_classes - 1)
        self.delta = delta
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

        self.register_buffer("lambda_hat", torch.tensor(0.0, dtype=torch.float32))

    def _compute_vectorized_risk(
        self, pred_sets: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Vectorized computation of ordinal distance loss across an entire batch.

        Loss definition:
            - If set is non-empty: L(C, y) = min_{c in C} |c - y|
            - If set is empty:     L(C, y) = max_penalty (K - 1)
        """
        _B, K = pred_sets.shape

        # Create positional class matrix: shape (1, K) -> [[0, 1, 2, ..., K-1]]
        class_indices = torch.arange(
            K, device=pred_sets.device, dtype=torch.float32
        ).unsqueeze(0)

        # Expand targets to match class matrix: shape (B, 1)
        target_indices = targets.unsqueeze(1).to(torch.float32)

        # Compute absolute ordinal distance from true target to ALL classes: shape (B, K)
        abs_distances = torch.abs(class_indices - target_indices)

        # Mask out classes that are NOT included in the prediction set by setting their distance to infinity
        masked_distances = torch.where(
            pred_sets, abs_distances, torch.full_like(abs_distances, float("inf"))
        )

        # Find the minimum distance to any class currently inside the prediction set: shape (B,)
        min_distances, _ = torch.min(masked_distances, dim=-1)

        # If a set was empty, min_distance will be inf. Replace with max_penalty.
        empty_set_mask = torch.isinf(min_distances)
        min_distances[empty_set_mask] = self.max_penalty

        return min_distances

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Executes risk-controlling calibration via vectorized grid search and finite-sample bounds."""
        lgr_logger.info(
            f"Initializing Risk Control Calibration (Target Expected Risk <= {self.alpha})..."
        )
        self.base_model.eval()

        prob_list: list[torch.Tensor] = []
        target_list: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in dataloader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)
                logits = cast(torch.Tensor, self.base_model(x))
                probs = torch.softmax(logits, dim=-1)

                prob_list.append(probs)
                target_list.append(y)

        all_probs = torch.cat(prob_list, dim=0)
        all_targets = torch.cat(target_list, dim=0)
        n = all_probs.size(0)

        # Generate 1000 search steps for high-precision threshold resolution
        lambdas = torch.linspace(0.0, 1.0, steps=1000, device=self.device)
        empirical_risks = torch.zeros_like(lambdas)

        # Finite-sample Hoeffding upper-bound correction factor for risk control
        # Guarantees that true out-of-distribution risk <= alpha with probability >= (1 - delta)
        hoeffding_bound_slack = self.max_penalty * float(
            np.sqrt(np.log(1.0 / self.delta) / (2.0 * n))
        )
        adjusted_target_alpha = max(0.0, self.alpha - hoeffding_bound_slack)

        lgr_logger.info(
            f"Calibration Sample Size: {n} | Hoeffding Slack: {hoeffding_bound_slack:.4f} | Adjusted Target Alpha: {adjusted_target_alpha:.4f}"
        )

        # Vectorized Grid Search across all candidate lambda thresholds
        for i, lbd in enumerate(lambdas):
            # 1. Thresholding
            raw_sets = all_probs >= lbd

            # 2. Vectorized Post-Hoc Contiguity Enforcement (simulating inference behavior)
            # Find leftmost and rightmost active boundaries per sample without loops
            active_exists = raw_sets.any(dim=-1)

            # Use cumsum tricks to identify span boundaries on GPU
            cumsum_fwd = raw_sets.int().cumsum(dim=-1)
            cumsum_bwd = raw_sets.int().flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])

            # A class is inside the contiguous bridge if it is between the first and last active class
            contiguous_sets = (cumsum_fwd > 0) & (cumsum_bwd > 0)

            # Fallback for empty sets: activate argmax mode
            if (~active_exists).any():
                modes = torch.argmax(all_probs, dim=-1)
                empty_indices = torch.where(~active_exists)[0]
                contiguous_sets[empty_indices, modes[empty_indices]] = True

            # 3. Compute empirical risk using fully vectorized matrix operations
            distances = self._compute_vectorized_risk(contiguous_sets, all_targets)
            empirical_risks[i] = distances.mean()

        # Select the HIGHEST lambda (smallest prediction sets) that strictly satisfies the adjusted risk bound
        valid_mask = empirical_risks <= adjusted_target_alpha

        if valid_mask.any():
            valid_indices = torch.where(valid_mask)[0]
            self.lambda_hat = lambdas[valid_indices[-1]]
            lgr_logger.info(
                f"Calibration completed successfully. Lambda_hat = {self.lambda_hat.item():.4f} (Empirical Risk: {empirical_risks[valid_indices[-1]].item():.4f})"
            )
        else:
            # Fallback to conservative lower bound if target risk cannot be satisfied
            min_risk_idx = torch.argmin(empirical_risks)
            self.lambda_hat = lambdas[min_risk_idx]
            lgr_logger.warning(
                f"Could not find lambda to satisfy target risk {self.alpha} (Minimum achievable empirical risk: {empirical_risks[min_risk_idx].item():.4f}). "
                f"Defaulting to lambda_hat = {self.lambda_hat.item():.4f}."
            )

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Generates regularized risk-controlled prediction sets with vectorized gap-filling."""
        x = batch[0]
        logits = cast(torch.Tensor, self.base_model(x))
        probs = torch.softmax(logits, dim=-1)
        _B, _K = probs.shape

        raw_sets = probs >= self.lambda_hat

        # Vectorized contiguity enforcement (identical to calibration logic)
        cumsum_fwd = raw_sets.int().cumsum(dim=-1)
        cumsum_bwd = raw_sets.int().flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
        prediction_sets = (cumsum_fwd > 0) & (cumsum_bwd > 0)

        # Fallback for empty sets
        empty_mask = ~prediction_sets.any(dim=-1)
        if empty_mask.any():
            modes = torch.argmax(probs, dim=-1)
            prediction_sets[empty_mask, modes[empty_mask]] = True

        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=-1),
            "target": batch[1],
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out
