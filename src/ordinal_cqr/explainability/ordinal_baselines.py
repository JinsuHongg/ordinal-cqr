"""Additional conformal baselines and ordinal post-processing utilities."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal, cast

import lightning as L
import numpy as np
import torch
from loguru import logger as lgr_logger
from sklearn.cluster import KMeans  # pyright: ignore[reportMissingTypeStubs]
from torch import nn

from ..metrics.classification_metrics import ClassificationUQMetrics
from .poshoc_uc import (
    _aps_scores,  # pyright: ignore[reportPrivateUsage]
    _classification_labels,  # pyright: ignore[reportPrivateUsage]
    _exact_augmented_quantile,  # pyright: ignore[reportPrivateUsage]
    oaps_entry_scores,
)


def apply_ordinal_postprocessing(
    raw_sets: torch.Tensor,
    *,
    apply_empty_fallback: bool = True,
    apply_ordinal_hull: bool = True,
) -> dict[str, torch.Tensor]:
    """Apply add-only empty fallback and ordinal hull closure to boolean sets.

    Args:
        raw_sets: Boolean prediction-set mask of shape ``(batch, num_classes)``.
        apply_empty_fallback: Replace empty rows with the full label space.
        apply_ordinal_hull: Fill gaps between the smallest and largest labels.

    Returns:
        Dictionary containing ``raw``, ``fallback``, ``final``,
        ``fallback_activated``, and ``hull_activated`` boolean tensors.
    """
    if raw_sets.ndim != 2 or raw_sets.shape[1] == 0:
        raise ValueError("Prediction sets must have shape (batch, num_classes).")
    raw = raw_sets.bool()
    raw_active = raw.any(dim=1)
    if apply_empty_fallback:
        fallback = torch.where(raw_active[:, None], raw, torch.ones_like(raw))
        fallback_activated = ~raw_active
    else:
        fallback = raw
        fallback_activated = torch.zeros_like(raw_active)

    if apply_ordinal_hull:
        fwd = fallback.int().cumsum(dim=1) > 0
        bwd = fallback.int().flip(dims=[1]).cumsum(dim=1).flip(dims=[1]) > 0
        final = fwd & bwd
    else:
        final = fallback

    hull_activated = (final != fallback).any(dim=1)
    return {
        "raw": raw,
        "fallback": fallback,
        "final": final,
        "fallback_activated": fallback_activated,
        "hull_activated": hull_activated,
    }


def raps_scores(
    probs: torch.Tensor,
    *,
    k_reg: int = 1,
    lam: float = 0.01,
    u: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Angelopoulos et al. (2021) RAPS nonconformity scores.

    Args:
        probs: Softmax probability matrix of shape ``(batch, num_classes)``.
        k_reg: Number of top-ranked classes exempt from rank regularization.
        lam: Regularization penalty weight ``lambda >= 0`` for ranks ``> k_reg``.
        u: Optional per-sample uniform tie-breaking draw of shape ``(batch, 1)``.

    Returns:
        Tensor of shape ``(batch, num_classes)`` containing RAPS scores.
    """
    if lam < 0.0:
        raise ValueError("RAPS penalty lam must be non-negative.")
    if k_reg < 0:
        raise ValueError("RAPS k_reg must be non-negative.")
    if probs.ndim != 2 or probs.shape[1] == 0:
        raise ValueError("RAPS probabilities must have shape (batch, classes).")
    if not torch.isfinite(probs).all():
        raise ValueError("RAPS probabilities must be finite.")

    batch_size, num_classes = probs.shape
    sorted_probs, sorted_indices = torch.sort(
        probs, dim=1, descending=True, stable=True
    )
    cum_through = torch.cumsum(sorted_probs, dim=1)
    if u is None:
        base_sorted = cum_through
    else:
        u_tensor = torch.as_tensor(u, dtype=probs.dtype, device=probs.device)
        if u_tensor.ndim == 1:
            u_tensor = u_tensor.unsqueeze(1)
        if u_tensor.shape != (batch_size, 1):
            raise ValueError("RAPS randomization draw must have shape (batch, 1).")
        base_sorted = (cum_through - sorted_probs) + u_tensor * sorted_probs

    one_based_ranks = torch.arange(
        1, num_classes + 1, dtype=probs.dtype, device=probs.device
    ).unsqueeze(0)
    penalty = lam * (one_based_ranks - float(k_reg)).clamp_min(0.0)
    sorted_scores = base_sorted + penalty

    inv_ranks = torch.empty_like(sorted_indices)
    inv_ranks.scatter_(
        1,
        sorted_indices,
        torch.arange(num_classes, device=probs.device).expand_as(sorted_indices),
    )
    return sorted_scores.gather(1, inv_ranks)


def raps_prediction_sets(
    probs: torch.Tensor,
    q_hat: float | torch.Tensor,
    *,
    k_reg: int = 1,
    lam: float = 0.01,
    u: torch.Tensor | None = None,
    randomized: bool = True,
    disallow_zero_sets: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Construct Angelopoulos et al. (2021) RAPS prediction sets."""
    if probs.ndim != 2 or probs.shape[1] == 0:
        raise ValueError("RAPS probabilities must have shape (batch, classes).")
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

    scores = raps_scores(probs, k_reg=k_reg, lam=lam, u=u)
    threshold = torch.as_tensor(q_hat, dtype=probs.dtype, device=probs.device)
    prediction_sets = scores <= threshold
    if disallow_zero_sets:
        empty_mask = ~prediction_sets.any(dim=1)
        if empty_mask.any():
            top_classes = probs[empty_mask].argmax(dim=1)
            prediction_sets[empty_mask, top_classes] = True
    return prediction_sets


def tune_raps_hyperparameters(
    val_probs: torch.Tensor,
    val_targets: torch.Tensor,
    *,
    alpha: float,
    k_reg_grid: Sequence[int] = (1, 2, 3),
    lam_grid: Sequence[float] = (0.0, 0.001, 0.01, 0.05, 0.1, 0.2),
    randomized: bool = True,
    disallow_zero_sets: bool = False,
    seed: int = 0,
) -> tuple[int, float]:
    """Select RAPS ``(k_reg, lam)`` solely on validation data to prevent leakage.

    Splits validation samples into an internal tuning-calibration half and an
    internal tuning-evaluation half, choosing the pair that minimizes mean set
    size among candidates satisfying ``>= (1 - alpha - 0.02)`` or all candidates.
    """
    n_val = val_probs.shape[0]
    if n_val < 4:
        return int(k_reg_grid[0]), float(lam_grid[0])

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_val, generator=gen, device=val_probs.device)
    split = n_val // 2
    cal_idx, eval_idx = perm[:split], perm[split:]

    u_cal = (
        torch.rand((cal_idx.numel(), 1), generator=gen, dtype=val_probs.dtype).to(
            val_probs.device
        )
        if randomized
        else None
    )
    u_eval = (
        torch.rand((eval_idx.numel(), 1), generator=gen, dtype=val_probs.dtype).to(
            val_probs.device
        )
        if randomized
        else None
    )

    best_valid: tuple[float, int, float] | None = None
    best_fallback: tuple[float, int, float] | None = None
    for k_reg in k_reg_grid:
        for lam in lam_grid:
            cal_scores = raps_scores(
                val_probs[cal_idx], k_reg=int(k_reg), lam=float(lam), u=u_cal
            )
            q_val = _exact_augmented_quantile(
                cal_scores.gather(1, val_targets[cal_idx].view(-1, 1)).squeeze(1),
                alpha,
            )
            pred_sets = raps_prediction_sets(
                val_probs[eval_idx],
                q_val,
                k_reg=int(k_reg),
                lam=float(lam),
                u=u_eval,
                randomized=randomized,
                disallow_zero_sets=disallow_zero_sets,
            )
            cov = float(
                pred_sets.gather(1, val_targets[eval_idx].view(-1, 1))
                .float()
                .mean()
                .item()
            )
            size = float(pred_sets.sum(dim=1).float().mean().item())
            if best_fallback is None or size < best_fallback[0]:
                best_fallback = (size, int(k_reg), float(lam))
            if cov >= (1.0 - alpha - 0.02) and (
                best_valid is None or size < best_valid[0]
            ):
                best_valid = (size, int(k_reg), float(lam))

    chosen = best_valid if best_valid is not None else best_fallback
    assert chosen is not None
    return chosen[1], chosen[2]


class MondrianOrdinalAPSWrapper(L.LightningModule):
    """True-label Mondrian extension of Lu et al. (2022) greedy OAPS."""

    base_model: nn.Module
    num_classes: int
    alpha: float
    apply_ordinal_hull: bool
    q_hats: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.1,
        apply_ordinal_hull: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.apply_ordinal_hull = apply_ordinal_hull
        self.register_buffer(
            "q_hats", torch.full((num_classes,), float("inf"), dtype=torch.float32)
        )
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Compute per-class OAPS entry-score quantiles on calibration data."""
        self.base_model.eval()
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(self.device)
                y = _classification_labels(batch).to(self.device)
                probs = torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
                entry_scores = oaps_entry_scores(probs)
                scores.append(entry_scores.gather(1, y.view(-1, 1)).squeeze(1))
                labels.append(y)
        all_scores = torch.cat(scores)
        all_labels = torch.cat(labels)
        for k in range(self.num_classes):
            class_scores = all_scores[all_labels == k]
            self.q_hats[k] = _exact_augmented_quantile(class_scores, self.alpha)
            if class_scores.numel() == 0:
                lgr_logger.warning(f"Class {k} has no samples in M-OAPS. Using +inf.")

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Construct raw and optionally hull-closed Mondrian OAPS sets."""
        x = batch[0]
        y = _classification_labels(batch)
        probs = torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
        raw_sets = oaps_entry_scores(probs) <= self.q_hats.unsqueeze(0)
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=False,
            apply_ordinal_hull=self.apply_ordinal_hull,
        )
        return {
            "probs": probs,
            "prediction_set_raw": post["raw"],
            "prediction_set": post["final"],
            "hull_activated": post["hull_activated"],
            "fallback_activated": post["fallback_activated"],
            "y_hat": torch.argmax(probs, dim=1),
            "target": y,
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out


class RAPSWrapper(L.LightningModule):
    """Regularized Adaptive Prediction Sets (Angelopoulos et al., ICLR 2021)."""

    base_model: nn.Module
    num_classes: int
    alpha: float
    k_reg: int
    lam: float
    randomized: bool
    disallow_zero_sets: bool
    q_hat: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.1,
        k_reg: int = 1,
        lam: float = 0.01,
        randomized: bool = True,
        disallow_zero_sets: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.k_reg = k_reg
        self.lam = lam
        self.randomized = randomized
        self.disallow_zero_sets = disallow_zero_sets
        self._generator: torch.Generator | None = (
            torch.Generator().manual_seed(seed) if seed is not None else None
        )
        self.register_buffer("q_hat", torch.tensor(1.0, dtype=torch.float32))
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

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

    def tune_from_validation(
        self,
        val_loader: Iterable[tuple[torch.Tensor, ...]],
        *,
        k_reg_grid: Sequence[int] = (1, 2, 3),
        lam_grid: Sequence[float] = (0.0, 0.001, 0.01, 0.05, 0.1, 0.2),
        seed: int = 0,
    ) -> tuple[int, float]:
        """Tune ``(k_reg, lam)`` strictly on validation data."""
        self.base_model.eval()
        probs_list: list[torch.Tensor] = []
        targets_list: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(self.device)
                y = _classification_labels(batch).to(self.device)
                probs_list.append(
                    torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
                )
                targets_list.append(y)
        self.k_reg, self.lam = tune_raps_hyperparameters(
            torch.cat(probs_list),
            torch.cat(targets_list),
            alpha=self.alpha,
            k_reg_grid=k_reg_grid,
            lam_grid=lam_grid,
            randomized=self.randomized,
            disallow_zero_sets=self.disallow_zero_sets,
            seed=seed,
        )
        return self.k_reg, self.lam

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Calibrate pooled RAPS threshold ``q_hat`` on calibration data."""
        self.base_model.eval()
        scores: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(self.device)
                y = _classification_labels(batch).to(self.device)
                probs = torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
                u = self._sample_u(probs.shape[0], probs.dtype, probs.device)
                batch_scores = raps_scores(
                    probs, k_reg=self.k_reg, lam=self.lam, u=u
                )
                scores.append(batch_scores.gather(1, y.view(-1, 1)).squeeze(1))
        self.q_hat = _exact_augmented_quantile(torch.cat(scores), self.alpha)

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Construct RAPS prediction sets."""
        x = batch[0]
        y = _classification_labels(batch)
        probs = torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
        u = self._sample_u(probs.shape[0], probs.dtype, probs.device)
        prediction_sets = raps_prediction_sets(
            probs,
            self.q_hat,
            k_reg=self.k_reg,
            lam=self.lam,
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
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out


class ClusteredConformalWrapper(L.LightningModule):
    """Clustered Conformal Prediction (Ding et al., NeurIPS 2023).

    Clusters classes by their empirical nonconformity score quantile embeddings
    and calibrates one split-conformal threshold per cluster. When validation
    data is supplied to ``fit_clusters``, clustering uses validation scores so
    all calibration samples remain exchangeable; otherwise calibration samples
    are split into clustering and quantile-estimation subsets.
    """

    base_model: nn.Module
    num_classes: int
    alpha: float
    num_clusters: int
    score_type: Literal["aps", "lac"]
    min_cluster_samples: int
    cluster_split_ratio: float
    randomized: bool
    q_hats: torch.Tensor
    cluster_assignments: torch.Tensor
    test_uq_metrics: ClassificationUQMetrics

    def __init__(
        self,
        trained_model: nn.Module,
        num_classes: int = 5,
        alpha: float = 0.1,
        num_clusters: int = 2,
        score_type: Literal["aps", "lac"] = "aps",
        min_cluster_samples: int = 4,
        cluster_split_ratio: float = 0.3,
        randomized: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.base_model = trained_model
        self.num_classes = num_classes
        self.alpha = alpha
        self.num_clusters = num_clusters
        self.score_type = score_type
        self.min_cluster_samples = min_cluster_samples
        self.cluster_split_ratio = cluster_split_ratio
        self.randomized = randomized
        self._seed = seed
        self._generator = torch.Generator().manual_seed(seed)
        self._clusters_fitted = False

        self.register_buffer(
            "q_hats", torch.full((num_classes,), float("inf"), dtype=torch.float32)
        )
        self.register_buffer(
            "cluster_assignments", torch.full((num_classes,), -1, dtype=torch.long)
        )
        self.test_uq_metrics = ClassificationUQMetrics(num_classes=num_classes)

    def _sample_u(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor | None:
        if not self.randomized or self.score_type != "aps":
            return None
        return torch.rand((batch_size, 1), generator=self._generator, dtype=dtype).to(
            device
        )

    def _score_matrix(
        self, probs: torch.Tensor, u: torch.Tensor | None
    ) -> torch.Tensor:
        if self.score_type == "lac":
            return 1.0 - probs
        return _aps_scores(probs, u=u)

    def fit_clusters_from_scores(
        self, scores: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Assign each class to a cluster or the null cluster (-1) via quantile embeddings."""
        quantile_levels = torch.tensor(
            [0.5, 0.6, 0.7, 0.8, 0.9], dtype=torch.float32, device=scores.device
        )
        eligible_classes: list[int] = []
        embeddings: list[np.ndarray[Any, np.dtype[np.float64]]] = []
        for k in range(self.num_classes):
            class_scores = scores[labels == k].float()
            if class_scores.numel() >= self.min_cluster_samples:
                eligible_classes.append(k)
                q_emb = torch.quantile(class_scores, quantile_levels).cpu().numpy()
                embeddings.append(q_emb.astype(np.float64))

        assignments = torch.full(
            (self.num_classes,), -1, dtype=torch.long, device=self.device
        )
        if len(eligible_classes) > 0:
            n_clusters = min(self.num_clusters, len(eligible_classes))
            if n_clusters <= 1:
                for k in eligible_classes:
                    assignments[k] = 0
            else:
                emb_matrix = np.vstack(embeddings)
                kmeans: Any = KMeans(
                    n_clusters=n_clusters, random_state=self._seed, n_init="auto"
                )
                cluster_ids = cast(
                    np.ndarray[Any, np.dtype[np.int64]],
                    kmeans.fit_predict(emb_matrix),
                )
                for k, cid in zip(eligible_classes, cluster_ids):
                    assignments[k] = int(cid)

        self.cluster_assignments = assignments
        self._clusters_fitted = True
        return assignments

    def fit_clusters(self, val_loader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Learn class clusters strictly from validation data."""
        self.base_model.eval()
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(self.device)
                y = _classification_labels(batch).to(self.device)
                probs = torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
                u = self._sample_u(probs.shape[0], probs.dtype, probs.device)
                s_mat = self._score_matrix(probs, u)
                scores.append(s_mat.gather(1, y.view(-1, 1)).squeeze(1))
                labels.append(y)
        self.fit_clusters_from_scores(torch.cat(scores), torch.cat(labels))

    def calibrate_from_scores(
        self, scores: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Calibrate per-cluster thresholds from precomputed scores and labels."""
        if not self._clusters_fitted:
            n = scores.numel()
            perm = torch.randperm(n, generator=self._generator).to(scores.device)
            split = max(1, round(n * self.cluster_split_ratio))
            split = min(split, max(1, n - 1))
            self.fit_clusters_from_scores(scores[perm[:split]], labels[perm[:split]])
            cal_scores, cal_labels = scores[perm[split:]], labels[perm[split:]]
        else:
            cal_scores, cal_labels = scores, labels

        sample_clusters = self.cluster_assignments[cal_labels]
        null_q = _exact_augmented_quantile(cal_scores, self.alpha)
        cluster_q: dict[int, torch.Tensor] = {}
        unique_cids = sorted({int(v.item()) for v in self.cluster_assignments})
        for cid_int in unique_cids:
            if cid_int == -1:
                cluster_q[cid_int] = null_q
            else:
                mask = sample_clusters == cid_int
                cluster_q[cid_int] = _exact_augmented_quantile(
                    cal_scores[mask], self.alpha
                )
        for k in range(self.num_classes):
            cid_int = int(self.cluster_assignments[k].item())
            self.q_hats[k] = cluster_q[cid_int]

    def calibrate(self, dataloader: Iterable[tuple[torch.Tensor, ...]]) -> None:
        """Calibrate cluster-level thresholds on calibration data."""
        self.base_model.eval()
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(self.device)
                y = _classification_labels(batch).to(self.device)
                probs = torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
                u = self._sample_u(probs.shape[0], probs.dtype, probs.device)
                s_mat = self._score_matrix(probs, u)
                scores.append(s_mat.gather(1, y.view(-1, 1)).squeeze(1))
                labels.append(y)
        self.calibrate_from_scores(torch.cat(scores), torch.cat(labels))

    def predict_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Construct prediction sets using each class's assigned cluster threshold."""
        x = batch[0]
        y = _classification_labels(batch)
        probs = torch.softmax(cast(torch.Tensor, self.base_model(x)), dim=1)
        u = self._sample_u(probs.shape[0], probs.dtype, probs.device)
        s_mat = self._score_matrix(probs, u)
        prediction_sets = s_mat <= self.q_hats.unsqueeze(0)
        return {
            "probs": probs,
            "prediction_set": prediction_sets,
            "y_hat": torch.argmax(probs, dim=1),
            "target": y,
        }

    def test_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        out = self.predict_step(batch, batch_idx)
        self.test_uq_metrics.update(out["prediction_set"], out["target"])
        return out
