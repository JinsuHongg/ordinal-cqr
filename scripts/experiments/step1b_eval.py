"""Step 1-B evaluation: unified multi-quantile QR training and OCQR calibration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import medmnist  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import torch
from loguru import logger
from medmnist import INFO  # pyright: ignore[reportMissingTypeStubs]
from omegaconf import OmegaConf
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms  # pyright: ignore[reportMissingTypeStubs]

from ordinal_cqr.experiments.prediction_artifacts import (
    evaluate,
    wilson_confidence_interval,
)
from ordinal_cqr.explainability import apply_ordinal_postprocessing
from ordinal_cqr.explainability.poshoc_uc import (
    _exact_augmented_quantile,  # pyright: ignore[reportPrivateUsage]
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    cast(Any, torch).manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_sha256(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _load_manifest_splits(manifest_path: Path) -> dict[str, list[dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = cast(dict[str, Any], json.loads(line))
            splits[str(row["canonical_split"])].append(row)
    return splits


class _ManifestQRDataset(Dataset[tuple[torch.Tensor, int, float, str]]):
    """Dataset returning ``(image, Y_ord, Z, sample_id)`` in exact manifest order."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        dataset_name: str,
        data_dir: Path,
        *,
        image_size: int,
        norm_mean: Sequence[float],
        norm_std: Sequence[float],
        is_train: bool,
        random_horizontal_flip: bool,
    ) -> None:
        self.records = records
        self.dataset_name = dataset_name
        ops: list[Any] = []
        if dataset_name == "utkface":
            ops.append(transforms.Resize((image_size, image_size)))  # pyright: ignore[reportUnknownMemberType]
        if is_train and random_horizontal_flip:
            ops.append(transforms.RandomHorizontalFlip())  # pyright: ignore[reportUnknownMemberType]
        ops.extend(
            [
                transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                transforms.Normalize(mean=list(norm_mean), std=list(norm_std)),  # pyright: ignore[reportUnknownMemberType]
            ]
        )
        self._transform = transforms.Compose(ops)  # pyright: ignore[reportUnknownMemberType]

        if dataset_name == "retinamnist":
            info = cast(dict[str, Any], INFO["retinamnist"])
            data_cls: Any = getattr(medmnist, str(info["python_class"]))
            self._splits: dict[str, Any] = {
                split: data_cls(split=split, download=False, root=str(data_dir))
                for split in ("train", "val", "test")
            }
            self._utk_root = data_dir
        elif dataset_name == "utkface":
            self._splits = {}
            nested = data_dir / "extracted" / "UTKFace"
            self._utk_root = nested if nested.is_dir() else data_dir
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float, str]:
        rec = self.records[idx]
        y_ord = int(rec["Y_ord"])
        z_val = float(rec["Z"])
        sample_id = str(rec["sample_id"])
        if self.dataset_name == "retinamnist":
            img, label = self._splits[str(rec["source_split"])][int(rec["source_index"])]
            if int(label[0]) != y_ord:
                raise ValueError(
                    f"Manifest mismatch for {sample_id}: expected {y_ord}, got {int(label[0])}."
                )
            return cast(torch.Tensor, self._transform(img)), y_ord, z_val, sample_id

        filename = sample_id.split("utkface:", 1)[1]
        with Image.open(self._utk_root / filename) as image:
            tensor = cast(torch.Tensor, self._transform(image.convert("RGB")))
        return tensor, y_ord, z_val, sample_id


def _build_qr_backbone(
    architecture: str, num_quantiles: int, dropout: float
) -> nn.Module:
    if architecture == "resnet18":
        model: Any = models.resnet18(weights=None)  # pyright: ignore[reportUnknownMemberType]
    elif architecture == "resnet34":
        model = models.resnet34(weights=None)  # pyright: ignore[reportUnknownMemberType]
    else:
        raise ValueError(f"Unsupported QR architecture: {architecture}")
    in_features = int(model.fc.in_features)
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_quantiles))
    return cast(nn.Module, model)


def multi_quantile_pinball_loss(
    preds: torch.Tensor, targets: torch.Tensor, quantiles: torch.Tensor
) -> torch.Tensor:
    """Compute mean pinball loss across batch samples and all target quantiles."""
    diff = targets.unsqueeze(1) - preds
    q = quantiles.view(1, -1)
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()


def resolve_quantile_pair_indices(
    quantiles: Sequence[float], alpha: float, tol: float = 1e-6
) -> tuple[int, int]:
    """Return ``(lower_idx, upper_idx)`` matching ``(alpha/2, 1-alpha/2)``."""
    target_lo = alpha / 2.0
    target_hi = 1.0 - alpha / 2.0
    lo_matches = [i for i, q in enumerate(quantiles) if abs(q - target_lo) <= tol]
    hi_matches = [i for i, q in enumerate(quantiles) if abs(q - target_hi) <= tol]
    if not lo_matches or not hi_matches:
        raise ValueError(
            f"Quantiles {list(quantiles)} do not contain pair ({target_lo}, {target_hi}) for alpha={alpha}."
        )
    return lo_matches[0], hi_matches[0]


def _predict_split_quantiles(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int, float, str]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    preds_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    z_list: list[torch.Tensor] = []
    sample_ids: list[str] = []
    with torch.no_grad():
        for x, y, z, ids in loader:
            preds = cast(torch.Tensor, model(x.to(device))).cpu()
            preds_list.append(preds)
            y_list.append(y.long())
            z_list.append(z.float())
            sample_ids.extend(list(ids))
    return {
        "quantiles": torch.cat(preds_list, dim=0),
        "y": torch.cat(y_list, dim=0),
        "z": torch.cat(z_list, dim=0),
        "sample_ids": sample_ids,
    }


def _evaluate_val_loss(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int, float, str]],
    q_tensor: torch.Tensor,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for x, _y, z, _ids in loader:
            x_dev = x.to(device)
            z_dev = z.float().to(device)
            loss = multi_quantile_pinball_loss(
                cast(torch.Tensor, model(x_dev)), z_dev, q_tensor
            )
            bs = int(z_dev.shape[0])
            total_loss += float(loss.item()) * bs
            total_count += bs
    return total_loss / max(1, total_count)


def _train_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int, float, str]],
    optimizer: torch.optim.Optimizer,
    q_tensor: torch.Tensor,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0
    for x, _y, z, _ids in loader:
        optimizer.zero_grad(set_to_none=True)
        x_dev = x.to(device)
        z_dev = z.float().to(device)
        loss = multi_quantile_pinball_loss(
            cast(torch.Tensor, model(x_dev)), z_dev, q_tensor
        )
        cast(Any, loss).backward()
        optimizer.step()
        bs = int(z_dev.shape[0])
        total_loss += float(loss.item()) * bs
        total_count += bs
    return total_loss / max(1, total_count)


def _make_loader(
    records: list[dict[str, Any]],
    dataset_name: str,
    data_dir: Path,
    *,
    image_size: int,
    norm_mean: Sequence[float],
    norm_std: Sequence[float],
    is_train: bool,
    random_horizontal_flip: bool,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader[tuple[torch.Tensor, int, float, str]]:
    ds = _ManifestQRDataset(
        records,
        dataset_name,
        data_dir,
        image_size=image_size,
        norm_mean=norm_mean,
        norm_std=norm_std,
        is_train=is_train,
        random_horizontal_flip=random_horizontal_flip,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _resolve_wandb_mode(
    wandb_cfg: dict[str, Any], mode_override: str | None = None
) -> str:
    """Resolve wandb mode from CLI override, environment, or YAML config."""
    if mode_override is not None:
        return mode_override
    env_mode = os.environ.get("WANDB_MODE")
    if env_mode:
        return env_mode.strip().lower()
    return "offline" if bool(wandb_cfg.get("offline", True)) else "online"


def _init_wandb_run(
    *,
    wandb_cfg: dict[str, Any] | None,
    mode_override: str | None,
    dataset_name: str,
    seed: int,
    architecture: str,
    output_root: Path,
    run_config: dict[str, Any],
) -> Any | None:
    """Initialize a wandb run for QR training when enabled, else return None."""
    if not wandb_cfg or not bool(wandb_cfg.get("enabled", True)):
        return None
    mode = _resolve_wandb_mode(wandb_cfg, mode_override=mode_override)
    if mode == "disabled":
        return None
    if mode not in {"online", "offline"}:
        raise ValueError(f"Unsupported wandb mode: {mode}")

    # Lazy import avoids wandb startup overhead during calibration-only runs.
    import wandb

    save_dir = Path(str(wandb_cfg.get("save_dir") or output_root))
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_entity = os.environ.get("WANDB_ENTITY") or wandb_cfg.get("entity")
    entity = None if raw_entity in (None, "", "null", "None") else str(raw_entity)
    raw_tags = wandb_cfg.get("tags", wandb_cfg.get("tag", []))
    tags = [str(tag) for tag in cast(Sequence[Any], raw_tags)]
    tags.extend([dataset_name, f"seed{seed}"])

    return cast(Any, wandb).init(
        entity=entity,
        project=str(wandb_cfg.get("project", "uncertainty-medmnist_classification")),
        group=f"step1b_{dataset_name}",
        name=f"{dataset_name}_{architecture}_mqr_seed{seed}",
        dir=str(save_dir),
        mode=mode,
        save_code=bool(wandb_cfg.get("save_code", False)),
        notes=str(wandb_cfg.get("notes", "")),
        tags=tags,
        config=run_config,
    )


def _finish_wandb_run(
    run: Any | None,
    *,
    exit_code: int = 0,
    summary: dict[str, Any] | None = None,
) -> None:
    """Record optional final summary fields and close an active wandb run."""
    if run is None:
        return
    if summary:
        for key, value in summary.items():
            run.summary[key] = value
    run.finish(exit_code=exit_code)


def train_multiquantile_qr(
    *,
    dataset_name: str,
    seed: int,
    ds_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    quantiles: list[float],
    output_root: Path,
    config_sha256: str,
    max_epochs_override: int | None = None,
    wandb_cfg: dict[str, Any] | None = None,
    wandb_mode_override: str | None = None,
) -> Path:
    """Train one multi-quantile ResNet QR model and cache val/cal/test predictions."""
    start = time.perf_counter()
    _seed_everything(seed)
    device = _resolve_device(str(train_cfg.get("device", "auto")))
    data_dir = Path(str(ds_cfg["data_dir"]))
    manifest_path = Path(str(ds_cfg["manifest_path"]))
    manifest_sha256 = _sha256_file(manifest_path)
    image_size = int(ds_cfg.get("image_size", 128))
    norm_mean = [float(v) for v in ds_cfg.get("norm_mean", [0.5])]
    norm_std = [float(v) for v in ds_cfg.get("norm_std", [0.5])]
    flip = bool(ds_cfg.get("random_horizontal_flip", False))
    batch_size = int(train_cfg.get("batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 4))
    max_epochs = (
        int(max_epochs_override)
        if max_epochs_override is not None
        else int(train_cfg.get("max_epochs", 100))
    )
    lr = float(train_cfg.get("learning_rate", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    dropout = float(train_cfg.get("dropout", 0.5))
    architecture = str(train_cfg.get("architecture", "resnet18"))
    pin_memory = device.type == "cuda"

    run_config: dict[str, Any] = {
        "dataset": dataset_name,
        "seed": seed,
        "num_classes": int(ds_cfg["num_classes"]),
        "thresholds": [float(t) for t in ds_cfg["thresholds"]],
        "quantiles": quantiles,
        "architecture": architecture,
        "dropout": dropout,
        "optimizer": str(train_cfg.get("optimizer", "adamw")),
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "config_sha256": config_sha256,
        "manifest_sha256": manifest_sha256,
    }
    wandb_run = _init_wandb_run(
        wandb_cfg=wandb_cfg,
        mode_override=wandb_mode_override,
        dataset_name=dataset_name,
        seed=seed,
        architecture=architecture,
        output_root=output_root,
        run_config=run_config,
    )
    wandb_exit_code = 1
    wandb_summary: dict[str, Any] | None = None
    try:
        splits = _load_manifest_splits(manifest_path)
        train_loader = _make_loader(
            splits["train"],
            dataset_name,
            data_dir,
            image_size=image_size,
            norm_mean=norm_mean,
            norm_std=norm_std,
            is_train=True,
            random_horizontal_flip=flip,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = _make_loader(
            splits["validation"],
            dataset_name,
            data_dir,
            image_size=image_size,
            norm_mean=norm_mean,
            norm_std=norm_std,
            is_train=False,
            random_horizontal_flip=False,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        cal_loader = _make_loader(
            splits["calibration"],
            dataset_name,
            data_dir,
            image_size=image_size,
            norm_mean=norm_mean,
            norm_std=norm_std,
            is_train=False,
            random_horizontal_flip=False,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        test_loader = _make_loader(
            splits["test"],
            dataset_name,
            data_dir,
            image_size=image_size,
            norm_mean=norm_mean,
            norm_std=norm_std,
            is_train=False,
            random_horizontal_flip=False,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        model = _build_qr_backbone(architecture, len(quantiles), dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        q_tensor = torch.tensor(quantiles, dtype=torch.float32, device=device)

        best_val_loss = math.inf
        best_epoch = -1
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, float | int]] = []

        for epoch in range(max_epochs):
            tr_loss = _train_epoch(model, train_loader, optimizer, q_tensor, device)
            val_loss = _evaluate_val_loss(model, val_loader, q_tensor, device)
            history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "epoch": epoch,
                        "train_loss": tr_loss,
                        "val_loss": val_loss,
                        "best_val_loss": best_val_loss,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                    },
                    step=epoch,
                )

        if best_state is None:
            raise RuntimeError("Training completed without recording a valid checkpoint.")

        ckpt_dir = output_root / "checkpoints"
        cache_dir = output_root / "cache"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = ckpt_dir / f"{dataset_name}_qr_seed{seed}.pt"
        ckpt_payload = {
            "model": best_state,
            "epoch": best_epoch,
            "validation_loss": best_val_loss,
            "quantiles": quantiles,
            "architecture": architecture,
            "dropout": dropout,
            "config_sha256": config_sha256,
            "history": history,
        }
        cast(Any, torch).save(ckpt_payload, ckpt_path)

        model.load_state_dict(best_state, strict=True)
        model.to(device)

        train_wall = time.perf_counter() - start
        cache_payload: dict[str, Any] = {
            "dataset": dataset_name,
            "seed": seed,
            "num_classes": int(ds_cfg["num_classes"]),
            "thresholds": [float(t) for t in ds_cfg["thresholds"]],
            "quantiles": quantiles,
            "architecture": architecture,
            "config_sha256": config_sha256,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_epoch": best_epoch,
            "checkpoint_val_loss": best_val_loss,
            "train_wall_seconds": train_wall,
        }
        for key_prefix, loader in (
            ("val", val_loader),
            ("cal", cal_loader),
            ("test", test_loader),
        ):
            split_data = _predict_split_quantiles(model, loader, device)
            for subkey, value in split_data.items():
                cache_payload[f"{key_prefix}_{subkey}"] = value

        cache_path = cache_dir / f"{dataset_name}_seed{seed}_quantiles.pt"
        cast(Any, torch).save(cache_payload, cache_path)
        wandb_summary = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "train_wall_seconds": train_wall,
            "checkpoint_path": str(ckpt_path),
            "cache_path": str(cache_path),
        }
        wandb_exit_code = 0
        logger.info(
            f"Trained {dataset_name} multi-quantile QR seed={seed} "
            f"(best_epoch={best_epoch}, val_loss={best_val_loss:.4f}, wall={train_wall:.1f}s)"
        )
        return cache_path
    finally:
        _finish_wandb_run(wandb_run, exit_code=wandb_exit_code, summary=wandb_summary)


def _ocqr_raw_sets(
    lower: torch.Tensor,
    upper: torch.Tensor,
    q_corr: torch.Tensor,
    thresholds: Sequence[float],
) -> torch.Tensor:
    """Compute candidate-specific raw OCQR membership via interval-bin intersection."""
    batch_size = lower.shape[0]
    num_classes = len(thresholds) + 1
    q_vec = (
        q_corr.view(1, 1).expand(batch_size, num_classes)
        if q_corr.ndim == 0
        else q_corr.view(1, num_classes).expand(batch_size, num_classes)
    )
    lo_exp = lower.unsqueeze(1) - q_vec
    hi_exp = upper.unsqueeze(1) + q_vec
    nonempty = lo_exp <= hi_exp

    b_lo = torch.tensor([-math.inf, *thresholds], dtype=lower.dtype, device=lower.device).view(1, -1)
    b_hi = torch.tensor([*thresholds, math.inf], dtype=lower.dtype, device=lower.device).view(1, -1)
    return nonempty & (hi_exp >= b_lo) & (lo_exp < b_hi)


def _z_to_point_class(z_est: torch.Tensor, thresholds: Sequence[float]) -> torch.Tensor:
    bounds = torch.tensor(list(thresholds), dtype=z_est.dtype, device=z_est.device)
    return torch.bucketize(z_est, bounds, right=True)


def _run_ocqr_variant(
    *,
    variant_spec: dict[str, Any],
    defaults: dict[str, Any],
    cal_q: torch.Tensor,
    cal_z: torch.Tensor,
    cal_y: torch.Tensor,
    test_q: torch.Tensor,
    thresholds: Sequence[float],
    quantiles: Sequence[float],
    num_classes: int,
    alpha: float,
) -> dict[str, Any]:
    class_wise = bool(variant_spec.get("class_wise", defaults.get("class_wise", True)))
    apply_fallback = bool(
        variant_spec.get(
            "apply_empty_set_fallback", defaults.get("apply_empty_set_fallback", True)
        )
    )
    apply_hull = bool(
        variant_spec.get("enforce_ordinal_hull", defaults.get("enforce_ordinal_hull", True))
    )
    clip_nonneg = bool(
        variant_spec.get(
            "clip_corrections_nonnegative",
            defaults.get("clip_corrections_nonnegative", False),
        )
    )
    lo_idx, hi_idx = resolve_quantile_pair_indices(quantiles, alpha)

    cal_start = time.perf_counter()
    c_lo = torch.minimum(cal_q[:, lo_idx], cal_q[:, hi_idx])
    c_hi = torch.maximum(cal_q[:, lo_idx], cal_q[:, hi_idx])
    cal_scores = torch.maximum(c_lo - cal_z, cal_z - c_hi)
    if class_wise:
        q_corr = torch.empty(num_classes, dtype=cal_scores.dtype)
        for k in range(num_classes):
            q_corr[k] = _exact_augmented_quantile(cal_scores[cal_y == k], alpha)
    else:
        q_corr = _exact_augmented_quantile(cal_scores, alpha)
    if clip_nonneg:
        q_corr = torch.clamp_min(q_corr, 0.0)
    cal_seconds = time.perf_counter() - cal_start

    inf_start = time.perf_counter()
    t_lo = torch.minimum(test_q[:, lo_idx], test_q[:, hi_idx])
    t_hi = torch.maximum(test_q[:, lo_idx], test_q[:, hi_idx])
    raw_sets = _ocqr_raw_sets(t_lo, t_hi, q_corr, thresholds)
    post = apply_ordinal_postprocessing(
        raw_sets,
        apply_empty_fallback=apply_fallback,
        apply_ordinal_hull=apply_hull,
    )
    inf_seconds = time.perf_counter() - inf_start
    point_pred = _z_to_point_class(0.5 * (t_lo + t_hi), thresholds)

    return {
        "raw_sets": post["raw"],
        "final_sets": post["final"],
        "fallback_activated": post["fallback_activated"],
        "hull_activated": post["hull_activated"],
        "point_prediction": point_pred,
        "lower": t_lo,
        "upper": t_hi,
        "calibration_seconds": cal_seconds,
        "inference_seconds": inf_seconds,
        "meta": {
            "class_wise": class_wise,
            "apply_empty_set_fallback": apply_fallback,
            "enforce_ordinal_hull": apply_hull,
            "clip_corrections_nonnegative": clip_nonneg,
            "lower_quantile_level": float(quantiles[lo_idx]),
            "upper_quantile_level": float(quantiles[hi_idx]),
            "q_corr": (
                [float(v.item()) for v in q_corr]
                if q_corr.ndim == 1
                else float(q_corr.item())
            ),
        },
    }


def _rows_from_ocqr(
    *,
    sample_ids: list[str],
    y_true: torch.Tensor,
    z_true: torch.Tensor,
    res: dict[str, Any],
) -> list[dict[str, Any]]:
    raw_sets = cast(torch.Tensor, res["raw_sets"])
    final_sets = cast(torch.Tensor, res["final_sets"])
    fb = cast(torch.Tensor, res["fallback_activated"])
    hl = cast(torch.Tensor, res["hull_activated"])
    pt = cast(torch.Tensor, res["point_prediction"])
    lo = cast(torch.Tensor, res["lower"])
    hi = cast(torch.Tensor, res["upper"])
    rows: list[dict[str, Any]] = []
    for i, sample_id in enumerate(sample_ids):
        rows.append(
            {
                "sample_id": sample_id,
                "Y_ord": int(y_true[i].item()),
                "Z": float(z_true[i].item()),
                "point_prediction": int(pt[i].item()),
                "prediction_set_raw": [
                    int(v)
                    for v in cast(list[int], cast(Any, torch.where(raw_sets[i])[0]).tolist())
                ],
                "prediction_set_final": [
                    int(v)
                    for v in cast(list[int], cast(Any, torch.where(final_sets[i])[0]).tolist())
                ],
                "fallback_activated": bool(fb[i].item()),
                "hull_activated": bool(hl[i].item()),
                "lower_quantile": float(lo[i].item()),
                "upper_quantile": float(hi[i].item()),
            }
        )
    return rows


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _update_readme(
    output_root: Path,
    summary_rows: list[dict[str, Any]],
    datasets: list[str],
    seeds: list[int],
    alphas: list[float],
    methods: list[str],
    highlight_alpha: float,
    step1a_summary_csv: Path | None,
) -> None:
    readme_path = output_root / "README.md"
    alpha_rows = [
        r for r in summary_rows if abs(float(r["alpha"]) - highlight_alpha) < 1e-6
    ]
    lines = [
        "| Dataset | Method | Marginal (%) | Macro (%) | Worst-Class (%) | Mean Size | Frag. (%) | Hull Rate (%) | Hull Infl. |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in alpha_rows:
        lines.append(
            "| {dataset} | {method} | {marg:.1f}±{marg_std:.1f} | {mac:.1f}±{mac_std:.1f} | "
            "{worst:.1f}±{worst_std:.1f} | {size:.2f}±{size_std:.2f} | {frag:.1f} | {hull:.1f} | {infl:.3f} |".format(
                dataset=r["dataset"],
                method=r["method"],
                marg=100.0 * float(r["marginal_coverage_mean"]),
                marg_std=100.0 * float(r["marginal_coverage_std"]),
                mac=100.0 * float(r["macro_class_coverage_mean"]),
                mac_std=100.0 * float(r["macro_class_coverage_std"]),
                worst=100.0 * float(r["worst_class_coverage_mean"]),
                worst_std=100.0 * float(r["worst_class_coverage_std"]),
                size=float(r["mean_set_size_mean"]),
                size_std=float(r["mean_set_size_std"]),
                frag=100.0 * float(r["fragmented_set_rate_mean"]),
                hull=100.0 * float(r["hull_activation_rate_mean"]),
                infl=float(r["hull_inflation_mean"]),
            )
        )
    compare_note = (
        f"- **Step 1-A Comparison**: `{step1a_summary_csv}`"
        if step1a_summary_csv is not None and step1a_summary_csv.is_file()
        else "- **Step 1-A Comparison**: N/A"
    )
    content = "\n".join(
        [
            "# Step 1-B Experiment Summary (`journal_v1/step1b`)",
            "",
            f"- **Status**: Completed ({datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')})",
            f"- **Datasets**: `{', '.join(datasets)}`",
            f"- **Seeds**: `{seeds}`",
            f"- **Alphas**: `{alphas}`",
            f"- **Methods ({len(methods)})**: `{', '.join(methods)}`",
            compare_note,
            "",
            f"## Summary at `alpha = {highlight_alpha:.2f}`",
            "",
            *lines,
            "",
            "## Artifacts",
            "",
            "- `checkpoints/`: `{dataset}_qr_seed{s}.pt`",
            "- `cache/`: `{dataset}_seed{s}_quantiles.pt`",
            "- `predictions/`: `{dataset}_{method}_alpha{a}_seed{s}_predictions.jsonl`",
            "- `metrics/`: `{dataset}_{method}_alpha{a}_seed{s}_metrics.json`",
            "- `summary/`: `step1b_run_results.csv`, `step1b_summary.csv`, `step1b_per_class_ci.csv`, `step1b_set_size_dist.csv`, `step1b_provenance.json`",
            "",
        ]
    )
    readme_path.write_text(content, encoding="utf-8")


def load_step1b_config(config_path: Path) -> dict[str, Any]:
    """Load and resolve Step 1-B YAML configuration with deterministic SHA-256."""
    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )
    section = dict(cast(dict[str, Any], raw.get("step1b", raw)))
    section["config_sha256"] = _config_sha256(section)
    return section


def run_calibrate_suite(
    *,
    output_root: Path,
    datasets: list[str],
    seeds: list[int],
    alphas: list[float],
    methods: list[str],
    method_specs: dict[str, dict[str, Any]],
    defaults: dict[str, Any],
    calibrate_cfg: dict[str, Any],
    config_sha256: str,
    step1a_summary_csv: Path | None = None,
    update_readme: bool = True,
) -> None:
    """Evaluate all configured OCQR variants across alphas from cached quantile predictions."""
    pred_dir = output_root / "predictions"
    metric_dir = output_root / "metrics"
    summary_dir = output_root / "summary"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    highlight_alpha = float(calibrate_cfg.get("readme_highlight_alpha", 0.10))
    run_rows: list[dict[str, Any]] = []
    cache_provenance: list[dict[str, Any]] = []
    per_class_acc: dict[tuple[str, str, float, int], list[dict[str, Any]]] = defaultdict(list)
    size_dist_acc: dict[tuple[str, str, float], list[dict[str, float]]] = defaultdict(list)

    for dataset_name in datasets:
        for seed in seeds:
            cache_path = output_root / "cache" / f"{dataset_name}_seed{seed}_quantiles.pt"
            if not cache_path.is_file():
                raise FileNotFoundError(f"Missing cached quantiles: {cache_path}")
            cached = cast(
                dict[str, Any],
                cast(Any, torch).load(cache_path, map_location="cpu", weights_only=False),
            )
            num_classes = int(cached["num_classes"])
            thresholds = [float(t) for t in cached["thresholds"]]
            quantiles = [float(q) for q in cached["quantiles"]]
            cal_q = cast(torch.Tensor, cached["cal_quantiles"]).float()
            cal_z = cast(torch.Tensor, cached["cal_z"]).float()
            cal_y = cast(torch.Tensor, cached["cal_y"]).long()
            test_q = cast(torch.Tensor, cached["test_quantiles"]).float()
            test_z = cast(torch.Tensor, cached["test_z"]).float()
            test_y = cast(torch.Tensor, cached["test_y"]).long()
            sample_ids = cast(list[str], cached["test_sample_ids"])

            cache_provenance.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "cache_path": str(cache_path),
                    "manifest_sha256": cached.get("manifest_sha256"),
                    "checkpoint_path": cached.get("checkpoint_path"),
                    "checkpoint_epoch": cached.get("checkpoint_epoch"),
                    "checkpoint_val_loss": cached.get("checkpoint_val_loss"),
                    "train_wall_seconds": cached.get("train_wall_seconds"),
                }
            )

            for alpha in alphas:
                for method in methods:
                    spec = method_specs[method]
                    res = _run_ocqr_variant(
                        variant_spec=spec,
                        defaults=defaults,
                        cal_q=cal_q,
                        cal_z=cal_z,
                        cal_y=cal_y,
                        test_q=test_q,
                        thresholds=thresholds,
                        quantiles=quantiles,
                        num_classes=num_classes,
                        alpha=alpha,
                    )
                    rows = _rows_from_ocqr(
                        sample_ids=sample_ids,
                        y_true=test_y,
                        z_true=test_z,
                        res=res,
                    )
                    pred_path = (
                        pred_dir
                        / f"{dataset_name}_{method}_alpha{alpha:.2f}_seed{seed}_predictions.jsonl"
                    )
                    with pred_path.open("w", encoding="utf-8") as handle:
                        for row in rows:
                            handle.write(json.dumps(row) + "\n")

                    eval_out = evaluate(rows, k=num_classes, alpha=alpha, ocqr=True)
                    eval_out["runtime"] = {
                        "calibration_seconds": float(res["calibration_seconds"]),
                        "inference_seconds": float(res["inference_seconds"]),
                    }
                    eval_out["method_meta"] = res["meta"]
                    eval_out["provenance"] = {
                        "config_sha256": config_sha256,
                        "manifest_sha256": cached.get("manifest_sha256"),
                        "checkpoint_path": cached.get("checkpoint_path"),
                        "checkpoint_epoch": cached.get("checkpoint_epoch"),
                    }
                    metric_path = (
                        metric_dir
                        / f"{dataset_name}_{method}_alpha{alpha:.2f}_seed{seed}_metrics.json"
                    )
                    metric_path.write_text(json.dumps(eval_out, indent=2), encoding="utf-8")

                    agg = cast(dict[str, float], eval_out["aggregate"])
                    run_rows.append(
                        {
                            "dataset": dataset_name,
                            "method": method,
                            "alpha": alpha,
                            "target_coverage": 1.0 - alpha,
                            "seed": seed,
                            "marginal_coverage": agg["marginal_coverage"],
                            "macro_class_coverage": agg["macro_class_coverage"],
                            "worst_class_coverage": agg["worst_class_coverage"],
                            "mean_set_size": agg["mean_set_size"],
                            "full_set_rate": agg["full_set_rate"],
                            "fragmented_set_rate": agg["fragmented_set_rate"],
                            "raw_empty_rate": agg["raw_empty_rate"],
                            "fallback_activation_rate": agg["fallback_activation_rate"],
                            "hull_activation_rate": agg["hull_activation_rate"],
                            "hull_inflation": agg["hull_inflation"],
                            "avg_sfs": agg["avg_sfs"],
                            "avg_mdj": agg["avg_mdj"],
                            "ccr": agg["ccr"],
                            "calibration_ms": 1000.0 * float(res["calibration_seconds"]),
                            "inference_ms": 1000.0 * float(res["inference_seconds"]),
                        }
                    )
                    for pc in cast(list[dict[str, Any]], eval_out["per_class"]):
                        per_class_acc[(dataset_name, method, alpha, int(pc["class_id"]))].append(pc)
                    size_dist_acc[(dataset_name, method, alpha)].append(
                        cast(dict[str, float], eval_out["set_size_distribution"]["rates"])
                    )

    _write_csv(summary_dir / "step1b_run_results.csv", run_rows)
    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(str(row["dataset"]), str(row["method"]), float(row["alpha"]))].append(row)

    metric_cols = [
        "marginal_coverage",
        "macro_class_coverage",
        "worst_class_coverage",
        "mean_set_size",
        "full_set_rate",
        "fragmented_set_rate",
        "raw_empty_rate",
        "fallback_activation_rate",
        "hull_activation_rate",
        "hull_inflation",
        "ccr",
        "calibration_ms",
        "inference_ms",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (dataset_name, method, alpha), grp in sorted(grouped.items()):
        s_row: dict[str, Any] = {
            "dataset": dataset_name,
            "method": method,
            "alpha": alpha,
            "target_coverage": 1.0 - alpha,
            "n_runs": len(grp),
        }
        for col in metric_cols:
            m_val, s_val = _mean_std([float(r[col]) for r in grp])
            s_row[f"{col}_mean"] = m_val
            s_row[f"{col}_std"] = s_val
        summary_rows.append(s_row)
    _write_csv(summary_dir / "step1b_summary.csv", summary_rows)

    per_class_rows: list[dict[str, Any]] = []
    for (dataset_name, method, alpha, cid), grp in sorted(per_class_acc.items()):
        cov_m, cov_s = _mean_std([float(r["coverage"]) for r in grp])
        size_m, size_s = _mean_std([float(r["mean_set_size"]) for r in grp])
        count = int(grp[0]["count"])
        ci_low, ci_high = wilson_confidence_interval(round(cov_m * count), count)
        per_class_rows.append(
            {
                "dataset": dataset_name,
                "method": method,
                "alpha": alpha,
                "class_id": cid,
                "test_count": count,
                "coverage_mean": cov_m,
                "coverage_std": cov_s,
                "wilson_ci95_low": ci_low,
                "wilson_ci95_high": ci_high,
                "mean_set_size_mean": size_m,
                "mean_set_size_std": size_s,
            }
        )
    _write_csv(summary_dir / "step1b_per_class_ci.csv", per_class_rows)

    size_rows: list[dict[str, Any]] = []
    for (dataset_name, method, alpha), grp in sorted(size_dist_acc.items()):
        row_out: dict[str, Any] = {
            "dataset": dataset_name,
            "method": method,
            "alpha": alpha,
        }
        for size_key in sorted(grp[0].keys(), key=int):
            m_val, s_val = _mean_std([float(d[size_key]) for d in grp])
            row_out[f"size_{size_key}_rate_mean"] = m_val
            row_out[f"size_{size_key}_rate_std"] = s_val
        size_rows.append(row_out)
    _write_csv(summary_dir / "step1b_set_size_dist.csv", size_rows)

    provenance_payload = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config_sha256": config_sha256,
        "datasets": datasets,
        "seeds": seeds,
        "alphas": alphas,
        "methods": methods,
        "caches": cache_provenance,
    }
    (summary_dir / "step1b_provenance.json").write_text(
        json.dumps(provenance_payload, indent=2), encoding="utf-8"
    )
    if update_readme:
        _update_readme(
            output_root,
            summary_rows,
            datasets,
            seeds,
            alphas,
            methods,
            highlight_alpha,
            step1a_summary_csv,
        )
    logger.info(f"Step 1-B calibration summary written to {summary_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1-B multi-quantile OCQR suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="Train unified multi-quantile QR model for one dataset/seed")
    p_tr.add_argument("--config", type=Path, required=True)
    p_tr.add_argument("--dataset", required=True, choices=("retinamnist", "utkface"))
    p_tr.add_argument("--seed", type=int, required=True)
    p_tr.add_argument("--output-root", type=Path, default=None)
    p_tr.add_argument("--max-epochs", type=int, default=None)
    p_tr.add_argument("--no-wandb", action="store_true")
    p_tr.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=None,
    )

    p_cal = sub.add_parser("calibrate", help="Run OCQR variants across alphas on cached quantiles")
    p_cal.add_argument("--config", type=Path, required=True)
    p_cal.add_argument("--output-root", type=Path, default=None)
    p_cal.add_argument("--datasets", nargs="+", default=None)
    p_cal.add_argument("--seeds", nargs="+", type=int, default=None)
    p_cal.add_argument("--alphas", nargs="+", type=float, default=None)
    p_cal.add_argument("--methods", nargs="+", default=None)
    p_cal.add_argument("--no-update-readme", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_step1b_config(Path(args.config))
    output_root = Path(
        args.output_root
        or os.environ.get("STEP1B_OUTPUT_ROOT")
        or cfg["output_root"]
    )
    if args.command == "train":
        ds_name = str(args.dataset)
        ds_cfg = cast(dict[str, dict[str, Any]], cfg["datasets"])[ds_name]
        wandb_cfg_raw = cfg.get("wandb")
        wandb_cfg = (
            dict(cast(dict[str, Any], wandb_cfg_raw))
            if wandb_cfg_raw is not None
            else None
        )
        wandb_mode_override = (
            "disabled"
            if bool(args.no_wandb)
            else cast(str | None, args.wandb_mode)
        )
        train_multiquantile_qr(
            dataset_name=ds_name,
            seed=int(args.seed),
            ds_cfg=ds_cfg,
            train_cfg=cast(dict[str, Any], cfg["train"]),
            quantiles=[float(q) for q in cfg["quantiles"]],
            output_root=output_root,
            config_sha256=str(cfg["config_sha256"]),
            max_epochs_override=cast(int | None, args.max_epochs),
            wandb_cfg=wandb_cfg,
            wandb_mode_override=wandb_mode_override,
        )
    elif args.command == "calibrate":
        cal_cfg = cast(dict[str, Any], cfg["calibrate"])
        defaults = dict(cast(dict[str, Any], cal_cfg["defaults"]))
        method_specs = {
            k: dict(v)
            for k, v in cast(dict[str, dict[str, Any]], cal_cfg["methods"]).items()
        }
        datasets = (
            [str(d) for d in args.datasets]
            if args.datasets is not None
            else list(cast(dict[str, Any], cfg["datasets"]).keys())
        )
        seeds = (
            [int(s) for s in args.seeds]
            if args.seeds is not None
            else [int(s) for s in cfg["seeds"]]
        )
        alphas = (
            [float(a) for a in args.alphas]
            if args.alphas is not None
            else [float(a) for a in cfg["alphas"]]
        )
        methods = (
            [str(m) for m in args.methods]
            if args.methods is not None
            else list(method_specs.keys())
        )
        step1a_csv_raw = cfg.get("step1a_summary_csv")
        run_calibrate_suite(
            output_root=output_root,
            datasets=datasets,
            seeds=seeds,
            alphas=alphas,
            methods=methods,
            method_specs=method_specs,
            defaults=defaults,
            calibrate_cfg=cal_cfg,
            config_sha256=str(cfg["config_sha256"]),
            step1a_summary_csv=Path(str(step1a_csv_raw)) if step1a_csv_raw else None,
            update_readme=(
                False if args.no_update_readme else bool(cal_cfg.get("update_readme", True))
            ),
        )


if __name__ == "__main__":
    main()
