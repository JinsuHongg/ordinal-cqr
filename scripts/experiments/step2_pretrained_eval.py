"""Step 2 controlled experiment: ImageNet-pretrained ResNet-18 (cls + multi-quantile QR)."""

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
from sklearn.cluster import KMeans  # pyright: ignore[reportMissingTypeStubs]
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms  # pyright: ignore[reportMissingTypeStubs]

from ordinal_cqr.experiments.prediction_artifacts import wilson_confidence_interval
from ordinal_cqr.explainability import (
    apply_ordinal_postprocessing,
    raps_prediction_sets,
    raps_scores,
    tune_raps_hyperparameters,
)
from ordinal_cqr.explainability.poshoc_uc import (
    _aps_scores,  # pyright: ignore[reportPrivateUsage]
    _exact_augmented_quantile,  # pyright: ignore[reportPrivateUsage]
    aps_prediction_sets,
    oaps_entry_scores,
    oaps_prediction_sets,
    randomized_aps_prediction_sets,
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


class _ManifestDataset(Dataset[tuple[torch.Tensor, int, float, str]]):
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


def build_resnet_backbone(
    architecture: str,
    weights_name: str | None,
    num_outputs: int,
    dropout: float,
) -> nn.Module:
    """Build a ResNet classifier or regressor with explicit weight initialization."""
    if architecture == "resnet18":
        weights = (
            None
            if weights_name in (None, "", "none", "None")
            else getattr(models.ResNet18_Weights, weights_name)
        )
        model: Any = models.resnet18(weights=weights)  # pyright: ignore[reportUnknownMemberType]
    elif architecture == "resnet34":
        weights = (
            None
            if weights_name in (None, "", "none", "None")
            else getattr(models.ResNet34_Weights, weights_name)
        )
        model = models.resnet34(weights=weights)  # pyright: ignore[reportUnknownMemberType]
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    in_features = int(model.fc.in_features)
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_outputs))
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
        raise ValueError(f"Quantiles {list(quantiles)} missing pair for alpha={alpha}.")
    return lo_matches[0], hi_matches[0]


def _resolve_wandb_mode(
    wandb_cfg: dict[str, Any], mode_override: str | None = None
) -> str:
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
    family: str,
    dataset_name: str,
    seed: int,
    architecture: str,
    output_root: Path,
    run_config: dict[str, Any],
) -> Any | None:
    if not wandb_cfg or not bool(wandb_cfg.get("enabled", True)):
        return None
    mode = _resolve_wandb_mode(wandb_cfg, mode_override=mode_override)
    if mode == "disabled":
        return None
    if mode not in {"online", "offline"}:
        raise ValueError(f"Unsupported wandb mode: {mode}")
    import wandb

    save_dir = Path(str(wandb_cfg.get("save_dir") or output_root))
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_entity = os.environ.get("WANDB_ENTITY") or wandb_cfg.get("entity")
    entity = None if raw_entity in (None, "", "null", "None") else str(raw_entity)
    tags = [str(t) for t in cast(Sequence[Any], wandb_cfg.get("tags", []))]
    tags.extend([family, dataset_name, f"seed{seed}"])
    return cast(Any, wandb).init(
        entity=entity,
        project=str(wandb_cfg.get("project", "ocqr-qr-training")),
        group=f"step2_pretrained_{dataset_name}_{family}",
        name=f"{dataset_name}_{architecture}_pt_{family}_seed{seed}",
        dir=str(save_dir),
        mode=mode,
        save_code=bool(wandb_cfg.get("save_code", False)),
        notes=str(wandb_cfg.get("notes", "")),
        tags=tags,
        config=run_config,
    )


def _finish_wandb_run(
    run: Any | None, *, exit_code: int = 0, summary: dict[str, Any] | None = None
) -> None:
    if run is None:
        return
    if summary:
        for key, value in summary.items():
            run.summary[key] = value
    run.finish(exit_code=exit_code)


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
    ds = _ManifestDataset(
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


def _compute_loss(
    family: str,
    preds: torch.Tensor,
    y_dev: torch.Tensor,
    z_dev: torch.Tensor,
    ce_loss: nn.CrossEntropyLoss,
    q_tensor: torch.Tensor,
) -> torch.Tensor:
    if family == "cls":
        return ce_loss(preds, y_dev)
    return multi_quantile_pinball_loss(preds, z_dev, q_tensor)


def _predict_split(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int, float, str]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    outs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    zs: list[torch.Tensor] = []
    ids: list[str] = []
    with torch.no_grad():
        for x, y, z, sample_ids in loader:
            outs.append(cast(torch.Tensor, model(x.to(device))).cpu())
            ys.append(y.long())
            zs.append(z.float())
            ids.extend(list(sample_ids))
    return {
        "outputs": torch.cat(outs, dim=0),
        "y": torch.cat(ys, dim=0),
        "z": torch.cat(zs, dim=0),
        "sample_ids": ids,
    }


def train_pretrained_model(
    *,
    family: str,
    dataset_name: str,
    seed: int,
    cfg: dict[str, Any],
    output_root: Path,
    max_epochs_override: int | None = None,
    wandb_mode_override: str | None = None,
) -> Path:
    """Train one ImageNet-pretrained cls or multi-quantile QR model and cache splits."""
    start = time.perf_counter()
    _seed_everything(seed)
    ds_cfg = cast(dict[str, dict[str, Any]], cfg["datasets"])[dataset_name]
    train_cfg = cast(dict[str, Any], cfg["train"])
    quantiles = [float(q) for q in cfg["quantiles"]]
    num_classes = int(ds_cfg["num_classes"])
    num_outputs = num_classes if family == "cls" else len(quantiles)
    device = _resolve_device(str(train_cfg.get("device", "auto")))
    data_dir = Path(str(ds_cfg["data_dir"]))
    manifest_path = Path(str(ds_cfg["manifest_path"]))
    manifest_sha256 = _sha256_file(manifest_path)
    image_size = int(ds_cfg["image_size"])
    norm_mean = [float(v) for v in ds_cfg["norm_mean"]]
    norm_std = [float(v) for v in ds_cfg["norm_std"]]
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
    weights_name = cast(str | None, train_cfg.get("weights", "IMAGENET1K_V1"))
    pin_memory = device.type == "cuda"

    run_config: dict[str, Any] = {
        "family": family,
        "dataset": dataset_name,
        "seed": seed,
        "image_size": image_size,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "architecture": architecture,
        "weights": weights_name,
        "dropout": dropout,
        "optimizer": str(train_cfg.get("optimizer", "adamw")),
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "quantiles": quantiles if family == "mqr" else None,
        "config_sha256": str(cfg["config_sha256"]),
        "manifest_sha256": manifest_sha256,
    }
    wandb_cfg_raw = cfg.get("wandb")
    wandb_run = _init_wandb_run(
        wandb_cfg=dict(cast(dict[str, Any], wandb_cfg_raw)) if wandb_cfg_raw else None,
        mode_override=wandb_mode_override,
        family=family,
        dataset_name=dataset_name,
        seed=seed,
        architecture=architecture,
        output_root=output_root,
        run_config=run_config,
    )
    wandb_exit = 1
    wandb_summary: dict[str, Any] | None = None
    try:
        splits = _load_manifest_splits(manifest_path)
        loaders = {
            name: _make_loader(
                splits[name],
                dataset_name,
                data_dir,
                image_size=image_size,
                norm_mean=norm_mean,
                norm_std=norm_std,
                is_train=(name == "train"),
                random_horizontal_flip=flip,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            for name in ("train", "validation", "calibration", "test")
        }
        model = build_resnet_backbone(architecture, weights_name, num_outputs, dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        ce_loss = nn.CrossEntropyLoss()
        q_tensor = torch.tensor(quantiles, dtype=torch.float32, device=device)

        best_val = math.inf
        best_epoch = -1
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, float | int]] = []
        for epoch in range(max_epochs):
            model.train()
            tr_sum, tr_n = 0.0, 0
            for x, y, z, _ids in loaders["train"]:
                optimizer.zero_grad(set_to_none=True)
                preds = cast(torch.Tensor, model(x.to(device)))
                loss = _compute_loss(family, preds, y.long().to(device), z.float().to(device), ce_loss, q_tensor)
                cast(Any, loss).backward()
                cast(Any, optimizer).step()
                bs = int(y.shape[0])
                tr_sum += float(loss.item()) * bs
                tr_n += bs
            tr_loss = tr_sum / max(1, tr_n)

            model.eval()
            va_sum, va_n = 0.0, 0
            with torch.no_grad():
                for x, y, z, _ids in loaders["validation"]:
                    preds = cast(torch.Tensor, model(x.to(device)))
                    loss = _compute_loss(family, preds, y.long().to(device), z.float().to(device), ce_loss, q_tensor)
                    bs = int(y.shape[0])
                    va_sum += float(loss.item()) * bs
                    va_n += bs
            val_loss = va_sum / max(1, va_n)
            history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "epoch": epoch,
                        "train_loss": tr_loss,
                        "val_loss": val_loss,
                        "best_val_loss": best_val,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                    },
                    step=epoch,
                )

        if best_state is None:
            raise RuntimeError("Training completed without recording a checkpoint.")

        ckpt_dir = output_root / "checkpoints"
        cache_dir = output_root / "cache"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = ckpt_dir / f"{dataset_name}_{family}_pt_seed{seed}.pt"
        cast(Any, torch).save(
            {
                "model": best_state,
                "family": family,
                "epoch": best_epoch,
                "validation_loss": best_val,
                "quantiles": quantiles if family == "mqr" else None,
                "architecture": architecture,
                "weights": weights_name,
                "dropout": dropout,
                "config_sha256": str(cfg["config_sha256"]),
                "history": history,
            },
            ckpt_path,
        )
        model.load_state_dict(best_state, strict=True)
        model.to(device)
        train_wall = time.perf_counter() - start
        payload: dict[str, Any] = {
            "family": family,
            "dataset": dataset_name,
            "seed": seed,
            "num_classes": num_classes,
            "thresholds": [float(t) for t in ds_cfg["thresholds"]],
            "quantiles": quantiles if family == "mqr" else None,
            "architecture": architecture,
            "weights": weights_name,
            "config_sha256": str(cfg["config_sha256"]),
            "manifest_sha256": manifest_sha256,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_epoch": best_epoch,
            "checkpoint_val_loss": best_val,
            "train_wall_seconds": train_wall,
        }
        for split_name, prefix in (("validation", "val"), ("calibration", "cal"), ("test", "test")):
            split_out = _predict_split(model, loaders[split_name], device)
            for k, v in split_out.items():
                payload[f"{prefix}_{k}"] = v
        cache_path = cache_dir / f"{dataset_name}_{family}_seed{seed}.pt"
        cast(Any, torch).save(payload, cache_path)
        wandb_summary = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "train_wall_seconds": train_wall,
            "checkpoint_path": str(ckpt_path),
            "cache_path": str(cache_path),
        }
        wandb_exit = 0
        logger.info(
            f"Trained pretrained {dataset_name} {family} seed={seed} "
            f"(best_epoch={best_epoch}, val_loss={best_val:.4f}, wall={train_wall:.1f}s)"
        )
        return cache_path
    finally:
        _finish_wandb_run(wandb_run, exit_code=wandb_exit, summary=wandb_summary)


def _classwise_quantiles(
    scores: torch.Tensor, labels: torch.Tensor, num_classes: int, alpha: float
) -> torch.Tensor:
    q_hats = torch.empty(num_classes, dtype=scores.dtype, device=scores.device)
    for k in range(num_classes):
        q_hats[k] = _exact_augmented_quantile(scores[labels == k], alpha)
    return q_hats


def _fragmented_mask(sets: torch.Tensor) -> torch.Tensor:
    counts = sets.sum(dim=1)
    idx = torch.arange(sets.shape[1], device=sets.device).unsqueeze(0)
    min_idx = torch.where(sets, idx, torch.full_like(idx, sets.shape[1])).min(dim=1).values
    max_idx = torch.where(sets, idx, torch.full_like(idx, -1)).max(dim=1).values
    span = torch.where(counts > 0, max_idx - min_idx + 1, torch.zeros_like(counts))
    return (counts > 0) & (span > counts)


def _slice_metrics(
    *,
    raw_sets: torch.Tensor,
    final_sets: torch.Tensor,
    hull_activated: torch.Tensor,
    y_true: torch.Tensor,
    num_classes: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    covered = final_sets.gather(1, y_true.view(-1, 1)).squeeze(1)
    raw_sizes = raw_sets.sum(dim=1).float()
    final_sizes = final_sets.sum(dim=1).float()
    frag = _fragmented_mask(final_sets).float()
    per_class: list[dict[str, Any]] = []
    covs: list[float] = []
    for k in range(num_classes):
        mask = y_true == k
        nk = int(mask.sum().item())
        if nk == 0:
            continue
        cnt = int(covered[mask].sum().item())
        rate = cnt / nk
        ci_lo, ci_hi = wilson_confidence_interval(cnt, nk)
        covs.append(rate)
        per_class.append(
            {
                "class_id": k,
                "count": nk,
                "coverage": rate,
                "wilson_ci95_low": ci_lo,
                "wilson_ci95_high": ci_hi,
                "mean_set_size": float(final_sizes[mask].mean().item()),
            }
        )
    return (
        {
            "marginal_coverage": float(covered.float().mean().item()),
            "macro_class_coverage": float(np.mean(covs)),
            "worst_class_coverage": float(np.min(covs)),
            "mean_set_size": float(final_sizes.mean().item()),
            "full_set_rate": float((final_sizes == num_classes).float().mean().item()),
            "fragmented_set_rate": float(frag.mean().item()),
            "hull_activation_rate": float(hull_activated.float().mean().item()),
            "hull_inflation": float((final_sizes - raw_sizes).mean().item()),
        },
        per_class,
    )


def _run_cls_method(
    *,
    method_spec: dict[str, Any],
    eval_cfg: dict[str, Any],
    val_probs: torch.Tensor,
    val_y: torch.Tensor,
    cal_probs: torch.Tensor,
    cal_y: torch.Tensor,
    test_probs: torch.Tensor,
    num_classes: int,
    alpha: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    base = str(method_spec["base_method"])
    fb = bool(method_spec.get("apply_empty_fallback", False))
    hl = bool(method_spec.get("apply_ordinal_hull", False))
    aps_rand = bool(eval_cfg.get("aps_randomized", True))
    aps_no_zero = bool(eval_cfg.get("aps_disallow_zero_sets", False))
    rng_seed = seed * int(eval_cfg.get("rng_seed_multiplier", 1009)) + round(
        alpha * int(eval_cfg.get("rng_alpha_scale", 1000))
    )
    gen = torch.Generator().manual_seed(rng_seed)
    q_inf = 0
    if base == "lac":
        scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(scores, alpha)
        q_inf = int(torch.isinf(q_hat).item())
        raw_sets = test_probs >= (1.0 - q_hat)
    elif base == "m_lac":
        scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(scores, cal_y, num_classes, alpha)
        q_inf = int(torch.isinf(q_hats).sum().item())
        raw_sets = test_probs >= (1.0 - q_hats.view(1, -1))
    elif base == "aps":
        u_cal = torch.rand(cal_probs.shape[0], generator=gen) if aps_rand else None
        u_test = torch.rand(test_probs.shape[0], generator=gen) if aps_rand else None
        scores = _aps_scores(cal_probs, u=u_cal).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(scores, alpha)
        q_inf = int(torch.isinf(q_hat).item())
        raw_sets = (
            randomized_aps_prediction_sets(
                test_probs, q_hat, u=u_test, randomized=aps_rand, disallow_zero_sets=aps_no_zero
            )
            if aps_rand
            else aps_prediction_sets(test_probs, q_hat)
        )
    elif base == "m_aps":
        u_cal = torch.rand(cal_probs.shape[0], generator=gen) if aps_rand else None
        u_test = torch.rand(test_probs.shape[0], generator=gen) if aps_rand else None
        scores = _aps_scores(cal_probs, u=u_cal).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(scores, cal_y, num_classes, alpha)
        q_inf = int(torch.isinf(q_hats).sum().item())
        parts = [
            (
                randomized_aps_prediction_sets(
                    test_probs, q_hats[k], u=u_test, randomized=aps_rand, disallow_zero_sets=aps_no_zero
                )
                if aps_rand
                else aps_prediction_sets(test_probs, q_hats[k])
            )[:, k]
            for k in range(num_classes)
        ]
        raw_sets = torch.stack(parts, dim=1)
    elif base == "oaps":
        scores = oaps_entry_scores(cal_probs).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(scores, alpha)
        q_inf = int(torch.isinf(q_hat).item())
        raw_sets = oaps_prediction_sets(test_probs, q_hat)
    elif base == "m_oaps":
        scores = oaps_entry_scores(cal_probs).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(scores, cal_y, num_classes, alpha)
        q_inf = int(torch.isinf(q_hats).sum().item())
        raw_sets = oaps_entry_scores(test_probs) <= q_hats.view(1, -1)
    elif base == "raps":
        r_cfg = cast(dict[str, Any], eval_cfg.get("raps", {}))
        k_reg, lam = tune_raps_hyperparameters(
            val_probs,
            val_y,
            alpha=alpha,
            k_reg_grid=[int(v) for v in r_cfg.get("kreg_candidates", [1, 2, 3])],
            lam_grid=[float(v) for v in r_cfg.get("lambda_candidates", [0.001, 0.01, 0.05, 0.1, 0.2])],
            randomized=aps_rand,
            disallow_zero_sets=aps_no_zero,
            seed=rng_seed,
        )
        u_cal = torch.rand(cal_probs.shape[0], generator=gen) if aps_rand else None
        u_test = torch.rand(test_probs.shape[0], generator=gen) if aps_rand else None
        scores = raps_scores(cal_probs, k_reg=k_reg, lam=lam, u=u_cal).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(scores, alpha)
        q_inf = int(torch.isinf(q_hat).item())
        raw_sets = raps_prediction_sets(
            test_probs, q_hat, k_reg=k_reg, lam=lam, u=u_test, randomized=aps_rand, disallow_zero_sets=aps_no_zero
        )
    elif base == "clustered":
        c_cfg = cast(dict[str, Any], eval_cfg.get("clustered", {}))
        cal_scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        feats = np.asarray(
            [np.quantile(cal_scores[cal_y == k].numpy(), [0.25, 0.5, 0.75, 0.9]) for k in range(num_classes)],
            dtype=np.float64,
        )
        km: Any = KMeans(
            n_clusters=min(int(c_cfg.get("num_clusters", 2)), num_classes),
            n_init="auto",
            random_state=int(c_cfg.get("random_state", 42)),
        )
        km.fit(feats)
        class_to_cluster = torch.tensor(km.labels_, dtype=torch.long)
        q_hats = torch.empty(num_classes, dtype=cal_scores.dtype)
        for cid in sorted({int(v.item()) for v in class_to_cluster}):
            members = torch.isin(cal_y, torch.where(class_to_cluster == cid)[0])
            q_hats[class_to_cluster == cid] = _exact_augmented_quantile(cal_scores[members], alpha)
        q_inf = int(torch.isinf(q_hats).sum().item())
        raw_sets = test_probs >= (1.0 - q_hats.view(1, -1))
    else:
        raise ValueError(f"Unsupported base method: {base}")

    post = apply_ordinal_postprocessing(raw_sets, apply_empty_fallback=fb, apply_ordinal_hull=hl)
    return post["raw"], post["final"], post["hull_activated"], q_inf


def _ocqr_raw_sets(
    lower: torch.Tensor,
    upper: torch.Tensor,
    q_corr: torch.Tensor,
    thresholds: Sequence[float],
) -> torch.Tensor:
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
    b_lo = torch.tensor([-math.inf, *thresholds], dtype=lower.dtype).view(1, -1)
    b_hi = torch.tensor([*thresholds, math.inf], dtype=lower.dtype).view(1, -1)
    return nonempty & (hi_exp >= b_lo) & (lo_exp < b_hi)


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


def _write_readme(
    output_root: Path,
    summary_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    highlight_alpha: float,
) -> None:
    sub = [r for r in summary_rows if abs(float(r["alpha"]) - highlight_alpha) < 1e-6]
    lines = [
        "| Dataset | Family | Method | Marginal (%) | Macro (%) | Worst-Class (%) | Mean Size | Full (%) | Hull (%) | Infl. |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(sub, key=lambda x: (str(x["dataset"]), str(x["family"]), str(x["method"]))):
        lines.append(
            "| {ds} | {fam} | {m} | {marg:.1f}±{mstd:.1f} | {mac:.1f}±{macstd:.1f} | "
            "{w:.1f}±{wstd:.1f} | {sz:.2f}±{szstd:.2f} | {full:.1f} | {hl:.1f} | {infl:.3f} |".format(
                ds=r["dataset"],
                fam=r["family"],
                m=r["method"],
                marg=100.0 * float(r["marginal_coverage_mean"]),
                mstd=100.0 * float(r["marginal_coverage_std"]),
                mac=100.0 * float(r["macro_class_coverage_mean"]),
                macstd=100.0 * float(r["macro_class_coverage_std"]),
                w=100.0 * float(r["worst_class_coverage_mean"]),
                wstd=100.0 * float(r["worst_class_coverage_std"]),
                sz=float(r["mean_set_size_mean"]),
                szstd=float(r["mean_set_size_std"]),
                full=100.0 * float(r["full_set_rate_mean"]),
                hl=100.0 * float(r["hull_activation_rate_mean"]),
                infl=float(r["hull_inflation_mean"]),
            )
        )
    diag_lines = [
        "| Dataset | Family | Metric | Value |",
        "| --- | --- | --- | ---: |",
    ]
    for d in diag_rows:
        diag_lines.append(f"| {d['dataset']} | {d['family']} | {d['metric']} | {d['value']:.4f} |")

    content = "\n".join(
        [
            "# Step 2 Pretrained ResNet-18 Summary (`journal_v1/step2_pretrained`)",
            "",
            f"- **Status**: Completed ({datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')})",
            "- **Control Design**: Single-factor change (`weights=IMAGENET1K_V1`) vs Step 1-A / 1-B random init; identical image sizes (`retinamnist: 28x28`, `utkface: 128x128`), normalization, manifests, seeds, and constant `AdamW(lr=1e-4, wd=0.01)`.",
            "",
            "## Backbone Diagnostics (5-seed mean)",
            "",
            *diag_lines,
            "",
            f"## Conformal Summary at `alpha = {highlight_alpha:.2f}`",
            "",
            *lines,
            "",
            "## Artifacts",
            "",
            "- `checkpoints/`: `{dataset}_{family}_pt_seed{s}.pt`",
            "- `cache/`: `{dataset}_{family}_seed{s}.pt`",
            "- `summary/`: `step2_run_results.csv`, `step2_summary.csv`, `step2_per_class_ci.csv`, `step2_diagnostics.csv`, `step2_provenance.json`",
            "",
        ]
    )
    (output_root / "README.md").write_text(content, encoding="utf-8")


def load_step2_config(config_path: Path) -> dict[str, Any]:
    """Load and resolve Step 2 YAML configuration with deterministic SHA-256."""
    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )
    section = dict(cast(dict[str, Any], raw.get("step2", raw)))
    section["config_sha256"] = _config_sha256(section)
    return section


def run_evaluate_suite(
    *,
    output_root: Path,
    cfg: dict[str, Any],
    datasets: list[str] | None = None,
    seeds: list[int] | None = None,
) -> None:
    """Evaluate all 17 conformal methods on cached pretrained cls and mqr predictions."""
    eval_cfg = cast(dict[str, Any], cfg["evaluate"])
    ds_list = datasets if datasets is not None else list(cast(dict[str, Any], cfg["datasets"]).keys())
    seed_list = seeds if seeds is not None else [int(s) for s in cfg["seeds"]]
    alphas = [float(a) for a in cfg["alphas"]]
    quantiles = [float(q) for q in cfg["quantiles"]]
    cls_methods = cast(dict[str, dict[str, Any]], eval_cfg["cls_methods"])
    qr_methods = cast(dict[str, dict[str, Any]], eval_cfg["qr_methods"])
    cache_dir = output_root / "cache"
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []
    per_class_acc: dict[tuple[str, str, str, float, int], list[dict[str, Any]]] = defaultdict(list)
    diag_rows: list[dict[str, Any]] = []

    for ds_name in ds_list:
        accs: list[float] = []
        nlls: list[float] = []
        cls_vloss: list[float] = []
        mqr_vloss: list[float] = []
        raw_widths: dict[float, list[float]] = defaultdict(list)

        for seed in seed_list:
            cls_path = cache_dir / f"{ds_name}_cls_seed{seed}.pt"
            mqr_path = cache_dir / f"{ds_name}_mqr_seed{seed}.pt"
            if not cls_path.is_file() or not mqr_path.is_file():
                raise FileNotFoundError(f"Missing pretrained cache(s): {cls_path}, {mqr_path}")

            c_data = cast(dict[str, Any], cast(Any, torch).load(cls_path, map_location="cpu", weights_only=False))
            q_data = cast(dict[str, Any], cast(Any, torch).load(mqr_path, map_location="cpu", weights_only=False))
            num_classes = int(c_data["num_classes"])
            thresholds = [float(t) for t in q_data["thresholds"]]
            cls_vloss.append(float(c_data.get("checkpoint_val_loss", float("nan"))))
            mqr_vloss.append(float(q_data.get("checkpoint_val_loss", float("nan"))))

            val_logits = cast(torch.Tensor, c_data["val_outputs"]).float()
            val_probs = torch.softmax(val_logits, dim=1)
            val_y = cast(torch.Tensor, c_data["val_y"]).long()
            cal_probs = torch.softmax(cast(torch.Tensor, c_data["cal_outputs"]).float(), dim=1)
            cal_y = cast(torch.Tensor, c_data["cal_y"]).long()
            test_logits = cast(torch.Tensor, c_data["test_outputs"]).float()
            test_probs = torch.softmax(test_logits, dim=1)
            test_y = cast(torch.Tensor, c_data["test_y"]).long()

            accs.append(float((test_logits.argmax(dim=1) == test_y).float().mean().item()))
            nlls.append(float(nn.CrossEntropyLoss()(test_logits, test_y).item()))

            cal_q = cast(torch.Tensor, q_data["cal_outputs"]).float()
            cal_z = cast(torch.Tensor, q_data["cal_z"]).float()
            cal_qy = cast(torch.Tensor, q_data["cal_y"]).long()
            test_q = cast(torch.Tensor, q_data["test_outputs"]).float()
            test_qy = cast(torch.Tensor, q_data["test_y"]).long()

            for alpha in alphas:
                for m_name, m_spec in cls_methods.items():
                    raw_s, final_s, hull_a, q_inf = _run_cls_method(
                        method_spec=m_spec,
                        eval_cfg=eval_cfg,
                        val_probs=val_probs,
                        val_y=val_y,
                        cal_probs=cal_probs,
                        cal_y=cal_y,
                        test_probs=test_probs,
                        num_classes=num_classes,
                        alpha=alpha,
                        seed=seed,
                    )
                    agg, pc = _slice_metrics(
                        raw_sets=raw_s, final_sets=final_s, hull_activated=hull_a, y_true=test_y, num_classes=num_classes
                    )
                    run_rows.append(
                        {"dataset": ds_name, "family": "cls", "method": m_name, "alpha": alpha, "seed": seed, **agg, "q_inf_count": q_inf}
                    )
                    for item in pc:
                        per_class_acc[(ds_name, "cls", m_name, alpha, int(item["class_id"]))].append(item)

                lo_idx, hi_idx = resolve_quantile_pair_indices(quantiles, alpha)
                c_lo = torch.minimum(cal_q[:, lo_idx], cal_q[:, hi_idx])
                c_hi = torch.maximum(cal_q[:, lo_idx], cal_q[:, hi_idx])
                t_lo = torch.minimum(test_q[:, lo_idx], test_q[:, hi_idx])
                t_hi = torch.maximum(test_q[:, lo_idx], test_q[:, hi_idx])
                raw_widths[alpha].append(float((t_hi - t_lo).mean().item()))
                cal_scores = torch.maximum(c_lo - cal_z, cal_z - c_hi)

                for m_name, m_spec in qr_methods.items():
                    cw = bool(m_spec.get("class_wise", True))
                    if cw:
                        q_corr = _classwise_quantiles(cal_scores, cal_qy, num_classes, alpha)
                        q_inf = int(torch.isinf(q_corr).sum().item())
                    else:
                        q_corr = _exact_augmented_quantile(cal_scores, alpha)
                        q_inf = int(torch.isinf(q_corr).item())
                    if bool(m_spec.get("clip_nonnegative", False)):
                        q_corr = torch.clamp_min(q_corr, 0.0)
                    raw_s = _ocqr_raw_sets(t_lo, t_hi, q_corr, thresholds)
                    post = apply_ordinal_postprocessing(
                        raw_s,
                        apply_empty_fallback=bool(m_spec.get("apply_empty_fallback", True)),
                        apply_ordinal_hull=bool(m_spec.get("apply_ordinal_hull", True)),
                    )
                    agg, pc = _slice_metrics(
                        raw_sets=post["raw"],
                        final_sets=post["final"],
                        hull_activated=post["hull_activated"],
                        y_true=test_qy,
                        num_classes=num_classes,
                    )
                    run_rows.append(
                        {"dataset": ds_name, "family": "mqr", "method": m_name, "alpha": alpha, "seed": seed, **agg, "q_inf_count": q_inf}
                    )
                    for item in pc:
                        per_class_acc[(ds_name, "mqr", m_name, alpha, int(item["class_id"]))].append(item)

        diag_rows.extend(
            [
                {"dataset": ds_name, "family": "cls", "metric": "test_accuracy", "value": float(np.mean(accs))},
                {"dataset": ds_name, "family": "cls", "metric": "test_nll", "value": float(np.mean(nlls))},
                {"dataset": ds_name, "family": "cls", "metric": "best_val_loss", "value": float(np.mean(cls_vloss))},
                {"dataset": ds_name, "family": "mqr", "metric": "best_val_loss", "value": float(np.mean(mqr_vloss))},
            ]
        )
        for alpha in alphas:
            diag_rows.append(
                {"dataset": ds_name, "family": "mqr", "metric": f"raw_width_alpha{alpha:.2f}", "value": float(np.mean(raw_widths[alpha]))}
            )

    _write_csv(summary_dir / "step2_run_results.csv", run_rows)
    _write_csv(summary_dir / "step2_diagnostics.csv", diag_rows)

    grouped: dict[tuple[str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(str(row["dataset"]), str(row["family"]), str(row["method"]), float(row["alpha"]))].append(row)
    metric_cols = [
        "marginal_coverage",
        "macro_class_coverage",
        "worst_class_coverage",
        "mean_set_size",
        "full_set_rate",
        "fragmented_set_rate",
        "hull_activation_rate",
        "hull_inflation",
        "q_inf_count",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (ds_name, fam, m_name, alpha), grp in sorted(grouped.items()):
        s_row: dict[str, Any] = {"dataset": ds_name, "family": fam, "method": m_name, "alpha": alpha, "n_runs": len(grp)}
        for col in metric_cols:
            m_val, s_val = _mean_std([float(r[col]) for r in grp])
            s_row[f"{col}_mean"] = m_val
            s_row[f"{col}_std"] = s_val
        summary_rows.append(s_row)
    _write_csv(summary_dir / "step2_summary.csv", summary_rows)

    pc_rows: list[dict[str, Any]] = []
    for (ds_name, fam, m_name, alpha, cid), grp in sorted(per_class_acc.items()):
        cov_m, cov_s = _mean_std([float(r["coverage"]) for r in grp])
        size_m, size_s = _mean_std([float(r["mean_set_size"]) for r in grp])
        cnt = int(grp[0]["count"])
        ci_lo, ci_hi = wilson_confidence_interval(round(cov_m * cnt), cnt)
        pc_rows.append(
            {
                "dataset": ds_name,
                "family": fam,
                "method": m_name,
                "alpha": alpha,
                "class_id": cid,
                "test_count": cnt,
                "coverage_mean": cov_m,
                "coverage_std": cov_s,
                "wilson_ci95_low": ci_lo,
                "wilson_ci95_high": ci_hi,
                "mean_set_size_mean": size_m,
                "mean_set_size_std": size_s,
            }
        )
    _write_csv(summary_dir / "step2_per_class_ci.csv", pc_rows)

    (summary_dir / "step2_provenance.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(UTC).isoformat(),
                "config_sha256": str(cfg["config_sha256"]),
                "datasets": ds_list,
                "seeds": seed_list,
                "alphas": alphas,
                "weights": cfg["train"]["weights"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if bool(eval_cfg.get("update_readme", True)):
        _write_readme(output_root, summary_rows, diag_rows, float(eval_cfg.get("readme_highlight_alpha", 0.10)))
    logger.info(f"Step 2 pretrained evaluation summary written to {summary_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2 pretrained ResNet-18 suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="Train one pretrained cls or mqr model")
    p_tr.add_argument("--config", type=Path, required=True)
    p_tr.add_argument("--family", required=True, choices=("cls", "mqr"))
    p_tr.add_argument("--dataset", required=True, choices=("retinamnist", "utkface"))
    p_tr.add_argument("--seed", type=int, required=True)
    p_tr.add_argument("--output-root", type=Path, default=None)
    p_tr.add_argument("--max-epochs", type=int, default=None)
    p_tr.add_argument("--no-wandb", action="store_true")
    p_tr.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default=None)

    p_ev = sub.add_parser("evaluate", help="Evaluate all 17 conformal methods on pretrained caches")
    p_ev.add_argument("--config", type=Path, required=True)
    p_ev.add_argument("--output-root", type=Path, default=None)
    p_ev.add_argument("--datasets", nargs="+", default=None)
    p_ev.add_argument("--seeds", nargs="+", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_step2_config(Path(args.config))
    output_root = Path(
        args.output_root or os.environ.get("STEP2_OUTPUT_ROOT") or cfg["output_root"]
    )
    if args.command == "train":
        mode_override = "disabled" if bool(args.no_wandb) else cast(str | None, args.wandb_mode)
        train_pretrained_model(
            family=str(args.family),
            dataset_name=str(args.dataset),
            seed=int(args.seed),
            cfg=cfg,
            output_root=output_root,
            max_epochs_override=cast(int | None, args.max_epochs),
            wandb_mode_override=mode_override,
        )
    elif args.command == "evaluate":
        run_evaluate_suite(
            output_root=output_root,
            cfg=cfg,
            datasets=[str(d) for d in args.datasets] if args.datasets is not None else None,
            seeds=[int(s) for s in args.seeds] if args.seeds is not None else None,
        )


if __name__ == "__main__":
    main()
