"""Step 1-A cluster evaluation: forward-pass logit caching and conformal calibration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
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
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms  # pyright: ignore[reportMissingTypeStubs]

from ordinal_cqr.experiments.prediction_artifacts import (
    evaluate,
    wilson_confidence_interval,
)
from ordinal_cqr.explainability import (
    apply_ordinal_postprocessing,
    oaps_entry_scores,
    oaps_prediction_sets,
    randomized_aps_prediction_sets,
    raps_prediction_sets,
    raps_scores,
    tune_raps_hyperparameters,
)
from ordinal_cqr.explainability.ordinal_baselines import ClusteredConformalWrapper
from ordinal_cqr.explainability.poshoc_uc import (
    _aps_scores,  # pyright: ignore[reportPrivateUsage]
    _exact_augmented_quantile,  # pyright: ignore[reportPrivateUsage]
)

ALL_METHODS: tuple[str, ...] = (
    "lac",
    "m_lac",
    "m_lac_hull",
    "aps",
    "m_aps",
    "m_aps_hull",
    "oaps",
    "m_oaps",
    "m_oaps_hull",
    "raps",
    "clustered",
)
DEFAULT_METHOD_SPECS: dict[str, dict[str, Any]] = {
    "lac": {"base_method": "lac", "apply_empty_fallback": False, "apply_ordinal_hull": False},
    "m_lac": {"base_method": "m_lac", "apply_empty_fallback": False, "apply_ordinal_hull": False},
    "m_lac_hull": {"base_method": "m_lac", "apply_empty_fallback": True, "apply_ordinal_hull": True},
    "aps": {"base_method": "aps", "apply_empty_fallback": False, "apply_ordinal_hull": False},
    "m_aps": {"base_method": "m_aps", "apply_empty_fallback": False, "apply_ordinal_hull": False},
    "m_aps_hull": {"base_method": "m_aps", "apply_empty_fallback": True, "apply_ordinal_hull": True},
    "oaps": {"base_method": "oaps", "apply_empty_fallback": False, "apply_ordinal_hull": False},
    "m_oaps": {"base_method": "m_oaps", "apply_empty_fallback": False, "apply_ordinal_hull": False},
    "m_oaps_hull": {"base_method": "m_oaps", "apply_empty_fallback": False, "apply_ordinal_hull": True},
    "raps": {"base_method": "raps", "apply_empty_fallback": False, "apply_ordinal_hull": False},
    "clustered": {"base_method": "clustered", "apply_empty_fallback": False, "apply_ordinal_hull": False},
}


class _ManifestImageDataset(Dataset[tuple[torch.Tensor, int, float, str]]):
    """Dataset serving samples in exact manifest order."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        dataset_name: str,
        data_dir: Path,
        *,
        image_size: int = 128,
        norm_mean: Sequence[float] | None = None,
        norm_std: Sequence[float] | None = None,
    ) -> None:
        self.records = records
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        if dataset_name == "retinamnist":
            mean_vals = list(norm_mean) if norm_mean is not None else [0.5]
            std_vals = list(norm_std) if norm_std is not None else [0.5]
            info = cast(dict[str, Any], INFO["retinamnist"])
            data_cls: Any = getattr(medmnist, str(info["python_class"]))
            norm = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
                [
                    transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                    transforms.Normalize(mean=mean_vals, std=std_vals),  # pyright: ignore[reportUnknownMemberType]
                ]
            )
            self._splits: dict[str, Any] = {
                split: data_cls(split=split, download=False, root=str(data_dir))
                for split in ("train", "val", "test")
            }
            self._transform = norm
            self._utk_root = data_dir
        elif dataset_name == "utkface":
            mean_vals = (
                list(norm_mean) if norm_mean is not None else [0.485, 0.456, 0.406]
            )
            std_vals = (
                list(norm_std) if norm_std is not None else [0.229, 0.224, 0.225]
            )
            self._splits = {}
            self._transform = transforms.Compose(  # pyright: ignore[reportUnknownMemberType]
                [
                    transforms.Resize((image_size, image_size)),  # pyright: ignore[reportUnknownMemberType]
                    transforms.ToTensor(),  # pyright: ignore[reportUnknownMemberType]
                    transforms.Normalize(mean=mean_vals, std=std_vals),  # pyright: ignore[reportUnknownMemberType]
                ]
            )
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
            src_split = str(rec["source_split"])
            src_idx = int(rec["source_index"])
            img, label = self._splits[src_split][src_idx]
            if int(label[0]) != y_ord:
                raise ValueError(
                    f"Manifest mismatch for {sample_id}: expected {y_ord}, got {int(label[0])}."
                )
            tensor = cast(torch.Tensor, self._transform(img))
            return tensor, y_ord, z_val, sample_id

        filename = sample_id.split("utkface:", 1)[1]
        img_path = self._utk_root / filename
        with Image.open(img_path) as image:
            rgb = image.convert("RGB")
            tensor = cast(torch.Tensor, self._transform(rgb))
        return tensor, y_ord, z_val, sample_id


def _load_manifest_splits(manifest_path: Path) -> dict[str, list[dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = cast(dict[str, Any], json.loads(line))
            splits[str(row["canonical_split"])].append(row)
    return splits


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _forward_split(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    dataset_name: str,
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    *,
    image_size: int = 128,
    norm_mean: Sequence[float] | None = None,
    norm_std: Sequence[float] | None = None,
) -> dict[str, Any]:
    ds = _ManifestImageDataset(
        records,
        dataset_name,
        data_dir,
        image_size=image_size,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    logits_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    z_list: list[torch.Tensor] = []
    sample_ids: list[str] = []
    with torch.no_grad():
        for x, y, z, ids in loader:
            logits = cast(torch.Tensor, model(x.to(device))).cpu()
            logits_list.append(logits)
            y_list.append(y.long())
            z_list.append(z.float())
            sample_ids.extend(list(ids))
    return {
        "logits": torch.cat(logits_list, dim=0),
        "y": torch.cat(y_list, dim=0),
        "z": torch.cat(z_list, dim=0),
        "sample_ids": sample_ids,
    }


def _build_classifier_backbone(architecture: str, num_classes: int) -> torch.nn.Module:
    if architecture == "resnet18":
        return cast(
            torch.nn.Module,
            models.resnet18(weights=None, num_classes=num_classes),  # pyright: ignore[reportUnknownMemberType]
        )
    if architecture == "resnet34":
        return cast(
            torch.nn.Module,
            models.resnet34(weights=None, num_classes=num_classes),  # pyright: ignore[reportUnknownMemberType]
        )
    raise ValueError(f"Unsupported extract architecture: {architecture}")


def extract_logits_cache(
    *,
    dataset_name: str,
    seed: int,
    data_dir: Path,
    manifest_path: Path,
    checkpoint_path: Path,
    output_root: Path,
    batch_size: int,
    num_workers: int,
    device_arg: str,
    num_classes: int = 5,
    image_size: int = 128,
    norm_mean: Sequence[float] | None = None,
    norm_std: Sequence[float] | None = None,
    architecture: str = "resnet18",
    config_sha256: str | None = None,
) -> Path:
    """Run one forward pass over val/cal/test splits and cache logits on disk."""
    start = time.perf_counter()
    device = _resolve_device(device_arg)
    splits = _load_manifest_splits(manifest_path)
    ckpt = cast(
        dict[str, Any],
        cast(Any, torch).load(checkpoint_path, map_location="cpu", weights_only=False),
    )
    model = _build_classifier_backbone(architecture, num_classes)
    model.load_state_dict(cast(dict[str, torch.Tensor], ckpt["model"]), strict=True)
    model.to(device)
    model.eval()

    payload: dict[str, Any] = {
        "dataset": dataset_name,
        "seed": seed,
        "num_classes": num_classes,
        "architecture": architecture,
        "config_sha256": config_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_val_loss": float(ckpt.get("validation_loss", float("nan"))),
    }
    for split_name, key_prefix in (
        ("validation", "val"),
        ("calibration", "cal"),
        ("test", "test"),
    ):
        split_data = _forward_split(
            model,
            splits[split_name],
            dataset_name,
            data_dir,
            batch_size,
            num_workers,
            device,
            image_size=image_size,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        for subkey, value in split_data.items():
            payload[f"{key_prefix}_{subkey}"] = value

    payload["extract_wall_seconds"] = time.perf_counter() - start
    cache_dir = output_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{dataset_name}_seed{seed}_logits.pt"
    cast(Any, torch).save(payload, out_path)
    logger.info(
        f"Cached logits for {dataset_name} seed={seed} to {out_path} "
        f"in {payload['extract_wall_seconds']:.2f}s"
    )
    return out_path


def _classwise_quantiles(
    scores: torch.Tensor, labels: torch.Tensor, num_classes: int, alpha: float
) -> torch.Tensor:
    q_hats = torch.empty(num_classes, dtype=scores.dtype, device=scores.device)
    for k in range(num_classes):
        q_hats[k] = _exact_augmented_quantile(scores[labels == k], alpha)
    return q_hats


def _run_method_on_cached_probs(
    *,
    method_spec: dict[str, Any],
    defaults: dict[str, Any],
    calibrate_cfg: dict[str, Any],
    val_probs: torch.Tensor,
    val_y: torch.Tensor,
    cal_probs: torch.Tensor,
    cal_y: torch.Tensor,
    test_probs: torch.Tensor,
    num_classes: int,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Calibrate and predict a single configured method on cached probabilities."""
    base_method = str(method_spec["base_method"])
    apply_empty_fallback = bool(
        method_spec.get(
            "apply_empty_fallback", defaults.get("apply_empty_fallback", False)
        )
    )
    apply_ordinal_hull = bool(
        method_spec.get("apply_ordinal_hull", defaults.get("apply_ordinal_hull", False))
    )
    aps_randomized = bool(defaults.get("aps_randomized", True))
    aps_disallow_zero_sets = bool(defaults.get("aps_disallow_zero_sets", False))
    rng_mult = int(calibrate_cfg.get("rng_seed_multiplier", 1009))
    rng_alpha_scale = int(calibrate_cfg.get("rng_alpha_scale", 1000))
    rng_seed = seed * rng_mult + round(alpha * rng_alpha_scale)

    gen = torch.Generator().manual_seed(rng_seed)
    cal_start = time.perf_counter()
    extra_meta: dict[str, Any] = {
        "base_method": base_method,
        "rng_seed": rng_seed,
        "postprocessing": {
            "apply_empty_fallback": apply_empty_fallback,
            "apply_ordinal_hull": apply_ordinal_hull,
        },
    }

    if base_method == "lac":
        cal_scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(cal_scores, alpha)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        raw_sets = test_probs >= (1.0 - q_hat)
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta["q_hat"] = float(q_hat.item())
    elif base_method == "m_lac":
        cal_scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(cal_scores, cal_y, num_classes, alpha)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        raw_sets = test_probs >= (1.0 - q_hats.unsqueeze(0))
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta["q_hats"] = [float(v.item()) for v in q_hats]
    elif base_method == "aps":
        u_cal = (
            torch.rand((cal_probs.shape[0], 1), generator=gen, dtype=cal_probs.dtype)
            if aps_randomized
            else None
        )
        cal_scores = _aps_scores(cal_probs, u=u_cal).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(cal_scores, alpha)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        raw_sets = randomized_aps_prediction_sets(
            test_probs,
            q_hat,
            randomized=aps_randomized,
            disallow_zero_sets=aps_disallow_zero_sets,
            generator=gen,
        )
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta["q_hat"] = float(q_hat.item())
    elif base_method == "m_aps":
        u_cal = (
            torch.rand((cal_probs.shape[0], 1), generator=gen, dtype=cal_probs.dtype)
            if aps_randomized
            else None
        )
        cal_scores = _aps_scores(cal_probs, u=u_cal).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(cal_scores, cal_y, num_classes, alpha)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        raw_sets = randomized_aps_prediction_sets(
            test_probs,
            q_hats,
            randomized=aps_randomized,
            disallow_zero_sets=aps_disallow_zero_sets,
            generator=gen,
        )
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta["q_hats"] = [float(v.item()) for v in q_hats]
    elif base_method == "oaps":
        cal_scores = oaps_entry_scores(cal_probs).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(cal_scores, alpha)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        raw_sets = oaps_prediction_sets(test_probs, q_hat)
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta["q_hat"] = float(q_hat.item())
    elif base_method == "m_oaps":
        cal_scores = oaps_entry_scores(cal_probs).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(cal_scores, cal_y, num_classes, alpha)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        raw_sets = oaps_entry_scores(test_probs) <= q_hats.unsqueeze(0)
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta["q_hats"] = [float(v.item()) for v in q_hats]
    elif base_method == "raps":
        k_reg_grid = [int(v) for v in defaults.get("raps_k_reg_grid", [1, 2, 3])]
        lam_grid = [
            float(v)
            for v in defaults.get("raps_lam_grid", [0.0, 0.001, 0.01, 0.05, 0.1, 0.2])
        ]
        k_reg, lam = tune_raps_hyperparameters(
            val_probs,
            val_y,
            alpha=alpha,
            k_reg_grid=k_reg_grid,
            lam_grid=lam_grid,
            randomized=aps_randomized,
            disallow_zero_sets=aps_disallow_zero_sets,
            seed=seed,
        )
        u_cal = (
            torch.rand((cal_probs.shape[0], 1), generator=gen, dtype=cal_probs.dtype)
            if aps_randomized
            else None
        )
        cal_scores = (
            raps_scores(cal_probs, k_reg=k_reg, lam=lam, u=u_cal)
            .gather(1, cal_y.view(-1, 1))
            .squeeze(1)
        )
        q_hat = _exact_augmented_quantile(cal_scores, alpha)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        raw_sets = raps_prediction_sets(
            test_probs,
            q_hat,
            k_reg=k_reg,
            lam=lam,
            randomized=aps_randomized,
            disallow_zero_sets=aps_disallow_zero_sets,
            generator=gen,
        )
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta.update({"k_reg": k_reg, "lam": lam, "q_hat": float(q_hat.item())})
    elif base_method == "clustered":
        score_type = str(defaults.get("clustered_score_type", "aps"))
        wrapper = ClusteredConformalWrapper(
            torch.nn.Identity(),
            num_classes=num_classes,
            alpha=alpha,
            num_clusters=int(defaults.get("clustered_num_clusters", 2)),
            score_type="lac" if score_type == "lac" else "aps",
            min_cluster_samples=int(defaults.get("clustered_min_samples", 4)),
            cluster_split_ratio=float(defaults.get("clustered_split_ratio", 0.3)),
            randomized=aps_randomized,
            seed=seed,
        )
        u_val = (
            torch.rand((val_probs.shape[0], 1), generator=gen, dtype=val_probs.dtype)
            if aps_randomized and score_type == "aps"
            else None
        )
        val_scores = (
            (1.0 - val_probs if score_type == "lac" else _aps_scores(val_probs, u=u_val))
            .gather(1, val_y.view(-1, 1))
            .squeeze(1)
        )
        wrapper.fit_clusters_from_scores(val_scores, val_y)
        u_cal = (
            torch.rand((cal_probs.shape[0], 1), generator=gen, dtype=cal_probs.dtype)
            if aps_randomized and score_type == "aps"
            else None
        )
        cal_scores = (
            (1.0 - cal_probs if score_type == "lac" else _aps_scores(cal_probs, u=u_cal))
            .gather(1, cal_y.view(-1, 1))
            .squeeze(1)
        )
        wrapper.calibrate_from_scores(cal_scores, cal_y)
        cal_seconds = time.perf_counter() - cal_start
        inf_start = time.perf_counter()
        u_test = (
            torch.rand((test_probs.shape[0], 1), generator=gen, dtype=test_probs.dtype)
            if aps_randomized and score_type == "aps"
            else None
        )
        test_scores = (
            1.0 - test_probs if score_type == "lac" else _aps_scores(test_probs, u=u_test)
        )
        raw_sets = test_scores <= wrapper.q_hats.unsqueeze(0)
        post = apply_ordinal_postprocessing(
            raw_sets,
            apply_empty_fallback=apply_empty_fallback,
            apply_ordinal_hull=apply_ordinal_hull,
        )
        inf_seconds = time.perf_counter() - inf_start
        extra_meta["cluster_assignments"] = [
            int(v.item()) for v in wrapper.cluster_assignments
        ]
        extra_meta["q_hats"] = [float(v.item()) for v in wrapper.q_hats]
    else:
        raise ValueError(f"Unsupported base_method: {base_method}")

    return {
        "raw_sets": post["raw"],
        "final_sets": post["final"],
        "fallback_activated": post["fallback_activated"],
        "hull_activated": post["hull_activated"],
        "calibration_seconds": cal_seconds,
        "inference_seconds": inf_seconds,
        "meta": extra_meta,
    }


def _rows_from_predictions(
    *,
    sample_ids: list[str],
    y_true: torch.Tensor,
    z_true: torch.Tensor,
    test_probs: torch.Tensor,
    raw_sets: torch.Tensor,
    final_sets: torch.Tensor,
    fallback_activated: torch.Tensor,
    hull_activated: torch.Tensor,
) -> list[dict[str, Any]]:
    y_hat = test_probs.argmax(dim=1)
    rows: list[dict[str, Any]] = []
    for i, sample_id in enumerate(sample_ids):
        raw_list = [
            int(v)
            for v in cast(list[int], cast(Any, torch.where(raw_sets[i])[0]).tolist())
        ]
        final_list = [
            int(v)
            for v in cast(list[int], cast(Any, torch.where(final_sets[i])[0]).tolist())
        ]
        rows.append(
            {
                "sample_id": sample_id,
                "Y_ord": int(y_true[i].item()),
                "Z": float(z_true[i].item()),
                "point_prediction": int(y_hat[i].item()),
                "prediction_set_raw": raw_list,
                "prediction_set_final": final_list,
                "fallback_activated": bool(fallback_activated[i].item()),
                "hull_activated": bool(hull_activated[i].item()),
                "class_probabilities": [
                    float(p) for p in cast(list[float], cast(Any, test_probs[i]).tolist())
                ],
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
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _update_readme_with_summary(
    output_root: Path,
    summary_rows: list[dict[str, Any]],
    datasets: list[str],
    seeds: list[int],
    alphas: list[float],
    methods: list[str],
    highlight_alpha: float = 0.10,
) -> None:
    readme_path = output_root / "README.md"
    alpha_rows = [
        r for r in summary_rows if abs(float(r["alpha"]) - highlight_alpha) < 1e-6
    ]
    table_lines = [
        "| Dataset | Method | Marginal (%) | Macro (%) | Worst-Class (%) | Mean Size | Frag. (%) | Hull Rate (%) | Hull Infl. |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in alpha_rows:
        table_lines.append(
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

    content = "\n".join(
        [
            "# Step 1-A Experiment Summary (`journal_v1/step1a`)",
            "",
            f"- **Status**: Completed ({datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')})",
            f"- **Datasets**: `{', '.join(datasets)}`",
            f"- **Seeds**: `{seeds}`",
            f"- **Alphas**: `{alphas}`",
            f"- **Methods ({len(methods)})**: `{', '.join(methods)}`",
            "",
            f"## Summary at `alpha = {highlight_alpha:.2f}`",
            "",
            *table_lines,
            "",
            "## Artifacts",
            "",
            "- `cache/`: `{dataset}_seed{s}_logits.pt`",
            "- `predictions/`: `{dataset}_{method}_alpha{a}_seed{s}_predictions.jsonl`",
            "- `metrics/`: `{dataset}_{method}_alpha{a}_seed{s}_metrics.json`",
            "- `summary/`: `step1a_run_results.csv`, `step1a_summary.csv`, `step1a_per_class_ci.csv`, `step1a_set_size_dist.csv`, `step1a_provenance.json`",
            "",
        ]
    )
    readme_path.write_text(content, encoding="utf-8")


def _config_sha256(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_step1a_config(config_path: Path | None) -> dict[str, Any]:
    """Load Step 1-A YAML config or build defaults when omitted."""
    if config_path is None:
        section: dict[str, Any] = {
            "output_root": os.environ.get("STEP1A_OUTPUT_ROOT", "./outputs/step1a"),
            "seeds": [0, 1, 2, 3, 4],
            "alphas": [0.05, 0.10, 0.15, 0.20],
            "datasets": {
                "retinamnist": {"num_classes": 5, "image_size": 28},
                "utkface": {"num_classes": 5, "image_size": 128},
            },
            "extract": {
                "architecture": "resnet18",
                "batch_size": 128,
                "num_workers": 4,
                "device": "auto",
            },
            "calibrate": {
                "rng_seed_multiplier": 1009,
                "rng_alpha_scale": 1000,
                "update_readme": True,
                "readme_highlight_alpha": 0.10,
                "defaults": {
                    "apply_empty_fallback": False,
                    "apply_ordinal_hull": False,
                    "aps_randomized": True,
                    "aps_disallow_zero_sets": False,
                },
                "methods": {k: dict(v) for k, v in DEFAULT_METHOD_SPECS.items()},
            },
        }
        section["config_sha256"] = _config_sha256(section)
        return section

    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )
    section = dict(cast(dict[str, Any], raw.get("step1a", raw)))
    if "calibrate" not in section:
        section["calibrate"] = {
            "defaults": dict(cast(dict[str, Any], section.get("defaults", {}))),
            "methods": dict(cast(dict[str, Any], section.get("methods", {}))),
        }
    section["config_sha256"] = _config_sha256(section)
    return section


def run_calibrate_suite(
    *,
    output_root: Path,
    datasets: list[str],
    seeds: list[int],
    alphas: list[float],
    methods: list[str],
    method_specs: dict[str, dict[str, Any]] | None = None,
    defaults: dict[str, Any] | None = None,
    calibrate_cfg: dict[str, Any] | None = None,
    config_sha256: str | None = None,
    update_readme: bool = True,
) -> None:
    """Evaluate all configured methods and miscoverage levels from cached logits."""
    resolved_specs = method_specs or {k: dict(v) for k, v in DEFAULT_METHOD_SPECS.items()}
    resolved_defaults = defaults or {}
    resolved_cal_cfg = calibrate_cfg or {}
    highlight_alpha = float(resolved_cal_cfg.get("readme_highlight_alpha", 0.10))
    pred_dir = output_root / "predictions"
    metric_dir = output_root / "metrics"
    summary_dir = output_root / "summary"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []
    cache_provenance: list[dict[str, Any]] = []
    per_class_acc: dict[tuple[str, str, float, int], list[dict[str, Any]]] = defaultdict(list)
    size_dist_acc: dict[tuple[str, str, float], list[dict[str, float]]] = defaultdict(list)

    for dataset_name in datasets:
        for seed in seeds:
            cache_path = output_root / "cache" / f"{dataset_name}_seed{seed}_logits.pt"
            if not cache_path.is_file():
                raise FileNotFoundError(f"Missing cached logits: {cache_path}")
            cached = cast(
                dict[str, Any],
                cast(Any, torch).load(cache_path, map_location="cpu", weights_only=False),
            )
            num_classes = int(cached["num_classes"])
            val_probs = torch.softmax(cast(torch.Tensor, cached["val_logits"]), dim=1)
            cal_probs = torch.softmax(cast(torch.Tensor, cached["cal_logits"]), dim=1)
            test_probs = torch.softmax(cast(torch.Tensor, cached["test_logits"]), dim=1)
            val_y = cast(torch.Tensor, cached["val_y"]).long()
            cal_y = cast(torch.Tensor, cached["cal_y"]).long()
            test_y = cast(torch.Tensor, cached["test_y"]).long()
            test_z = cast(torch.Tensor, cached["test_z"]).float()
            sample_ids = cast(list[str], cached["test_sample_ids"])
            cache_provenance.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "cache_path": str(cache_path),
                    "manifest_sha256": cached.get("manifest_sha256"),
                    "checkpoint_path": cached.get("checkpoint_path"),
                    "checkpoint_epoch": cached.get("checkpoint_epoch"),
                }
            )

            for alpha in alphas:
                for method in methods:
                    spec = resolved_specs.get(
                        method,
                        DEFAULT_METHOD_SPECS.get(method, {"base_method": method}),
                    )
                    res = _run_method_on_cached_probs(
                        method_spec=spec,
                        defaults=resolved_defaults,
                        calibrate_cfg=resolved_cal_cfg,
                        val_probs=val_probs,
                        val_y=val_y,
                        cal_probs=cal_probs,
                        cal_y=cal_y,
                        test_probs=test_probs,
                        num_classes=num_classes,
                        alpha=alpha,
                        seed=seed,
                    )
                    rows = _rows_from_predictions(
                        sample_ids=sample_ids,
                        y_true=test_y,
                        z_true=test_z,
                        test_probs=test_probs,
                        raw_sets=res["raw_sets"],
                        final_sets=res["final_sets"],
                        fallback_activated=res["fallback_activated"],
                        hull_activated=res["hull_activated"],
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

    _write_csv(summary_dir / "step1a_run_results.csv", run_rows)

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
    _write_csv(summary_dir / "step1a_summary.csv", summary_rows)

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
    _write_csv(summary_dir / "step1a_per_class_ci.csv", per_class_rows)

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
    _write_csv(summary_dir / "step1a_set_size_dist.csv", size_rows)

    provenance_payload = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config_sha256": config_sha256,
        "datasets": datasets,
        "seeds": seeds,
        "alphas": alphas,
        "methods": methods,
        "defaults": resolved_defaults,
        "method_specs": {m: resolved_specs.get(m, {}) for m in methods},
        "caches": cache_provenance,
    }
    (summary_dir / "step1a_provenance.json").write_text(
        json.dumps(provenance_payload, indent=2), encoding="utf-8"
    )

    if update_readme:
        _update_readme_with_summary(
            output_root,
            summary_rows,
            datasets,
            seeds,
            alphas,
            methods,
            highlight_alpha=highlight_alpha,
        )
    logger.info(f"Step 1-A calibration summary written to {summary_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1-A cluster evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Cache val/cal/test logits for one dataset/seed")
    p_ext.add_argument("--config", type=Path, default=None)
    p_ext.add_argument("--dataset", required=True, choices=("retinamnist", "utkface"))
    p_ext.add_argument("--seed", type=int, required=True)
    p_ext.add_argument("--data-dir", type=Path, default=None)
    p_ext.add_argument("--manifest-path", type=Path, default=None)
    p_ext.add_argument("--checkpoint-path", type=Path, default=None)
    p_ext.add_argument("--output-root", type=Path, default=None)
    p_ext.add_argument("--batch-size", type=int, default=None)
    p_ext.add_argument("--num-workers", type=int, default=None)
    p_ext.add_argument("--device", default=None)

    p_cal = sub.add_parser("calibrate", help="Run all baselines and alphas on cached logits")
    p_cal.add_argument("--config", type=Path, default=None)
    p_cal.add_argument(
        "--output-root",
        type=Path,
        default=None,
    )
    p_cal.add_argument("--datasets", nargs="+", default=None)
    p_cal.add_argument("--seeds", nargs="+", type=int, default=None)
    p_cal.add_argument("--alphas", nargs="+", type=float, default=None)
    p_cal.add_argument("--methods", nargs="+", default=None)
    p_cal.add_argument(
        "--apply-empty-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override per-method config for empty-set full-space fallback.",
    )
    p_cal.add_argument(
        "--apply-ordinal-hull",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override per-method config for add-only ordinal hull closure.",
    )
    p_cal.add_argument("--no-update-readme", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "extract":
        cfg = load_step1a_config(args.config)
        ds_name = str(args.dataset)
        seed = int(args.seed)
        datasets_cfg = cast(dict[str, dict[str, Any]], cfg.get("datasets", {}))
        ds_cfg = datasets_cfg.get(ds_name, {})
        extract_cfg = cast(dict[str, Any], cfg.get("extract", {}))

        data_dir_raw = args.data_dir or ds_cfg.get("data_dir")
        manifest_raw = args.manifest_path or ds_cfg.get("manifest_path")
        ckpt_raw = args.checkpoint_path or (
            str(ds_cfg["checkpoint_pattern"]).format(seed=seed)
            if "checkpoint_pattern" in ds_cfg
            else None
        )
        if data_dir_raw is None or manifest_raw is None or ckpt_raw is None:
            raise ValueError(
                "data_dir, manifest_path, and checkpoint_path must be supplied via --config or CLI."
            )
        output_root = Path(
            args.output_root
            or os.environ.get("STEP1A_OUTPUT_ROOT")
            or cfg.get("output_root", "./outputs/step1a")
        )
        extract_logits_cache(
            dataset_name=ds_name,
            seed=seed,
            data_dir=Path(data_dir_raw),
            manifest_path=Path(manifest_raw),
            checkpoint_path=Path(ckpt_raw),
            output_root=output_root,
            batch_size=int(args.batch_size or extract_cfg.get("batch_size", 128)),
            num_workers=int(args.num_workers or extract_cfg.get("num_workers", 4)),
            device_arg=str(args.device or extract_cfg.get("device", "auto")),
            num_classes=int(ds_cfg.get("num_classes", 5)),
            image_size=int(ds_cfg.get("image_size", 128)),
            norm_mean=cast(Sequence[float] | None, ds_cfg.get("norm_mean")),
            norm_std=cast(Sequence[float] | None, ds_cfg.get("norm_std")),
            architecture=str(extract_cfg.get("architecture", "resnet18")),
            config_sha256=str(cfg.get("config_sha256", "")),
        )
    elif args.command == "calibrate":
        cfg = load_step1a_config(args.config)
        cal_cfg = cast(dict[str, Any], cfg.get("calibrate", {}))
        output_root = Path(
            args.output_root
            or os.environ.get("STEP1A_OUTPUT_ROOT")
            or cfg.get("output_root", "./outputs/step1a")
        )
        defaults = dict(cast(dict[str, Any], cal_cfg.get("defaults", {})))
        raw_methods = cast(dict[str, dict[str, Any]], cal_cfg.get("methods", {}))
        method_specs = {k: dict(v) for k, v in raw_methods.items()}
        for spec in method_specs.values():
            if args.apply_empty_fallback is not None:
                spec["apply_empty_fallback"] = bool(args.apply_empty_fallback)
            if args.apply_ordinal_hull is not None:
                spec["apply_ordinal_hull"] = bool(args.apply_ordinal_hull)
        methods = (
            [str(m) for m in args.methods]
            if args.methods is not None
            else list(method_specs.keys())
        )
        datasets_obj = cfg.get("datasets", ["retinamnist", "utkface"])
        default_datasets = (
            list(cast(dict[str, Any], datasets_obj).keys())
            if isinstance(datasets_obj, dict)
            else [str(d) for d in datasets_obj]
        )
        datasets = (
            [str(d) for d in args.datasets]
            if args.datasets is not None
            else default_datasets
        )
        seeds = (
            [int(s) for s in args.seeds]
            if args.seeds is not None
            else [int(s) for s in cfg.get("seeds", [0, 1, 2, 3, 4])]
        )
        alphas = (
            [float(a) for a in args.alphas]
            if args.alphas is not None
            else [float(a) for a in cfg.get("alphas", [0.05, 0.10, 0.15, 0.20])]
        )
        update_readme = (
            False
            if args.no_update_readme
            else bool(cal_cfg.get("update_readme", True))
        )
        run_calibrate_suite(
            output_root=output_root,
            datasets=datasets,
            seeds=seeds,
            alphas=alphas,
            methods=methods,
            method_specs=method_specs,
            defaults=defaults,
            calibrate_cfg=cal_cfg,
            config_sha256=str(cfg.get("config_sha256", "")),
            update_readme=update_readme,
        )


if __name__ == "__main__":
    main()
