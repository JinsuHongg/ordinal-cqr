"""Solar flare (SuryaBench) zero-training temporal breakdown (2020-2024)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import torch
import zarr  # pyright: ignore[reportMissingTypeStubs]
from loguru import logger
from omegaconf import OmegaConf
from sklearn.cluster import KMeans  # pyright: ignore[reportMissingTypeStubs]
from torch.utils.data import DataLoader, Dataset

from ordinal_cqr.datasets.flare_cls_datasets import (
    _map_goes_class,  # pyright: ignore[reportPrivateUsage]
    filter_ocqr_flare_rows,
)
from ordinal_cqr.datasets.surya_zarr import (
    discover_surya_year_groups,
    surya_year_store_path,
    timestamps_in_surya_year_partition,
    unambiguous_surya_timestamps,
)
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
from ordinal_cqr.models import ResNetCls, ResNetQR


def _config_sha256(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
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


def load_solar_temporal_config(config_path: Path) -> dict[str, Any]:
    """Load and resolve the solar temporal YAML config with deterministic SHA-256."""
    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )
    section = dict(cast(dict[str, Any], raw.get("solar_temporal", raw)))
    section["config_sha256"] = _config_sha256(section)
    return section


def _map_cls_to_intensity(each_cls: str) -> float:
    """Map a GOES class string to nominal X-ray intensity without importing ``datasets``."""
    mapping_dict = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}
    if each_cls == "FQ":
        return 1e-9
    goes_cls = each_cls[0]
    sub_cls = float(each_cls[1:])
    sub_cls = 0.1 if sub_cls == 0 else sub_cls
    return mapping_dict[goes_cls] * sub_cls


def ensure_max_intensity_csv(source_csv: Path, dest_csv: Path) -> Path:
    """Create a derived index CSV containing ``max_intensity`` atomically."""
    df = pd.read_csv(source_csv)  # pyright: ignore[reportUnknownMemberType]
    if "max_intensity" not in df.columns:
        df = df.copy()
        df["max_intensity"] = cast(Any, df["max_goes_class"]).map(_map_cls_to_intensity)
    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = dest_csv.with_name(f"{dest_csv.name}.{os.getpid()}.tmp")
    cast(Any, df).to_csv(tmp_csv, index=False)
    tmp_csv.replace(dest_csv)
    return dest_csv


def _load_solar_model(
    family: str, checkpoint_path: Path, device: torch.device
) -> torch.nn.Module:
    ckpt = cast(
        dict[str, Any],
        cast(Any, torch).load(checkpoint_path, map_location="cpu", weights_only=False),
    )
    hparams = cast(dict[str, Any], ckpt.get("hyper_parameters", {}))
    if family in {"cls", "copoc"}:
        model: torch.nn.Module = ResNetCls(
            model_type=str(hparams["model_type"]),
            base_model_dict=hparams["base_model_dict"],
            optimizer_dict=hparams.get("optimizer_dict", {"type": "adamw", "lr": 1e-4}),
            scheduler_dict=hparams.get("scheduler_dict", {"use": "none"}),
            loss_dict=hparams.get("loss_dict"),
        )
    elif family == "qr":
        model = ResNetQR(
            model_type=str(hparams["model_type"]),
            module_dict=hparams["module_dict"],
            base_model_dict=hparams["base_model_dict"],
            optimizer_dict=hparams.get("optimizer_dict", {"type": "adamw", "lr": 1e-4}),
            scheduler_dict=hparams.get("scheduler_dict", {"use": "none"}),
        )
    else:
        raise ValueError(f"Unsupported solar model family: {family}")
    model.load_state_dict(cast(dict[str, torch.Tensor], ckpt["state_dict"]), strict=True)
    model.to(device)
    model.eval()
    return model


class _SuryaZarrDataset(Dataset[tuple[torch.Tensor, float, int]]):
    """Minimal Zarr v2 reader matching the conference SuryaBench preprocessing."""

    def __init__(
        self,
        *,
        zarr_path: Path,
        index_csv: Path,
        stat_path: Path,
        limb_mask_path: Path,
        expected_channels: int,
        expected_image_size: tuple[int, int],
        fq_max_intensity: float,
        excluded_goes_classes: tuple[str, ...],
    ) -> None:
        self.zarr_path = zarr_path
        stats = OmegaConf.load(stat_path)
        self.mean = np.asarray(stats.mean, dtype=np.float32)[:, None, None]
        self.std = np.asarray(stats.std, dtype=np.float32)[:, None, None]
        self.limb_mask = np.asarray(np.load(limb_mask_path), dtype=np.float32)[None, :, :]
        expected_ch_names = [str(c) for c in stats.channels]
        if self.mean.shape[0] != expected_channels or self.limb_mask.shape[-2:] != expected_image_size:
            raise ValueError("Stats or limb mask dimensions do not match expected Surya shape.")

        raw_df = pd.read_csv(index_csv)  # pyright: ignore[reportUnknownMemberType]
        if "max_intensity" not in raw_df.columns:
            raw_df = raw_df.copy()
            raw_df["max_intensity"] = cast(Any, raw_df["max_goes_class"]).map(_map_cls_to_intensity)
        filtered = filter_ocqr_flare_rows(
            raw_df,
            ordinal_label_column="max_goes_class",
            numeric_target_column="max_intensity",
            fq_max_intensity=fq_max_intensity,
            excluded_goes_classes=excluded_goes_classes,
        )
        filtered = filtered.copy()
        filtered["timestamp"] = cast(Any, pd).to_datetime(filtered["timestamp"])
        split_years = {str(int(y)) for y in cast(Any, filtered["timestamp"]).dt.year.unique()}
        label_map: dict[pd.Timestamp, tuple[float, int]] = {}
        for row in cast(Any, filtered[["timestamp", "max_intensity", "max_goes_class"]]).itertuples(index=False):
            ts = cast(pd.Timestamp, pd.Timestamp(row[0]))
            z_val = float(np.log10(float(row[1])) + 9.0)
            g_str = str(row[2]).upper()
            y_val = 0 if g_str == "FQ" else _map_goes_class(g_str)
            label_map[ts] = (z_val, y_val)

        available_years = [y for y in discover_surya_year_groups(zarr_path) if y in split_years]
        records: list[tuple[pd.Timestamp, str, int, float, int]] = []
        for year in available_years:
            store_path = surya_year_store_path(zarr_path, year)
            group: Any = cast(Any, zarr).open_group(str(store_path), mode="r")
            img_arr: Any = group["images"]
            ch_names = [str(c) for c in img_arr.attrs.get("channels", [])]
            if ch_names and ch_names != expected_ch_names:
                raise ValueError(f"Channel mismatch in {store_path}: {ch_names} != {expected_ch_names}")
            if int(img_arr.shape[1]) != expected_channels or tuple(int(d) for d in img_arr.shape[-2:]) != expected_image_size:
                raise ValueError(f"Unexpected image shape in {store_path}: {img_arr.shape}")
            raw_ns = np.asarray(group["time"][:], dtype=np.int64)
            ts_index = pd.DatetimeIndex(raw_ns)
            in_year = timestamps_in_surya_year_partition(ts_index, year)
            unique_ts = set(unambiguous_surya_timestamps(in_year).tolist())
            for frame_idx, ts_ns in enumerate(raw_ns):
                ts = cast(pd.Timestamp, pd.Timestamp(ts_ns))
                if ts in unique_ts and ts in label_map:
                    z_val, y_val = label_map[ts]
                    records.append((ts, year, frame_idx, z_val, y_val))

        records.sort(key=lambda item: item[0])
        self._records = records
        self.valid_timestamps = [item[0] for item in records]
        self._stores: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self._records)

    def _get_images_array(self, year: str) -> Any:
        if year not in self._stores:
            store_path = surya_year_store_path(self.zarr_path, year)
            self._stores[year] = cast(Any, zarr).open_group(str(store_path), mode="r")["images"]
        return self._stores[year]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, int]:
        _ts, year, frame_idx, z_val, y_val = self._records[idx]
        arr = np.asarray(self._get_images_array(year)[frame_idx], dtype=np.float32)
        transformed = np.sign(arr) * np.log1p(np.abs(arr))
        normalized = ((transformed - self.mean) / self.std) * self.limb_mask
        # Surya ResNet backbones expect (C, T, H, W) per sample (T=1).
        return cast(
            torch.Tensor,
            cast(Any, torch)
            .from_numpy(np.ascontiguousarray(normalized, dtype=np.float32))
            .unsqueeze(1),
        ), z_val, y_val


def _build_split_dataset(
    split_name: str, index_csv: Path, data_cfg: dict[str, Any]
) -> _SuryaZarrDataset:
    del split_name
    img_size_raw = [int(v) for v in data_cfg.get("expected_image_size", [224, 224])]
    excluded = tuple(str(v) for v in data_cfg.get("excluded_goes_classes", ["M0.9"]))
    return _SuryaZarrDataset(
        zarr_path=Path(str(data_cfg["zarr_path"])),
        index_csv=index_csv,
        stat_path=Path(str(data_cfg["stat_path"])),
        limb_mask_path=Path(str(data_cfg["limb_mask_path"])),
        expected_channels=int(data_cfg.get("expected_channels", 13)),
        expected_image_size=(img_size_raw[0], img_size_raw[1]),
        fq_max_intensity=float(data_cfg.get("fq_max_intensity_exclusion_threshold", 1e-7)),
        excluded_goes_classes=excluded,
    )


def _forward_solar_split(
    model: torch.nn.Module,
    dataset: _SuryaZarrDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, Any]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    preds_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    z_list: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            x = cast(torch.Tensor, batch[0]).to(device)
            z = cast(torch.Tensor, batch[1]).float()
            y = cast(torch.Tensor, batch[2]).long()
            out = cast(torch.Tensor, model(x)).cpu()
            preds_list.append(out)
            y_list.append(y)
            z_list.append(z)
    timestamps = [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in dataset.valid_timestamps]
    preds = torch.cat(preds_list, dim=0)
    if preds.shape[0] != len(timestamps):
        raise RuntimeError(
            f"Prediction count ({preds.shape[0]}) != timestamp count ({len(timestamps)})."
        )
    return {
        "outputs": preds,
        "y": torch.cat(y_list, dim=0),
        "z": torch.cat(z_list, dim=0),
        "timestamps": timestamps,
    }


def extract_solar_predictions(
    *,
    family: str,
    seed: int,
    cfg: dict[str, Any],
    output_root: Path,
) -> Path:
    """Run inference for one existing solar checkpoint and cache outputs with timestamps."""
    start = time.perf_counter()
    data_cfg = cast(dict[str, Any], cfg["data"])
    extract_cfg = cast(dict[str, Any], cfg["extract"])
    ckpt_rel = cast(dict[str, dict[Any, str]], cfg["checkpoints"])[family][seed]
    ckpt_path = Path(str(cfg["checkpoint_base"])) / ckpt_rel
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing solar checkpoint: {ckpt_path}")

    device = _resolve_device(str(extract_cfg.get("device", "auto")))
    batch_size = int(extract_cfg.get("batch_size", 128))
    num_workers = int(extract_cfg.get("num_workers", 4))
    index_dir = Path(str(data_cfg["index_dir"]))
    split_files = cast(dict[str, str], data_cfg["split_files"])
    cache_dir = output_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    model = _load_solar_model(family, ckpt_path, device)
    payload: dict[str, Any] = {
        "family": family,
        "seed": seed,
        "checkpoint_path": str(ckpt_path),
        "zarr_path": str(data_cfg["zarr_path"]),
        "num_classes": int(cfg["num_classes"]),
        "thresholds": [float(v) for v in cfg["thresholds"]],
        "config_sha256": str(cfg["config_sha256"]),
    }
    for split_name, key_prefix in (
        ("validation", "val"),
        ("calibration", "cal"),
        ("test", "test"),
    ):
        src_csv = index_dir / split_files[split_name]
        derived_csv = cache_dir / f"solar_index_{split_name}_enriched.csv"
        if not derived_csv.is_file():
            ensure_max_intensity_csv(src_csv, derived_csv)
        ds = _build_split_dataset(split_name, derived_csv, data_cfg)
        split_out = _forward_solar_split(model, ds, batch_size, num_workers, device)
        for subkey, value in split_out.items():
            payload[f"{key_prefix}_{subkey}"] = value

    payload["extract_wall_seconds"] = time.perf_counter() - start
    out_path = cache_dir / f"{family}_seed{seed}.pt"
    cast(Any, torch).save(payload, out_path)
    logger.info(
        f"Cached solar {family} seed={seed} ({len(payload['test_timestamps'])} test rows) "
        f"in {payload['extract_wall_seconds']:.1f}s -> {out_path}"
    )
    return out_path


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


def compute_slice_metrics(
    *,
    raw_sets: torch.Tensor,
    final_sets: torch.Tensor,
    hull_activated: torch.Tensor,
    y_true: torch.Tensor,
    num_classes: int,
    mask: torch.Tensor | None = None,
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    """Compute aggregate and present-class metrics on an optional boolean slice."""
    if mask is not None:
        raw_sets = raw_sets[mask]
        final_sets = final_sets[mask]
        hull_activated = hull_activated[mask]
        y_true = y_true[mask]

    n = int(y_true.numel())
    if n == 0:
        return {}, []
    covered = final_sets.gather(1, y_true.view(-1, 1)).squeeze(1)
    raw_sizes = raw_sets.sum(dim=1).float()
    final_sizes = final_sets.sum(dim=1).float()
    frag = _fragmented_mask(final_sets).float()
    raw_empty = (raw_sets.sum(dim=1) == 0).float()

    per_class: list[dict[str, Any]] = []
    present_covs: list[float] = []
    for k in range(num_classes):
        cls_mask = y_true == k
        nk = int(cls_mask.sum().item())
        if nk == 0:
            continue
        cov_cnt = int(covered[cls_mask].sum().item())
        cov_rate = cov_cnt / nk
        ci_lo, ci_hi = wilson_confidence_interval(cov_cnt, nk)
        present_covs.append(cov_rate)
        per_class.append(
            {
                "class_id": k,
                "count": nk,
                "covered_count": cov_cnt,
                "coverage": cov_rate,
                "wilson_ci95_low": ci_lo,
                "wilson_ci95_high": ci_hi,
                "mean_set_size": float(final_sizes[cls_mask].mean().item()),
            }
        )

    agg: dict[str, float | int] = {
        "n_samples": n,
        "n_present_classes": len(present_covs),
        "marginal_coverage": float(covered.float().mean().item()),
        "macro_class_coverage": float(np.mean(present_covs)),
        "worst_class_coverage": float(np.min(present_covs)),
        "mean_set_size": float(final_sizes.mean().item()),
        "full_set_rate": float((final_sizes == num_classes).float().mean().item()),
        "fragmented_set_rate": float(frag.mean().item()),
        "raw_empty_rate": float(raw_empty.mean().item()),
        "hull_activation_rate": float(hull_activated.float().mean().item()),
        "hull_inflation": float((final_sizes - raw_sizes).mean().item()),
    }
    return agg, per_class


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
    q_inf_count = 0

    if base == "lac":
        scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(scores, alpha)
        q_inf_count = int(torch.isinf(q_hat).item())
        raw_sets = test_probs >= (1.0 - q_hat)
    elif base == "m_lac":
        scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(scores, cal_y, num_classes, alpha)
        q_inf_count = int(torch.isinf(q_hats).sum().item())
        raw_sets = test_probs >= (1.0 - q_hats.view(1, -1))
    elif base == "aps":
        u_cal = torch.rand(cal_probs.shape[0], generator=gen) if aps_rand else None
        u_test = torch.rand(test_probs.shape[0], generator=gen) if aps_rand else None
        scores = _aps_scores(cal_probs, u=u_cal).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hat = _exact_augmented_quantile(scores, alpha)
        q_inf_count = int(torch.isinf(q_hat).item())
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
        q_inf_count = int(torch.isinf(q_hats).sum().item())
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
        q_inf_count = int(torch.isinf(q_hat).item())
        raw_sets = oaps_prediction_sets(test_probs, q_hat)
    elif base == "m_oaps":
        scores = oaps_entry_scores(cal_probs).gather(1, cal_y.view(-1, 1)).squeeze(1)
        q_hats = _classwise_quantiles(scores, cal_y, num_classes, alpha)
        q_inf_count = int(torch.isinf(q_hats).sum().item())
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
        scores = (
            raps_scores(cal_probs, k_reg=k_reg, lam=lam, u=u_cal)
            .gather(1, cal_y.view(-1, 1))
            .squeeze(1)
        )
        q_hat = _exact_augmented_quantile(scores, alpha)
        q_inf_count = int(torch.isinf(q_hat).item())
        raw_sets = raps_prediction_sets(
            test_probs,
            q_hat,
            k_reg=k_reg,
            lam=lam,
            u=u_test,
            randomized=aps_rand,
            disallow_zero_sets=aps_no_zero,
        )
    elif base == "clustered":
        c_cfg = cast(dict[str, Any], eval_cfg.get("clustered", {}))
        n_clusters = int(c_cfg.get("num_clusters", 2))
        cal_scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
        feats = np.asarray(
            [
                np.quantile(cal_scores[cal_y == k].numpy(), [0.25, 0.5, 0.75, 0.9])
                for k in range(num_classes)
            ],
            dtype=np.float64,
        )
        km: Any = KMeans(
            n_clusters=min(n_clusters, num_classes),
            n_init="auto",
            random_state=int(c_cfg.get("random_state", 42)),
        )
        km.fit(feats)
        class_to_cluster = torch.tensor(km.labels_, dtype=torch.long)
        q_hats = torch.empty(num_classes, dtype=cal_scores.dtype)
        for cid in sorted({int(v.item()) for v in class_to_cluster}):
            members = torch.isin(cal_y, torch.where(class_to_cluster == cid)[0])
            q_val = _exact_augmented_quantile(cal_scores[members], alpha)
            q_hats[class_to_cluster == cid] = q_val
        q_inf_count = int(torch.isinf(q_hats).sum().item())
        raw_sets = test_probs >= (1.0 - q_hats.view(1, -1))
    else:
        raise ValueError(f"Unsupported base method: {base}")

    post = apply_ordinal_postprocessing(
        raw_sets, apply_empty_fallback=fb, apply_ordinal_hull=hl
    )
    return (
        post["raw"],
        post["final"],
        post["hull_activated"],
        q_inf_count,
    )


def _run_copoc_pooled_aps(
    cal_probs: torch.Tensor,
    cal_y: torch.Tensor,
    test_probs: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    scores = _aps_scores(cal_probs, u=None).gather(1, cal_y.view(-1, 1)).squeeze(1)
    q_hat = _exact_augmented_quantile(scores, alpha)
    raw_sets = aps_prediction_sets(test_probs, q_hat)
    return raw_sets, raw_sets, torch.zeros(raw_sets.shape[0], dtype=torch.bool), int(torch.isinf(q_hat).item())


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


def _run_ocqr_variant(
    *,
    variant_spec: dict[str, Any],
    cal_q: torch.Tensor,
    cal_z: torch.Tensor,
    cal_y: torch.Tensor,
    test_q: torch.Tensor,
    lower_idx: int,
    upper_idx: int,
    thresholds: Sequence[float],
    num_classes: int,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    class_wise = bool(variant_spec.get("class_wise", True))
    fb = bool(variant_spec.get("apply_empty_fallback", True))
    hl = bool(variant_spec.get("apply_ordinal_hull", True))
    clip_nonneg = bool(variant_spec.get("clip_nonnegative", False))
    c_lo = torch.minimum(cal_q[:, lower_idx], cal_q[:, upper_idx])
    c_hi = torch.maximum(cal_q[:, lower_idx], cal_q[:, upper_idx])
    scores = torch.maximum(c_lo - cal_z, cal_z - c_hi)
    if class_wise:
        q_corr = _classwise_quantiles(scores, cal_y, num_classes, alpha)
        q_inf_count = int(torch.isinf(q_corr).sum().item())
    else:
        q_corr = _exact_augmented_quantile(scores, alpha)
        q_inf_count = int(torch.isinf(q_corr).item())
    if clip_nonneg:
        q_corr = torch.clamp_min(q_corr, 0.0)
    t_lo = torch.minimum(test_q[:, lower_idx], test_q[:, upper_idx])
    t_hi = torch.maximum(test_q[:, lower_idx], test_q[:, upper_idx])
    raw_sets = _ocqr_raw_sets(t_lo, t_hi, q_corr, thresholds)
    post = apply_ordinal_postprocessing(raw_sets, apply_empty_fallback=fb, apply_ordinal_hull=hl)
    return (
        post["raw"],
        post["final"],
        post["hull_activated"],
        q_inf_count,
    )


def _record_slices(
    *,
    run_rows: list[dict[str, Any]],
    per_class_acc: dict[tuple[str, str, float, int], list[dict[str, Any]]],
    method: str,
    family: str,
    alpha: float,
    seed: int,
    raw_sets: torch.Tensor,
    final_sets: torch.Tensor,
    hull_act: torch.Tensor,
    q_inf_count: int,
    test_y: torch.Tensor,
    test_years: np.ndarray[Any, Any],
    years: list[int],
    num_classes: int,
) -> None:
    slices: list[tuple[str, torch.Tensor | None]] = [("overall", None)]
    for yr in years:
        slices.append((str(yr), torch.tensor(test_years == yr, dtype=torch.bool)))
    for slice_name, mask in slices:
        agg, pc = compute_slice_metrics(
            raw_sets=raw_sets,
            final_sets=final_sets,
            hull_activated=hull_act,
            y_true=test_y,
            num_classes=num_classes,
            mask=mask,
        )
        if not agg:
            continue
        run_rows.append(
            {
                "slice": slice_name,
                "family": family,
                "method": method,
                "alpha": alpha,
                "seed": seed,
                "n_samples": agg["n_samples"],
                "n_present_classes": agg["n_present_classes"],
                "marginal_coverage": agg["marginal_coverage"],
                "macro_class_coverage": agg["macro_class_coverage"],
                "worst_class_coverage": agg["worst_class_coverage"],
                "mean_set_size": agg["mean_set_size"],
                "full_set_rate": agg["full_set_rate"],
                "fragmented_set_rate": agg["fragmented_set_rate"],
                "raw_empty_rate": agg["raw_empty_rate"],
                "hull_activation_rate": agg["hull_activation_rate"],
                "hull_inflation": agg["hull_inflation"],
                "q_inf_count": q_inf_count,
            }
        )
        for item in pc:
            per_class_acc[(slice_name, method, alpha, int(item["class_id"]))].append(item)


def _write_readme(
    output_root: Path,
    summary_rows: list[dict[str, Any]],
    highlight_alpha: float,
    zarr_path: str,
) -> None:
    sub = [
        r
        for r in summary_rows
        if abs(float(r["alpha"]) - highlight_alpha) < 1e-6
        and r["method"] in {"lac", "aps", "oaps", "copoc", "m_lac_hull", "m_aps_hull", "m_oaps_hull", "ocqr", "ocqr_pooled"}
    ]
    lines = [
        "| Slice | Method | N | Classes | Marginal (%) | Macro (%) | Worst-Class (%) | Mean Size | Hull (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(sub, key=lambda x: (str(x["slice"]), str(x["method"]))):
        lines.append(
            "| {slice} | {method} | {n} | {nc} | {marg:.1f}±{mstd:.1f} | {mac:.1f}±{macstd:.1f} | "
            "{worst:.1f}±{wstd:.1f} | {size:.2f}±{sstd:.2f} | {hull:.1f} |".format(
                slice=r["slice"],
                method=r["method"],
                n=int(r["n_samples"]),
                nc=int(r["n_present_classes"]),
                marg=100.0 * float(r["marginal_coverage_mean"]),
                mstd=100.0 * float(r["marginal_coverage_std"]),
                mac=100.0 * float(r["macro_class_coverage_mean"]),
                macstd=100.0 * float(r["macro_class_coverage_std"]),
                worst=100.0 * float(r["worst_class_coverage_mean"]),
                wstd=100.0 * float(r["worst_class_coverage_std"]),
                size=float(r["mean_set_size_mean"]),
                sstd=float(r["mean_set_size_std"]),
                hull=100.0 * float(r["hull_activation_rate_mean"]),
            )
        )
    content = "\n".join(
        [
            "# Solar Flare Temporal Breakdown Summary (`journal_v1/solar_temporal`)",
            "",
            f"- **Status**: Completed ({datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')})",
            f"- **Zarr Store**: `{zarr_path}` (note: rebuilt store differs from the deleted Aug 2026 27,620-row conference store)",
            f"- **Highlight Alpha**: `{highlight_alpha:.2f}` (QR checkpoints are `[0.05, 0.50, 0.95]`, so OCQR is evaluated at `alpha=0.10`)",
            "- **Caveat**: Temporal evaluation across solar cycle rise (2020-2024) reflects distribution shift, not i.i.d. exchangeability.",
            "",
            "## Key Methods by Year (`alpha = 0.10`)",
            "",
            *lines,
            "",
            "## Artifacts",
            "",
            "- `cache/`: `{family}_seed{s}.pt` (val/cal/test outputs with exact timestamps)",
            "- `summary/`: `solar_temporal_run_results.csv`, `solar_temporal_summary.csv`, `solar_temporal_per_class_ci.csv`, `solar_temporal_provenance.json`",
            "",
        ]
    )
    (output_root / "README.md").write_text(content, encoding="utf-8")


def run_evaluate_suite(
    *,
    output_root: Path,
    cfg: dict[str, Any],
    seeds: list[int] | None = None,
) -> None:
    """Evaluate cached solar outputs across overall and per-year (2020-2024) slices."""
    eval_cfg = cast(dict[str, Any], cfg["evaluate"])
    seed_list = seeds if seeds is not None else [int(s) for s in cfg["seeds"]]
    cls_alphas = [float(a) for a in cfg["cls_alphas"]]
    qr_alpha = float(cfg["qr_alpha"])
    years = [int(y) for y in cfg["years"]]
    num_classes = int(cfg["num_classes"])
    thresholds = [float(t) for t in cfg["thresholds"]]
    cls_methods = cast(dict[str, dict[str, Any]], eval_cfg["cls_methods"])
    qr_methods = cast(dict[str, dict[str, Any]], eval_cfg["qr_methods"])
    cache_dir = output_root / "cache"
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []
    per_class_acc: dict[tuple[str, str, float, int], list[dict[str, Any]]] = defaultdict(list)

    for seed in seed_list:
        for family in ("cls", "copoc", "qr"):
            cache_path = cache_dir / f"{family}_seed{seed}.pt"
            if not cache_path.is_file():
                raise FileNotFoundError(f"Missing solar cache: {cache_path}")
            cached = cast(
                dict[str, Any],
                cast(Any, torch).load(cache_path, map_location="cpu", weights_only=False),
            )
            test_y = cast(torch.Tensor, cached["test_y"]).long()
            test_years = np.asarray([int(ts[:4]) for ts in cast(list[str], cached["test_timestamps"])])
            cal_y = cast(torch.Tensor, cached["cal_y"]).long()

            if family == "cls":
                val_probs = torch.softmax(cast(torch.Tensor, cached["val_outputs"]).float(), dim=1)
                val_y = cast(torch.Tensor, cached["val_y"]).long()
                cal_probs = torch.softmax(cast(torch.Tensor, cached["cal_outputs"]).float(), dim=1)
                test_probs = torch.softmax(cast(torch.Tensor, cached["test_outputs"]).float(), dim=1)
                for alpha in cls_alphas:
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
                        _record_slices(
                            run_rows=run_rows,
                            per_class_acc=per_class_acc,
                            method=m_name,
                            family=family,
                            alpha=alpha,
                            seed=seed,
                            raw_sets=raw_s,
                            final_sets=final_s,
                            hull_act=hull_a,
                            q_inf_count=q_inf,
                            test_y=test_y,
                            test_years=test_years,
                            years=years,
                            num_classes=num_classes,
                        )
            elif family == "copoc":
                cal_probs = torch.softmax(cast(torch.Tensor, cached["cal_outputs"]).float(), dim=1)
                test_probs = torch.softmax(cast(torch.Tensor, cached["test_outputs"]).float(), dim=1)
                for alpha in cls_alphas:
                    raw_s, final_s, hull_a, q_inf = _run_copoc_pooled_aps(
                        cal_probs, cal_y, test_probs, alpha
                    )
                    _record_slices(
                        run_rows=run_rows,
                        per_class_acc=per_class_acc,
                        method="copoc",
                        family=family,
                        alpha=alpha,
                        seed=seed,
                        raw_sets=raw_s,
                        final_sets=final_s,
                        hull_act=hull_a,
                        q_inf_count=q_inf,
                        test_y=test_y,
                        test_years=test_years,
                        years=years,
                        num_classes=num_classes,
                    )
            else:
                cal_q = cast(torch.Tensor, cached["cal_outputs"]).float()
                cal_z = cast(torch.Tensor, cached["cal_z"]).float()
                test_q = cast(torch.Tensor, cached["test_outputs"]).float()
                lo_idx = int(eval_cfg.get("qr_lower_idx", 0))
                hi_idx = int(eval_cfg.get("qr_upper_idx", 2))
                for m_name, m_spec in qr_methods.items():
                    raw_s, final_s, hull_a, q_inf = _run_ocqr_variant(
                        variant_spec=m_spec,
                        cal_q=cal_q,
                        cal_z=cal_z,
                        cal_y=cal_y,
                        test_q=test_q,
                        lower_idx=lo_idx,
                        upper_idx=hi_idx,
                        thresholds=thresholds,
                        num_classes=num_classes,
                        alpha=qr_alpha,
                    )
                    _record_slices(
                        run_rows=run_rows,
                        per_class_acc=per_class_acc,
                        method=m_name,
                        family=family,
                        alpha=qr_alpha,
                        seed=seed,
                        raw_sets=raw_s,
                        final_sets=final_s,
                        hull_act=hull_a,
                        q_inf_count=q_inf,
                        test_y=test_y,
                        test_years=test_years,
                        years=years,
                        num_classes=num_classes,
                    )

    _write_csv(summary_dir / "solar_temporal_run_results.csv", run_rows)
    grouped: dict[tuple[str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(str(row["slice"]), str(row["family"]), str(row["method"]), float(row["alpha"]))].append(row)

    metric_cols = [
        "marginal_coverage",
        "macro_class_coverage",
        "worst_class_coverage",
        "mean_set_size",
        "full_set_rate",
        "fragmented_set_rate",
        "raw_empty_rate",
        "hull_activation_rate",
        "hull_inflation",
        "q_inf_count",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (slice_name, family, method, alpha), grp in sorted(grouped.items()):
        out: dict[str, Any] = {
            "slice": slice_name,
            "family": family,
            "method": method,
            "alpha": alpha,
            "n_runs": len(grp),
            "n_samples": int(grp[0]["n_samples"]),
            "n_present_classes": int(grp[0]["n_present_classes"]),
        }
        for col in metric_cols:
            m_val, s_val = _mean_std([float(r[col]) for r in grp])
            out[f"{col}_mean"] = m_val
            out[f"{col}_std"] = s_val
        summary_rows.append(out)
    _write_csv(summary_dir / "solar_temporal_summary.csv", summary_rows)

    pc_rows: list[dict[str, Any]] = []
    for (slice_name, method, alpha, cid), grp in sorted(per_class_acc.items()):
        cov_m, cov_s = _mean_std([float(r["coverage"]) for r in grp])
        size_m, size_s = _mean_std([float(r["mean_set_size"]) for r in grp])
        cnt = int(grp[0]["count"])
        ci_lo, ci_hi = wilson_confidence_interval(round(cov_m * cnt), cnt)
        pc_rows.append(
            {
                "slice": slice_name,
                "method": method,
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
    _write_csv(summary_dir / "solar_temporal_per_class_ci.csv", pc_rows)

    prov = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config_sha256": str(cfg["config_sha256"]),
        "zarr_path": str(cfg["data"]["zarr_path"]),
        "seeds": seed_list,
        "cls_alphas": cls_alphas,
        "qr_alpha": qr_alpha,
        "years": years,
    }
    (summary_dir / "solar_temporal_provenance.json").write_text(
        json.dumps(prov, indent=2), encoding="utf-8"
    )
    if bool(eval_cfg.get("update_readme", True)):
        _write_readme(
            output_root,
            summary_rows,
            float(eval_cfg.get("readme_highlight_alpha", 0.10)),
            str(cfg["data"]["zarr_path"]),
        )
    logger.info(f"Solar temporal breakdown written to {summary_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solar flare temporal breakdown suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract val/cal/test predictions with timestamps")
    p_ext.add_argument("--config", type=Path, required=True)
    p_ext.add_argument("--family", required=True, choices=("cls", "copoc", "qr"))
    p_ext.add_argument("--seed", type=int, required=True)
    p_ext.add_argument("--output-root", type=Path, default=None)

    p_ev = sub.add_parser("evaluate", help="Run overall and per-year conformal evaluation")
    p_ev.add_argument("--config", type=Path, required=True)
    p_ev.add_argument("--output-root", type=Path, default=None)
    p_ev.add_argument("--seeds", nargs="+", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_solar_temporal_config(Path(args.config))
    output_root = Path(
        args.output_root
        or os.environ.get("SOLAR_TEMPORAL_OUTPUT_ROOT")
        or cfg["output_root"]
    )
    if args.command == "extract":
        extract_solar_predictions(
            family=str(args.family),
            seed=int(args.seed),
            cfg=cfg,
            output_root=output_root,
        )
    elif args.command == "evaluate":
        run_evaluate_suite(
            output_root=output_root,
            cfg=cfg,
            seeds=[int(s) for s in args.seeds] if args.seeds is not None else None,
        )


if __name__ == "__main__":
    main()
