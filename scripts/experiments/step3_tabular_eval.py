"""Step 3 tabular ordinal benchmark suite (California Housing & Parkinsons UPDRS)."""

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

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import torch
from loguru import logger
from omegaconf import OmegaConf
from sklearn.cluster import KMeans  # pyright: ignore[reportMissingTypeStubs]
from sklearn.model_selection import StratifiedShuffleSplit  # pyright: ignore[reportMissingTypeStubs]
from sklearn.preprocessing import StandardScaler  # pyright: ignore[reportMissingTypeStubs]
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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


def _config_sha256(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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


def load_step3_config(config_path: Path) -> dict[str, Any]:
    """Load and resolve Step 3 tabular YAML configuration with SHA-256 hash."""
    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )
    section = dict(cast(dict[str, Any], raw.get("step3", raw)))
    section["config_sha256"] = _config_sha256(section)
    return section


class _TabularMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int],
        out_features: int,
        dropout: float,
    ) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        layers: list[nn.Module] = []
        prev = in_features
        for h_dim in hidden_dims:
            layers.extend([nn.Linear(prev, int(h_dim)), nn.ReLU(), nn.Dropout(p=dropout)])
            prev = int(h_dim)
        layers.append(nn.Linear(prev, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(x))


def _multi_quantile_pinball_loss(
    preds: torch.Tensor, targets: torch.Tensor, quantiles: torch.Tensor
) -> torch.Tensor:
    diff = targets.unsqueeze(1) - preds
    q = quantiles.view(1, -1)
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()


def _resolve_quantile_pair(quantiles: Sequence[float], alpha: float) -> tuple[int, int]:
    lo = [i for i, q in enumerate(quantiles) if abs(q - alpha / 2.0) <= 1e-6]
    hi = [i for i, q in enumerate(quantiles) if abs(q - (1.0 - alpha / 2.0)) <= 1e-6]
    if not lo or not hi:
        raise ValueError(f"Quantiles {list(quantiles)} missing pair for alpha={alpha}.")
    return lo[0], hi[0]


def make_four_way_splits(
    *,
    y: np.ndarray[Any, Any],
    z: np.ndarray[Any, Any],
    groups: np.ndarray[Any, Any] | None,
    split_ratios: Sequence[float],
    seed: int,
    thresholds: Sequence[float],
) -> dict[str, np.ndarray[Any, Any]]:
    """Build stratified 4-way splits (subject-disjoint when ``groups`` is provided)."""
    r_tr, r_va, r_ca, r_te = (float(v) for v in split_ratios)
    if abs((r_tr + r_va + r_ca + r_te) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {split_ratios}.")

    if groups is None:
        idx = np.arange(len(y))
        s1: Any = StratifiedShuffleSplit(n_splits=1, train_size=r_tr, random_state=seed)
        tr_idx, rem_idx = next(s1.split(idx, y))
        rem_y = y[rem_idx]
        s2: Any = StratifiedShuffleSplit(
            n_splits=1, train_size=r_va / (r_va + r_ca + r_te), random_state=seed + 1
        )
        va_rel, rem2_rel = next(s2.split(rem_idx, rem_y))
        va_idx = rem_idx[va_rel]
        rem2_idx = rem_idx[rem2_rel]
        s3: Any = StratifiedShuffleSplit(
            n_splits=1, train_size=r_ca / (r_ca + r_te), random_state=seed + 2
        )
        ca_rel, te_rel = next(s3.split(rem2_idx, y[rem2_idx]))
        return {
            "train": tr_idx,
            "validation": va_idx,
            "calibration": rem2_idx[ca_rel],
            "test": rem2_idx[te_rel],
        }

    # Stratified allocation over unique subjects preserves zero patient leakage.
    uniq_groups = np.unique(groups)
    subj_mean_z = np.asarray([float(z[groups == g].mean()) for g in uniq_groups])
    subj_bins = np.digitize(subj_mean_z, np.asarray(thresholds), right=False)
    rng = np.random.default_rng(seed)
    assign: dict[Any, str] = {}
    names = ("train", "validation", "calibration", "test")
    ratios = np.asarray([r_tr, r_va, r_ca, r_te], dtype=np.float64)

    for b in np.unique(subj_bins):
        members = uniq_groups[subj_bins == b].copy()
        rng.shuffle(members)
        n_b = len(members)
        counts = np.floor(ratios * n_b).astype(int)
        # Ensure rare strata still populate every split when >= 4 subjects exist.
        if n_b >= 4:
            for j in range(4):
                if counts[j] == 0:
                    counts[j] = 1
        while counts.sum() > n_b:
            counts[int(np.argmax(counts))] -= 1
        order = np.argsort(-(ratios * n_b - counts))
        rem = int(n_b - counts.sum())
        for k in range(rem):
            counts[int(order[k % 4])] += 1
        cursor = 0
        for name, cnt in zip(names, counts, strict=True):
            for g in members[cursor : cursor + int(cnt)]:
                assign[g] = name
            cursor += int(cnt)

    return {
        name: np.asarray([i for i, g in enumerate(groups) if assign[g] == name], dtype=np.int64)
        for name in names
    }


def _train_mlp_family(
    *,
    family: str,
    x_splits: dict[str, np.ndarray[Any, Any]],
    y_splits: dict[str, np.ndarray[Any, Any]],
    z_splits: dict[str, np.ndarray[Any, Any]],
    num_classes: int,
    quantiles: list[float],
    train_cfg: dict[str, Any],
    seed: int,
) -> tuple[dict[str, torch.Tensor], float, int]:
    _seed_everything(seed)
    hidden = [int(h) for h in train_cfg.get("hidden_dims", [128, 64])]
    dropout = float(train_cfg.get("dropout", 0.2))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    batch_size = int(train_cfg.get("batch_size", 128))
    max_epochs = int(train_cfg.get("max_epochs", 100))
    out_dim = num_classes if family == "cls" else len(quantiles)

    model = _TabularMLP(x_splits["train"].shape[1], hidden, out_dim, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ce_loss = nn.CrossEntropyLoss()
    q_tensor = torch.tensor(quantiles, dtype=torch.float32)

    tr_ds = TensorDataset(
        torch.tensor(x_splits["train"], dtype=torch.float32),
        torch.tensor(y_splits["train"], dtype=torch.long),
        torch.tensor(z_splits["train"], dtype=torch.float32),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    x_val = torch.tensor(x_splits["validation"], dtype=torch.float32)
    y_val = torch.tensor(y_splits["validation"], dtype=torch.long)
    z_val = torch.tensor(z_splits["validation"], dtype=torch.float32)

    best_val = math.inf
    best_ep = -1
    best_state: dict[str, torch.Tensor] | None = None
    for ep in range(max_epochs):
        model.train()
        for xb, yb, zb in tr_loader:
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = ce_loss(out, yb) if family == "cls" else _multi_quantile_pinball_loss(out, zb, q_tensor)
            cast(Any, loss).backward()
            cast(Any, opt).step()
        model.eval()
        with torch.no_grad():
            v_out = model(x_val)
            v_loss = float(
                (ce_loss(v_out, y_val) if family == "cls" else _multi_quantile_pinball_loss(v_out, z_val, q_tensor)).item()
            )
        if v_loss < best_val:
            best_val = v_loss
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.eval()
    preds: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name in ("validation", "calibration", "test"):
            preds[name] = model(torch.tensor(x_splits[name], dtype=torch.float32))
    return preds, best_val, best_ep


def _classwise_quantiles(
    scores: torch.Tensor, labels: torch.Tensor, num_classes: int, alpha: float
) -> torch.Tensor:
    q_hats = torch.empty(num_classes, dtype=scores.dtype)
    for k in range(num_classes):
        q_hats[k] = _exact_augmented_quantile(scores[labels == k], alpha)
    return q_hats


def _fragmented_mask(sets: torch.Tensor) -> torch.Tensor:
    counts = sets.sum(dim=1)
    idx = torch.arange(sets.shape[1]).unsqueeze(0)
    min_idx = torch.where(sets, idx, torch.full_like(idx, sets.shape[1])).min(dim=1).values
    max_idx = torch.where(sets, idx, torch.full_like(idx, -1)).max(dim=1).values
    span = torch.where(counts > 0, max_idx - min_idx + 1, torch.zeros_like(counts))
    return (counts > 0) & (span > counts)


def _slice_metrics(
    raw_sets: torch.Tensor,
    final_sets: torch.Tensor,
    hull_act: torch.Tensor,
    y_true: torch.Tensor,
    num_classes: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    cov = final_sets.gather(1, y_true.view(-1, 1)).squeeze(1)
    raw_sz = raw_sets.sum(dim=1).float()
    fin_sz = final_sets.sum(dim=1).float()
    frag = _fragmented_mask(final_sets).float()
    per_class: list[dict[str, Any]] = []
    covs: list[float] = []
    for k in range(num_classes):
        m = y_true == k
        nk = int(m.sum().item())
        if nk == 0:
            continue
        cnt = int(cov[m].sum().item())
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
                "mean_set_size": float(fin_sz[m].mean().item()),
            }
        )
    return (
        {
            "marginal_coverage": float(cov.float().mean().item()),
            "macro_class_coverage": float(np.mean(covs)),
            "worst_class_coverage": float(np.min(covs)),
            "mean_set_size": float(fin_sz.mean().item()),
            "full_set_rate": float((fin_sz == num_classes).float().mean().item()),
            "fragmented_set_rate": float(frag.mean().item()),
            "hull_activation_rate": float(hull_act.float().mean().item()),
            "hull_inflation": float((fin_sz - raw_sz).mean().item()),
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
        feats_list: list[np.ndarray[Any, Any]] = []
        for k in range(num_classes):
            ks = cal_scores[cal_y == k].numpy()
            if ks.size == 0:
                feats_list.append(np.full(4, 1.0, dtype=np.float64))
            else:
                feats_list.append(np.quantile(ks, [0.25, 0.5, 0.75, 0.9]))
        feats = np.asarray(feats_list, dtype=np.float64)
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
    b = lower.shape[0]
    k = len(thresholds) + 1
    q_vec = q_corr.view(1, 1).expand(b, k) if q_corr.ndim == 0 else q_corr.view(1, k).expand(b, k)
    lo_exp = lower.unsqueeze(1) - q_vec
    hi_exp = upper.unsqueeze(1) + q_vec
    nonempty = lo_exp <= hi_exp
    b_lo = torch.tensor([-math.inf, *thresholds], dtype=lower.dtype).view(1, -1)
    b_hi = torch.tensor([*thresholds, math.inf], dtype=lower.dtype).view(1, -1)
    return nonempty & (hi_exp >= b_lo) & (lo_exp < b_hi)


def _write_readme(
    output_root: Path,
    summary_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    highlight_alpha: float,
    evaluated_datasets: list[str],
    dataset_notes: dict[str, str],
) -> None:
    sub = [r for r in summary_rows if abs(float(r["alpha"]) - highlight_alpha) < 1e-6]
    lines = [
        "| Dataset | Family | Method | Marginal (%) | Macro (%) | Worst-Class (%) | Mean Size | Hull (%) | Infl. | q_inf |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(sub, key=lambda x: (str(x["dataset"]), str(x["family"]), str(x["method"]))):
        lines.append(
            "| {ds} | {fam} | {m} | {marg:.1f}±{mstd:.1f} | {mac:.1f}±{macstd:.1f} | "
            "{w:.1f}±{wstd:.1f} | {sz:.2f}±{szstd:.2f} | {hl:.1f} | {infl:.3f} | {qi:.2f} |".format(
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
                hl=100.0 * float(r["hull_activation_rate_mean"]),
                infl=float(r["hull_inflation_mean"]),
                qi=float(r["q_inf_count_mean"]),
            )
        )
    diag_lines = ["| Dataset | Family | Metric | Value |", "| --- | --- | --- | ---: |"]
    for d in diag_rows:
        diag_lines.append(f"| {d['dataset']} | {d['family']} | {d['metric']} | {d['value']:.4f} |")

    ds_summary = ", ".join(
        f"`{name}` ({dataset_notes[name]})" if name in dataset_notes else f"`{name}`"
        for name in evaluated_datasets
    )
    content = "\n".join(
        [
            "# Step 3 Tabular Ordinal Summary (`journal_v1/step3_tabular`)",
            "",
            f"- **Status**: Completed ({datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')})",
            f"- **Datasets**: {ds_summary}",
            "- **Backbone**: PyTorch MLP (`128 -> 64`, ReLU, dropout `0.2`), train-only `StandardScaler`, both `cls` (CE) and `mqr` (8-quantile pinball)",
            "",
            "## Diagnostics (5-seed mean)",
            "",
            *diag_lines,
            "",
            f"## Conformal Summary at `alpha = {highlight_alpha:.2f}`",
            "",
            *lines,
            "",
        ]
    )
    (output_root / "README.md").write_text(content, encoding="utf-8")


def run_tabular_suite(
    cfg: dict[str, Any],
    output_root: Path,
    selected_datasets: list[str] | None = None,
) -> None:
    """Train and evaluate all 17 conformal methods across configured tabular datasets."""
    start = time.perf_counter()
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = cast(dict[str, Any], cfg["evaluate"])
    train_cfg = cast(dict[str, Any], cfg["train"])
    seeds = [int(s) for s in cfg["seeds"]]
    alphas = [float(a) for a in cfg["alphas"]]
    quantiles = [float(q) for q in cfg["quantiles"]]
    cls_methods = cast(dict[str, dict[str, Any]], eval_cfg["cls_methods"])
    qr_methods = cast(dict[str, dict[str, Any]], eval_cfg["qr_methods"])

    run_rows: list[dict[str, Any]] = []
    per_class_acc: dict[tuple[str, str, str, float, int], list[dict[str, Any]]] = defaultdict(list)
    diag_rows: list[dict[str, Any]] = []

    datasets_cfg = cast(dict[str, dict[str, Any]], cfg["datasets"])
    items = (
        [(k, datasets_cfg[k]) for k in selected_datasets]
        if selected_datasets is not None
        else list(datasets_cfg.items())
    )
    for ds_name, ds_cfg in items:
        df = pd.read_csv(Path(str(ds_cfg["csv_path"])))  # pyright: ignore[reportUnknownMemberType]
        target_col = str(ds_cfg["target_col"])
        group_col_raw = ds_cfg.get("group_col")
        group_col = None if group_col_raw in (None, "", "null", "None") else str(group_col_raw)
        drop_cols = {target_col, *(str(c) for c in ds_cfg.get("drop_cols", []))}
        feat_cols = [c for c in df.columns if c not in drop_cols]
        thresholds = [float(t) for t in ds_cfg["thresholds"]]
        num_classes = int(ds_cfg["num_classes"])
        split_ratios = [float(r) for r in ds_cfg["split_ratios"]]

        x_all = np.asarray(cast(Any, df[feat_cols]).to_numpy(), dtype=np.float32)
        z_all = np.asarray(cast(Any, df[target_col]).to_numpy(), dtype=np.float32)
        y_all = np.digitize(z_all, np.asarray(thresholds, dtype=np.float32), right=False).astype(np.int64)
        groups = np.asarray(cast(Any, df[group_col]).to_numpy()) if group_col is not None else None

        accs: list[float] = []
        nlls: list[float] = []
        cls_vloss: list[float] = []
        mqr_vloss: list[float] = []
        raw_widths: dict[float, list[float]] = defaultdict(list)

        for seed in seeds:
            split_idx = make_four_way_splits(
                y=y_all, z=z_all, groups=groups, split_ratios=split_ratios, seed=seed, thresholds=thresholds
            )
            scaler: Any = StandardScaler()
            scaler.fit(x_all[split_idx["train"]])
            x_splits = {k: np.asarray(scaler.transform(x_all[idx]), dtype=np.float32) for k, idx in split_idx.items()}
            y_splits = {k: y_all[idx] for k, idx in split_idx.items()}
            z_splits = {k: z_all[idx] for k, idx in split_idx.items()}

            cls_preds, c_vl, _c_ep = _train_mlp_family(
                family="cls", x_splits=x_splits, y_splits=y_splits, z_splits=z_splits,
                num_classes=num_classes, quantiles=quantiles, train_cfg=train_cfg, seed=seed,
            )
            mqr_preds, q_vl, _q_ep = _train_mlp_family(
                family="mqr", x_splits=x_splits, y_splits=y_splits, z_splits=z_splits,
                num_classes=num_classes, quantiles=quantiles, train_cfg=train_cfg, seed=seed,
            )
            cls_vloss.append(c_vl)
            mqr_vloss.append(q_vl)

            val_probs = torch.softmax(cls_preds["validation"], dim=1)
            val_y = torch.tensor(y_splits["validation"], dtype=torch.long)
            cal_probs = torch.softmax(cls_preds["calibration"], dim=1)
            cal_y = torch.tensor(y_splits["calibration"], dtype=torch.long)
            test_logits = cls_preds["test"]
            test_probs = torch.softmax(test_logits, dim=1)
            test_y = torch.tensor(y_splits["test"], dtype=torch.long)
            cal_z = torch.tensor(z_splits["calibration"], dtype=torch.float32)

            accs.append(float((test_logits.argmax(dim=1) == test_y).float().mean().item()))
            nlls.append(float(nn.CrossEntropyLoss()(test_logits, test_y).item()))

            for alpha in alphas:
                for m_name, m_spec in cls_methods.items():
                    raw_s, final_s, hull_a, q_inf = _run_cls_method(
                        method_spec=m_spec, eval_cfg=eval_cfg, val_probs=val_probs, val_y=val_y,
                        cal_probs=cal_probs, cal_y=cal_y, test_probs=test_probs,
                        num_classes=num_classes, alpha=alpha, seed=seed,
                    )
                    agg, pc = _slice_metrics(raw_s, final_s, hull_a, test_y, num_classes)
                    run_rows.append(
                        {"dataset": ds_name, "family": "cls", "method": m_name, "alpha": alpha, "seed": seed, **agg, "q_inf_count": q_inf}
                    )
                    for item in pc:
                        per_class_acc[(ds_name, "cls", m_name, alpha, int(item["class_id"]))].append(item)

                lo_i, hi_i = _resolve_quantile_pair(quantiles, alpha)
                c_lo = torch.minimum(mqr_preds["calibration"][:, lo_i], mqr_preds["calibration"][:, hi_i])
                c_hi = torch.maximum(mqr_preds["calibration"][:, lo_i], mqr_preds["calibration"][:, hi_i])
                t_lo = torch.minimum(mqr_preds["test"][:, lo_i], mqr_preds["test"][:, hi_i])
                t_hi = torch.maximum(mqr_preds["test"][:, lo_i], mqr_preds["test"][:, hi_i])
                raw_widths[alpha].append(float((t_hi - t_lo).mean().item()))
                cal_scores = torch.maximum(c_lo - cal_z, cal_z - c_hi)

                for m_name, m_spec in qr_methods.items():
                    if bool(m_spec.get("class_wise", True)):
                        q_corr = _classwise_quantiles(cal_scores, cal_y, num_classes, alpha)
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
                    agg, pc = _slice_metrics(post["raw"], post["final"], post["hull_activated"], test_y, num_classes)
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
        logger.info(f"Finished tabular dataset {ds_name} (acc={np.mean(accs):.4f}, mqr_val={np.mean(mqr_vloss):.4f})")

    _write_csv(summary_dir / "step3_run_results.csv", run_rows)
    _write_csv(summary_dir / "step3_diagnostics.csv", diag_rows)
    grouped: dict[tuple[str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(str(row["dataset"]), str(row["family"]), str(row["method"]), float(row["alpha"]))].append(row)
    metric_cols = [
        "marginal_coverage", "macro_class_coverage", "worst_class_coverage",
        "mean_set_size", "full_set_rate", "fragmented_set_rate",
        "hull_activation_rate", "hull_inflation", "q_inf_count",
    ]
    summary_rows: list[dict[str, Any]] = []
    for (ds_name, fam, m_name, alpha), grp in sorted(grouped.items()):
        s_row: dict[str, Any] = {"dataset": ds_name, "family": fam, "method": m_name, "alpha": alpha, "n_runs": len(grp)}
        for col in metric_cols:
            m_val, s_val = _mean_std([float(r[col]) for r in grp])
            s_row[f"{col}_mean"] = m_val
            s_row[f"{col}_std"] = s_val
        summary_rows.append(s_row)
    _write_csv(summary_dir / "step3_summary.csv", summary_rows)

    pc_rows: list[dict[str, Any]] = []
    for (ds_name, fam, m_name, alpha, cid), grp in sorted(per_class_acc.items()):
        cov_m, cov_s = _mean_std([float(r["coverage"]) for r in grp])
        size_m, size_s = _mean_std([float(r["mean_set_size"]) for r in grp])
        cnt = round(float(np.mean([float(r["count"]) for r in grp])))
        ci_lo, ci_hi = wilson_confidence_interval(round(cov_m * cnt), cnt)
        pc_rows.append(
            {
                "dataset": ds_name, "family": fam, "method": m_name, "alpha": alpha,
                "class_id": cid, "mean_test_count": cnt, "coverage_mean": cov_m, "coverage_std": cov_s,
                "wilson_ci95_low": ci_lo, "wilson_ci95_high": ci_hi,
                "mean_set_size_mean": size_m, "mean_set_size_std": size_s,
            }
        )
    _write_csv(summary_dir / "step3_per_class_ci.csv", pc_rows)

    (summary_dir / "step3_provenance.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(UTC).isoformat(),
                "config_sha256": str(cfg["config_sha256"]),
                "seeds": seeds,
                "alphas": alphas,
                "wall_seconds": time.perf_counter() - start,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if bool(eval_cfg.get("update_readme", True)):
        evaluated_names = [name for name, _ in items]
        notes_map = {
            name: str(ds_c["notes"])
            for name, ds_c in items
            if ds_c.get("notes") is not None
        }
        _write_readme(
            output_root,
            summary_rows,
            diag_rows,
            float(eval_cfg.get("readme_highlight_alpha", 0.10)),
            evaluated_names,
            notes_map,
        )
    logger.info(f"Step 3 tabular suite completed in {time.perf_counter() - start:.1f}s -> {summary_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 3 tabular ordinal benchmark suite")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_step3_config(Path(args.config))
    output_root = Path(args.output_root or os.environ.get("STEP3_OUTPUT_ROOT") or cfg["output_root"])
    selected = [str(d) for d in args.datasets] if args.datasets is not None else None
    run_tabular_suite(cfg, output_root, selected_datasets=selected)


if __name__ == "__main__":
    main()
