"""Track 4 zero-training sensitivity analysis and integrated paper figures/tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

from ordinal_cqr.explainability import apply_ordinal_postprocessing
from ordinal_cqr.explainability.poshoc_uc import (
    _aps_scores,  # pyright: ignore[reportPrivateUsage]
    _exact_augmented_quantile,  # pyright: ignore[reportPrivateUsage]
    oaps_entry_scores,
    randomized_aps_prediction_sets,
)


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _config_sha256(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def load_step4_config(config_path: Path) -> dict[str, Any]:
    """Load and resolve Track 4 analysis configuration with SHA-256 hash."""
    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )
    section = dict(cast(dict[str, Any], raw.get("step4", raw)))
    section["config_sha256"] = _config_sha256(section)
    return section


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


def _eval_sets(
    final_sets: torch.Tensor, y_true: torch.Tensor, num_classes: int
) -> tuple[float, float, float]:
    cov = final_sets.gather(1, y_true.view(-1, 1)).squeeze(1).float()
    marg = float(cov.mean().item())
    sizes = float(final_sets.sum(dim=1).float().mean().item())
    cls_covs = [float(cov[y_true == k].mean().item()) for k in range(num_classes) if bool((y_true == k).any())]
    worst = float(np.min(cls_covs)) if cls_covs else float("nan")
    return marg, worst, sizes


def _classwise_q(scores: torch.Tensor, labels: torch.Tensor, num_classes: int, alpha: float) -> torch.Tensor:
    q = torch.empty(num_classes, dtype=scores.dtype)
    for k in range(num_classes):
        q[k] = _exact_augmented_quantile(scores[labels == k], alpha)
    return q


def _load_cached_pair(
    journal_root: Path, dataset: str, seed: int, qr_pair: tuple[int, int]
) -> dict[str, Any]:
    if dataset in {"retinamnist", "utkface"}:
        cls_p = journal_root / "step1a" / "cache" / f"{dataset}_seed{seed}_logits.pt"
        qr_p = journal_root / "step1b" / "cache" / f"{dataset}_seed{seed}_quantiles.pt"
        c_d = cast(dict[str, Any], cast(Any, torch).load(cls_p, map_location="cpu", weights_only=False))
        q_d = cast(dict[str, Any], cast(Any, torch).load(qr_p, map_location="cpu", weights_only=False))
        cal_q = cast(torch.Tensor, q_d["cal_quantiles"]).float()
        test_q = cast(torch.Tensor, q_d["test_quantiles"]).float()
        return {
            "num_classes": int(c_d["num_classes"]),
            "cal_probs": torch.softmax(cast(torch.Tensor, c_d["cal_logits"]).float(), dim=1),
            "cal_y": cast(torch.Tensor, c_d["cal_y"]).long(),
            "test_probs": torch.softmax(cast(torch.Tensor, c_d["test_logits"]).float(), dim=1),
            "test_y": cast(torch.Tensor, c_d["test_y"]).long(),
            "cal_lo": torch.minimum(cal_q[:, qr_pair[0]], cal_q[:, qr_pair[1]]),
            "cal_hi": torch.maximum(cal_q[:, qr_pair[0]], cal_q[:, qr_pair[1]]),
            "cal_z": cast(torch.Tensor, q_d["cal_z"]).float(),
            "cal_qy": cast(torch.Tensor, q_d["cal_y"]).long(),
            "test_lo": torch.minimum(test_q[:, qr_pair[0]], test_q[:, qr_pair[1]]),
            "test_hi": torch.maximum(test_q[:, qr_pair[0]], test_q[:, qr_pair[1]]),
            "test_z": cast(torch.Tensor, q_d["test_z"]).float(),
            "test_qy": cast(torch.Tensor, q_d["test_y"]).long(),
        }
    cls_p = journal_root / "solar_temporal" / "cache" / f"cls_seed{seed}.pt"
    qr_p = journal_root / "solar_temporal" / "cache" / f"qr_seed{seed}.pt"
    c_d = cast(dict[str, Any], cast(Any, torch).load(cls_p, map_location="cpu", weights_only=False))
    q_d = cast(dict[str, Any], cast(Any, torch).load(qr_p, map_location="cpu", weights_only=False))
    cal_q = cast(torch.Tensor, q_d["cal_outputs"]).float()
    test_q = cast(torch.Tensor, q_d["test_outputs"]).float()
    return {
        "num_classes": int(c_d["num_classes"]),
        "cal_probs": torch.softmax(cast(torch.Tensor, c_d["cal_outputs"]).float(), dim=1),
        "cal_y": cast(torch.Tensor, c_d["cal_y"]).long(),
        "test_probs": torch.softmax(cast(torch.Tensor, c_d["test_outputs"]).float(), dim=1),
        "test_y": cast(torch.Tensor, c_d["test_y"]).long(),
        "cal_lo": torch.minimum(cal_q[:, qr_pair[0]], cal_q[:, qr_pair[1]]),
        "cal_hi": torch.maximum(cal_q[:, qr_pair[0]], cal_q[:, qr_pair[1]]),
        "cal_z": cast(torch.Tensor, q_d["cal_z"]).float(),
        "cal_qy": cast(torch.Tensor, q_d["cal_y"]).long(),
        "test_lo": torch.minimum(test_q[:, qr_pair[0]], test_q[:, qr_pair[1]]),
        "test_hi": torch.maximum(test_q[:, qr_pair[0]], test_q[:, qr_pair[1]]),
        "test_z": cast(torch.Tensor, q_d["test_z"]).float(),
        "test_qy": cast(torch.Tensor, q_d["test_y"]).long(),
    }


def _subsample_per_class(labels: torch.Tensor, num_classes: int, n_k: int, rng: np.random.Generator) -> torch.Tensor:
    chosen: list[int] = []
    for k in range(num_classes):
        idx = np.where(labels.numpy() == k)[0]
        if idx.size == 0:
            continue
        take = min(n_k, int(idx.size))
        pick = rng.choice(idx, size=take, replace=False)
        chosen.extend(int(i) for i in pick)
    return torch.tensor(chosen, dtype=torch.long)


def _evaluate_four_mondrian(
    *,
    cal_probs: torch.Tensor,
    cal_y: torch.Tensor,
    test_probs: torch.Tensor,
    test_y: torch.Tensor,
    cal_lo: torch.Tensor,
    cal_hi: torch.Tensor,
    cal_z: torch.Tensor,
    cal_qy: torch.Tensor,
    test_lo: torch.Tensor,
    test_hi: torch.Tensor,
    test_qy: torch.Tensor,
    thresholds: Sequence[float],
    num_classes: int,
    alpha: float,
    gen: torch.Generator,
) -> list[tuple[str, float, float, float, float]]:
    out: list[tuple[str, float, float, float, float]] = []
    lac_scores = 1.0 - cal_probs.gather(1, cal_y.view(-1, 1)).squeeze(1)
    q_lac = _classwise_q(lac_scores, cal_y, num_classes, alpha)
    p_lac = apply_ordinal_postprocessing(test_probs >= (1.0 - q_lac.view(1, -1)), apply_empty_fallback=False, apply_ordinal_hull=True)
    m, w, sz = _eval_sets(p_lac["final"], test_y, num_classes)
    out.append(("m_lac_hull", m, w, sz, float(torch.isinf(q_lac).float().mean().item())))

    o_scores = oaps_entry_scores(cal_probs).gather(1, cal_y.view(-1, 1)).squeeze(1)
    q_oaps = _classwise_q(o_scores, cal_y, num_classes, alpha)
    p_oaps = apply_ordinal_postprocessing(oaps_entry_scores(test_probs) <= q_oaps.view(1, -1), apply_empty_fallback=False, apply_ordinal_hull=True)
    m, w, sz = _eval_sets(p_oaps["final"], test_y, num_classes)
    out.append(("m_oaps_hull", m, w, sz, float(torch.isinf(q_oaps).float().mean().item())))

    u_c = torch.rand(cal_probs.shape[0], generator=gen)
    u_t = torch.rand(test_probs.shape[0], generator=gen)
    a_scores = _aps_scores(cal_probs, u=u_c).gather(1, cal_y.view(-1, 1)).squeeze(1)
    q_aps = _classwise_q(a_scores, cal_y, num_classes, alpha)
    raw_aps = torch.stack(
        [randomized_aps_prediction_sets(test_probs, q_aps[k], u=u_t, randomized=True, disallow_zero_sets=False)[:, k] for k in range(num_classes)],
        dim=1,
    )
    p_aps = apply_ordinal_postprocessing(raw_aps, apply_empty_fallback=False, apply_ordinal_hull=True)
    m, w, sz = _eval_sets(p_aps["final"], test_y, num_classes)
    out.append(("m_aps_hull", m, w, sz, float(torch.isinf(q_aps).float().mean().item())))

    qr_scores = torch.maximum(cal_lo - cal_z, cal_z - cal_hi)
    q_qr = _classwise_q(qr_scores, cal_qy, num_classes, alpha)
    raw_qr = _ocqr_raw_sets(test_lo, test_hi, q_qr, thresholds)
    p_qr = apply_ordinal_postprocessing(raw_qr, apply_empty_fallback=True, apply_ordinal_hull=True)
    m, w, sz = _eval_sets(p_qr["final"], test_qy, num_classes)
    out.append(("ocqr", m, w, sz, float(torch.isinf(q_qr).float().mean().item())))
    return out


def run_nk_sensitivity(cfg: dict[str, Any], journal_root: Path) -> list[dict[str, Any]]:
    """Measure finite-sample q_k = +inf rate, worst-class coverage, and set size vs N_k."""
    nk_cfg = cast(dict[str, Any], cfg["nk_sensitivity"])
    alpha = float(nk_cfg["alpha"])
    nk_vals = [int(v) for v in nk_cfg["n_k_values"]]
    n_draws = int(nk_cfg["n_draws"])
    seeds = [int(s) for s in cfg["seeds"]]
    rng = np.random.default_rng(int(nk_cfg["rng_seed"]))
    gen = torch.Generator().manual_seed(int(nk_cfg["rng_seed"]))
    acc: dict[tuple[str, int, str], list[tuple[float, float, float, float]]] = defaultdict(list)

    for ds in cast(list[str], nk_cfg["datasets"]):
        thresholds = [float(t) for t in cast(dict[str, list[float]], cfg["thresholds"])[ds]]
        pair_raw = cast(dict[str, list[int]], cfg["qr_indices"])[ds]
        qr_pair = (int(pair_raw[0]), int(pair_raw[1]))
        for seed in seeds:
            d = _load_cached_pair(journal_root, ds, seed, qr_pair)
            for nk in nk_vals:
                for _ in range(n_draws):
                    idx_c = _subsample_per_class(d["cal_y"], d["num_classes"], nk, rng)
                    idx_q = _subsample_per_class(d["cal_qy"], d["num_classes"], nk, rng)
                    res = _evaluate_four_mondrian(
                        cal_probs=d["cal_probs"][idx_c],
                        cal_y=d["cal_y"][idx_c],
                        test_probs=d["test_probs"],
                        test_y=d["test_y"],
                        cal_lo=d["cal_lo"][idx_q],
                        cal_hi=d["cal_hi"][idx_q],
                        cal_z=d["cal_z"][idx_q],
                        cal_qy=d["cal_qy"][idx_q],
                        test_lo=d["test_lo"],
                        test_hi=d["test_hi"],
                        test_qy=d["test_qy"],
                        thresholds=thresholds,
                        num_classes=d["num_classes"],
                        alpha=alpha,
                        gen=gen,
                    )
                    for method, m, w, sz, qi_rate in res:
                        acc[(ds, nk, method)].append((m, w, sz, qi_rate))

    rows: list[dict[str, Any]] = []
    for (ds, nk, method), vals in sorted(acc.items()):
        m_m, m_s = _mean_std([v[0] for v in vals])
        w_m, w_s = _mean_std([v[1] for v in vals])
        sz_m, sz_s = _mean_std([v[2] for v in vals])
        qi_m, _ = _mean_std([v[3] for v in vals])
        rows.append(
            {
                "dataset": ds,
                "n_k": nk,
                "method": method,
                "alpha": alpha,
                "n_trials": len(vals),
                "marginal_coverage_mean": m_m,
                "marginal_coverage_std": m_s,
                "worst_class_coverage_mean": w_m,
                "worst_class_coverage_std": w_s,
                "mean_set_size_mean": sz_m,
                "mean_set_size_std": sz_s,
                "q_inf_rate_mean": qi_m,
            }
        )
    return rows


def _stratified_half_split(labels: torch.Tensor, num_classes: int, cal_frac: float, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    cal_idx: list[int] = []
    test_idx: list[int] = []
    arr = labels.numpy()
    for k in range(num_classes):
        idx = np.where(arr == k)[0].copy()
        rng.shuffle(idx)
        cut = max(1, round(idx.size * cal_frac)) if idx.size >= 2 else int(idx.size)
        cal_idx.extend(int(i) for i in idx[:cut])
        test_idx.extend(int(i) for i in idx[cut:])
    return torch.tensor(cal_idx, dtype=torch.long), torch.tensor(test_idx, dtype=torch.long)


def run_multi_split(cfg: dict[str, Any], journal_root: Path) -> list[dict[str, Any]]:
    """Measure cal/test re-split variability alongside seed variability."""
    ms_cfg = cast(dict[str, Any], cfg["multi_split"])
    alpha = float(ms_cfg["alpha"])
    n_splits = int(ms_cfg["n_splits"])
    cal_frac = float(ms_cfg["cal_fraction"])
    seeds = [int(s) for s in cfg["seeds"]]
    rng = np.random.default_rng(int(ms_cfg["rng_seed"]))
    gen = torch.Generator().manual_seed(int(ms_cfg["rng_seed"]))
    acc: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)

    for ds in cast(list[str], ms_cfg["datasets"]):
        thresholds = [float(t) for t in cast(dict[str, list[float]], cfg["thresholds"])[ds]]
        pair_raw = cast(dict[str, list[int]], cfg["qr_indices"])[ds]
        qr_pair = (int(pair_raw[0]), int(pair_raw[1]))
        for seed in seeds:
            d = _load_cached_pair(journal_root, ds, seed, qr_pair)
            all_probs = torch.cat([d["cal_probs"], d["test_probs"]], dim=0)
            all_y = torch.cat([d["cal_y"], d["test_y"]], dim=0)
            all_lo = torch.cat([d["cal_lo"], d["test_lo"]], dim=0)
            all_hi = torch.cat([d["cal_hi"], d["test_hi"]], dim=0)
            all_z = torch.cat([d["cal_z"], d["test_z"]], dim=0)
            all_qy = torch.cat([d["cal_qy"], d["test_qy"]], dim=0)

            for _ in range(n_splits):
                ci, ti = _stratified_half_split(all_y, d["num_classes"], cal_frac, rng)
                qci, qti = _stratified_half_split(all_qy, d["num_classes"], cal_frac, rng)
                # Marginal LAC & Pooled OCQR
                lac_s = 1.0 - all_probs[ci].gather(1, all_y[ci].view(-1, 1)).squeeze(1)
                q_lac = _exact_augmented_quantile(lac_s, alpha)
                m, w, sz = _eval_sets(all_probs[ti] >= (1.0 - q_lac), all_y[ti], d["num_classes"])
                acc[(ds, "lac")].append((m, w, sz))

                qr_s = torch.maximum(all_lo[qci] - all_z[qci], all_z[qci] - all_hi[qci])
                q_p = _exact_augmented_quantile(qr_s, alpha)
                p_p = apply_ordinal_postprocessing(_ocqr_raw_sets(all_lo[qti], all_hi[qti], q_p, thresholds), apply_empty_fallback=True, apply_ordinal_hull=True)
                m, w, sz = _eval_sets(p_p["final"], all_qy[qti], d["num_classes"])
                acc[(ds, "ocqr_pooled")].append((m, w, sz))

                res = _evaluate_four_mondrian(
                    cal_probs=all_probs[ci], cal_y=all_y[ci],
                    test_probs=all_probs[ti], test_y=all_y[ti],
                    cal_lo=all_lo[qci], cal_hi=all_hi[qci], cal_z=all_z[qci], cal_qy=all_qy[qci],
                    test_lo=all_lo[qti], test_hi=all_hi[qti], test_qy=all_qy[qti],
                    thresholds=thresholds, num_classes=d["num_classes"], alpha=alpha, gen=gen,
                )
                for method, m, w, sz, _qi in res:
                    acc[(ds, method)].append((m, w, sz))

    rows: list[dict[str, Any]] = []
    for (ds, method), vals in sorted(acc.items()):
        m_m, m_s = _mean_std([v[0] for v in vals])
        w_m, w_s = _mean_std([v[1] for v in vals])
        sz_m, sz_s = _mean_std([v[2] for v in vals])
        rows.append(
            {
                "dataset": ds, "method": method, "alpha": alpha, "n_splits_total": len(vals),
                "marginal_coverage_mean": m_m, "marginal_coverage_std": m_s,
                "worst_class_coverage_mean": w_m, "worst_class_coverage_std": w_s,
                "mean_set_size_mean": sz_m, "mean_set_size_std": sz_s,
            }
        )
    return rows


def collect_integrated_rows(journal_root: Path) -> list[dict[str, Any]]:
    """Unify all completed journal_v1 summary CSVs under one consistent schema."""
    out: list[dict[str, Any]] = []

    def _add(csv_path: Path, tag_fn: Callable[[dict[str, str]], str | None]) -> None:
        if not csv_path.is_file():
            return
        for r in _read_csv(csv_path):
            tag = tag_fn(r)
            if tag is None:
                continue
            out.append(
                {
                    "benchmark": tag,
                    "method": r["method"],
                    "alpha": float(r["alpha"]),
                    "marginal_mean": float(r["marginal_coverage_mean"]),
                    "marginal_std": float(r["marginal_coverage_std"]),
                    "macro_mean": float(r["macro_class_coverage_mean"]),
                    "macro_std": float(r["macro_class_coverage_std"]),
                    "worst_mean": float(r["worst_class_coverage_mean"]),
                    "worst_std": float(r["worst_class_coverage_std"]),
                    "size_mean": float(r["mean_set_size_mean"]),
                    "size_std": float(r["mean_set_size_std"]),
                    "hull_rate_mean": float(r["hull_activation_rate_mean"]),
                    "hull_infl_mean": float(r["hull_inflation_mean"]),
                }
            )

    _add(journal_root / "step1a" / "summary" / "step1a_summary.csv", lambda r: f"{r['dataset']}_rand")
    _add(journal_root / "step1b" / "summary" / "step1b_summary.csv", lambda r: f"{r['dataset']}_rand")
    _add(journal_root / "step2_pretrained" / "summary" / "step2_summary.csv", lambda r: f"{r['dataset']}_pt")
    _add(
        journal_root / "solar_temporal" / "summary" / "solar_temporal_summary.csv",
        lambda r: "solar_flare" if r["slice"] == "overall" else None,
    )
    _add(journal_root / "step3_tabular" / "summary" / "step3_summary.csv", lambda r: r["dataset"])
    _add(journal_root / "step3_abalone" / "summary" / "step3_summary.csv", lambda r: r["dataset"])
    return out


def _write_markdown_and_latex_table(
    out_dir: Path,
    stem: str,
    title: str,
    headers: list[str],
    rows: list[list[str]],
) -> None:
    md_lines = [f"# {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        md_lines.append("| " + " | ".join(row) + " |")
    (out_dir / f"{stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def _esc(s: str) -> str:
        return s.replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$")

    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{_esc(title)}}}",
        "\\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        "\\toprule",
        " & ".join(_esc(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        tex_lines.append(" & ".join(_esc(c) for c in row) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (out_dir / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def generate_figures(
    *,
    output_root: Path,
    journal_root: Path,
    integrated: list[dict[str, Any]],
    nk_rows: list[dict[str, Any]],
) -> None:
    """Render publication-grade PDF and PNG figures for the Pattern Recognition manuscript."""
    import matplotlib  # pyright: ignore[reportMissingImports]

    cast(Any, matplotlib).use("Agg")
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

    plt_any: Any = plt

    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    methods_plot = ["lac", "m_lac_hull", "m_oaps_hull", "m_aps_hull", "ocqr", "ocqr_pooled"]
    colors = {
        "lac": "#6c757d",
        "m_lac_hull": "#1f77b4",
        "m_oaps_hull": "#2ca02c",
        "m_aps_hull": "#ff7f0e",
        "ocqr": "#d62728",
        "ocqr_pooled": "#9467bd",
    }
    labels = {
        "lac": "LAC",
        "m_lac_hull": "M-LAC+Hull",
        "m_oaps_hull": "M-OAPS+Hull",
        "m_aps_hull": "M-APS+Hull",
        "ocqr": "OCQR",
        "ocqr_pooled": "OCQR-Pooled",
    }

    # Multi-alpha Pareto curves (worst-class coverage vs mean set size).
    benches = [
        ("retinamnist_rand", "RetinaMNIST (Rand)"),
        ("utkface_rand", "UTKFace (Rand)"),
        ("utkface_pt", "UTKFace (Pretrained)"),
        ("california_housing", "California Housing"),
        ("abalone", "Abalone"),
    ]
    fig, axes = plt_any.subplots(1, len(benches), figsize=(18, 3.6), sharey=True)
    for ax, (bkey, btitle) in zip(list(axes), benches, strict=True):
        for m in methods_plot:
            pts = sorted(
                [r for r in integrated if r["benchmark"] == bkey and r["method"] == m],
                key=lambda x: x["alpha"],
            )
            if not pts:
                continue
            xs = [p["size_mean"] for p in pts]
            ys = [100.0 * p["worst_mean"] for p in pts]
            ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.5, color=colors[m], label=labels[m])
        ax.set_title(btitle, fontsize=10)
        ax.set_xlabel("Mean Set Size")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Worst-Class Coverage (%)")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_pareto_worst_vs_size.{ext}", dpi=300, bbox_inches="tight")
    plt_any.close(fig)

    # Solar Flare 2020-2024 temporal breakdown.
    solar_csv = journal_root / "solar_temporal" / "summary" / "solar_temporal_summary.csv"
    if solar_csv.is_file():
        s_rows = _read_csv(solar_csv)
        years = ["2020", "2021", "2022", "2023", "2024"]
        fig, (ax1, ax2) = plt_any.subplots(1, 2, figsize=(10.5, 4.0))
        for m in ["lac", "m_lac_hull", "m_oaps_hull", "m_aps_hull", "ocqr"]:
            pts = {r["slice"]: r for r in s_rows if r["method"] == m and abs(float(r["alpha"]) - 0.10) < 1e-6}
            ys_w = [100.0 * float(pts[y]["worst_class_coverage_mean"]) for y in years if y in pts]
            ys_s = [float(pts[y]["mean_set_size_mean"]) for y in years if y in pts]
            xs = [int(y) for y in years if y in pts]
            ax1.plot(xs, ys_w, marker="o", linewidth=2.0, color=colors[m], label=labels[m])
            ax2.plot(xs, ys_s, marker="o", linewidth=2.0, color=colors[m], label=labels[m])
        ax1.axhline(90.0, linestyle="--", color="black", linewidth=0.9, alpha=0.6)
        ax1.set_title("Solar Flare Worst-Class Coverage (α=0.10)")
        ax1.set_ylabel("Worst-Class Coverage (%)")
        ax1.set_xlabel("Year")
        ax1.set_xticks([2020, 2021, 2022, 2023, 2024])
        ax1.grid(alpha=0.3)
        ax2.set_title("Solar Flare Mean Set Size (α=0.10)")
        ax2.set_ylabel("Mean Set Size")
        ax2.set_xlabel("Year")
        ax2.set_xticks([2020, 2021, 2022, 2023, 2024])
        ax2.grid(alpha=0.3)
        ax2.legend(loc="best", fontsize=8, frameon=True)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig_solar_temporal.{ext}", dpi=300, bbox_inches="tight")
        plt_any.close(fig)

    # N_k sensitivity curves.
    nk_datasets = sorted({r["dataset"] for r in nk_rows})
    if nk_datasets:
        fig, raw_axes = plt_any.subplots(2, len(nk_datasets), figsize=(4.2 * len(nk_datasets), 6.2), sharex=True)
        axes_arr: Any = np.asarray(raw_axes).reshape(2, len(nk_datasets))
        for j, ds in enumerate(nk_datasets):
            for m in ("m_lac_hull", "m_oaps_hull", "m_aps_hull", "ocqr"):
                pts = sorted([r for r in nk_rows if r["dataset"] == ds and r["method"] == m], key=lambda x: x["n_k"])
                xs = [p["n_k"] for p in pts]
                axes_arr[0, j].plot(xs, [100.0 * p["q_inf_rate_mean"] for p in pts], marker="o", color=colors[m], label=labels[m])
                axes_arr[1, j].plot(xs, [100.0 * p["worst_class_coverage_mean"] for p in pts], marker="o", color=colors[m], label=labels[m])
            axes_arr[0, j].set_title(ds)
            axes_arr[0, j].set_xscale("log")
            axes_arr[0, j].grid(alpha=0.3)
            axes_arr[1, j].set_xscale("log")
            axes_arr[1, j].set_xlabel("Per-class Calibration Count (N_k)")
            axes_arr[1, j].axhline(90.0, linestyle="--", color="black", linewidth=0.9, alpha=0.6)
            axes_arr[1, j].grid(alpha=0.3)
        axes_arr[0, 0].set_ylabel("q_k = +∞ Rate (%)")
        axes_arr[1, 0].set_ylabel("Worst-Class Coverage (%)")
        axes_arr[1, -1].legend(loc="lower right", fontsize=8, frameon=True)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig_nk_sensitivity.{ext}", dpi=300, bbox_inches="tight")
        plt_any.close(fig)

    # Hull activation & inflation bar chart at alpha=0.10.
    hull_benches = [
        ("retinamnist_rand", "Retina\n(Rand)"),
        ("retinamnist_pt", "Retina\n(PT)"),
        ("solar_flare", "Solar\nFlare"),
        ("utkface_rand", "UTK\n(Rand)"),
        ("utkface_pt", "UTK\n(PT)"),
        ("california_housing", "Calif.\nHousing"),
        ("abalone", "Abalone"),
    ]
    hull_methods = ["m_lac_hull", "m_oaps_hull", "m_aps_hull", "ocqr"]
    x = np.arange(len(hull_benches))
    width = 0.2
    fig, (ax1, ax2) = plt_any.subplots(1, 2, figsize=(13, 4.0))
    for i, m in enumerate(hull_methods):
        rates: list[float] = []
        infls: list[float] = []
        for bkey, _ in hull_benches:
            hit = [r for r in integrated if r["benchmark"] == bkey and r["method"] == m and abs(r["alpha"] - 0.10) < 1e-6]
            rates.append(100.0 * float(hit[0]["hull_rate_mean"]) if hit else 0.0)
            infls.append(float(hit[0]["hull_infl_mean"]) if hit else 0.0)
        ax1.bar(x + (i - 1.5) * width, rates, width, color=colors[m], label=labels[m])
        ax2.bar(x + (i - 1.5) * width, infls, width, color=colors[m], label=labels[m])
    ax1.set_xticks(x)
    ax1.set_xticklabels([b[1] for b in hull_benches], fontsize=8.5)
    ax1.set_ylabel("Hull Activation Rate (%)")
    ax1.set_title("Ordinal Hull Activation (α=0.10)")
    ax1.grid(axis="y", alpha=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([b[1] for b in hull_benches], fontsize=8.5)
    ax2.set_ylabel("Mean Set-Size Inflation")
    ax2.set_title("Set-Size Inflation from Hull (α=0.10)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_hull_cost.{ext}", dpi=300, bbox_inches="tight")
    plt_any.close(fig)


def run_track4_analysis(cfg: dict[str, Any], *, skip_plots: bool = False) -> None:
    """Execute Track 4 sensitivity analysis and export consolidated tables/figures."""
    journal_root = Path(str(cfg["journal_root"]))
    output_root = Path(str(cfg["output_root"]))
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    alpha_hl = float(cfg.get("highlight_alpha", 0.10))

    nk_rows = run_nk_sensitivity(cfg, journal_root)
    ms_rows = run_multi_split(cfg, journal_root)
    integrated = collect_integrated_rows(journal_root)

    _write_csv(summary_dir / "nk_sensitivity.csv", nk_rows)
    _write_csv(summary_dir / "multi_split.csv", ms_rows)
    _write_csv(summary_dir / "integrated_all_benchmarks.csv", integrated)

    # Consolidated main table (alpha = 0.10).
    main_order = ["lac", "aps", "oaps", "m_lac_hull", "m_oaps_hull", "m_aps_hull", "ocqr", "ocqr_pooled"]
    bench_order = ["retinamnist_rand", "retinamnist_pt", "utkface_rand", "utkface_pt", "solar_flare", "california_housing", "abalone", "parkinsons_updrs"]
    main_table_rows: list[list[str]] = []
    for bk in bench_order:
        for m in main_order:
            hit = [r for r in integrated if r["benchmark"] == bk and r["method"] == m and abs(r["alpha"] - alpha_hl) < 1e-6]
            if not hit:
                continue
            r = hit[0]
            main_table_rows.append(
                [
                    bk,
                    m,
                    f"{100*r['marginal_mean']:.1f}±{100*r['marginal_std']:.1f}",
                    f"{100*r['macro_mean']:.1f}±{100*r['macro_std']:.1f}",
                    f"{100*r['worst_mean']:.1f}±{100*r['worst_std']:.1f}",
                    f"{r['size_mean']:.2f}±{r['size_std']:.2f}",
                    f"{100*r['hull_rate_mean']:.1f}",
                    f"{r['hull_infl_mean']:.3f}",
                ]
            )
    _write_markdown_and_latex_table(
        summary_dir,
        "table_main_alpha0.10",
        "Consolidated Cross-Benchmark Results (alpha = 0.10)",
        ["Benchmark", "Method", "Marg (%)", "Macro (%)", "Worst (%)", "Size", "Hull (%)", "Infl."],
        main_table_rows,
    )

    # OCQR 6-variant ablation table.
    abl_methods = ["ocqr", "ocqr_pooled", "ocqr_no_hull", "ocqr_no_fallback", "ocqr_raw", "ocqr_nonnegative"]
    abl_rows: list[list[str]] = []
    for bk in bench_order:
        for m in abl_methods:
            hit = [r for r in integrated if r["benchmark"] == bk and r["method"] == m and abs(r["alpha"] - alpha_hl) < 1e-6]
            if not hit:
                continue
            r = hit[0]
            abl_rows.append(
                [
                    bk, m,
                    f"{100*r['marginal_mean']:.1f}±{100*r['marginal_std']:.1f}",
                    f"{100*r['worst_mean']:.1f}±{100*r['worst_std']:.1f}",
                    f"{r['size_mean']:.2f}±{r['size_std']:.2f}",
                    f"{100*r['hull_rate_mean']:.1f}",
                ]
            )
    _write_markdown_and_latex_table(
        summary_dir,
        "table_ablation_ocqr",
        "OCQR Component Ablation (alpha = 0.10)",
        ["Benchmark", "Variant", "Marg (%)", "Worst (%)", "Size", "Hull (%)"],
        abl_rows,
    )

    # Multi-split table.
    ms_table_rows = [
        [
            r["dataset"], r["method"],
            f"{100*r['marginal_coverage_mean']:.1f}±{100*r['marginal_coverage_std']:.1f}",
            f"{100*r['worst_class_coverage_mean']:.1f}±{100*r['worst_class_coverage_std']:.1f}",
            f"{r['mean_set_size_mean']:.2f}±{r['mean_set_size_std']:.2f}",
        ]
        for r in ms_rows
    ]
    _write_markdown_and_latex_table(
        summary_dir,
        "table_multisplit",
        "Multi-Split Variability (alpha = 0.10, 25 stratified 50/50 re-splits per seed)",
        ["Dataset", "Method", "Marg (%)", "Worst (%)", "Size"],
        ms_table_rows,
    )

    # N_k table.
    nk_table_rows = [
        [
            r["dataset"], str(r["n_k"]), r["method"],
            f"{100*r['q_inf_rate_mean']:.1f}",
            f"{100*r['worst_class_coverage_mean']:.1f}±{100*r['worst_class_coverage_std']:.1f}",
            f"{r['mean_set_size_mean']:.2f}",
        ]
        for r in nk_rows
    ]
    _write_markdown_and_latex_table(
        summary_dir,
        "table_nk_sensitivity",
        "Calibration Support Sensitivity (alpha = 0.10)",
        ["Dataset", "N_k", "Method", "q_inf (%)", "Worst (%)", "Size"],
        nk_table_rows,
    )

    if not skip_plots:
        generate_figures(output_root=output_root, journal_root=journal_root, integrated=integrated, nk_rows=nk_rows)

    (summary_dir / "step4_provenance.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(UTC).isoformat(),
                "config_sha256": cfg.get("config_sha256"),
                "git_sha": _git_sha(),
                "journal_root": str(journal_root),
                "versions": {
                    "numpy": np.__version__,
                    "torch": torch.__version__,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    readme = "\n".join(
        [
            "# Track 4 Integrated Analysis Summary (`journal_v1/step4_analysis`)",
            "",
            f"- **Status**: Completed ({datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')})",
            "- **Caveat**: `solar_flare` multi-split pools chronological years (`2020-2024`) strictly as a variability reference; the primary temporal evaluation remains `solar_temporal`.",
            "",
            "## Tables (`summary/`)",
            "",
            "- `table_main_alpha0.10.{md,tex}`",
            "- `table_ablation_ocqr.{md,tex}`",
            "- `table_multisplit.{md,tex}`",
            "- `table_nk_sensitivity.{md,tex}`",
            "- `nk_sensitivity.csv`, `multi_split.csv`, `integrated_all_benchmarks.csv`",
            "",
            "## Figures (`figures/`)",
            "",
            "- `fig_pareto_worst_vs_size.{pdf,png}`",
            "- `fig_solar_temporal.{pdf,png}`",
            "- `fig_nk_sensitivity.{pdf,png}`",
            "- `fig_hull_cost.{pdf,png}`",
            "",
        ]
    )
    (output_root / "README.md").write_text(readme, encoding="utf-8")
    logger.info(f"Track 4 analysis artifacts written to {output_root}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track 4 sensitivity and paper artifacts")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_step4_config(Path(args.config))
    if args.output_root is not None:
        cfg["output_root"] = str(args.output_root)
    if os.environ.get("STEP4_OUTPUT_ROOT"):
        cfg["output_root"] = os.environ["STEP4_OUTPUT_ROOT"]
    run_track4_analysis(cfg, skip_plots=bool(args.skip_plots))


if __name__ == "__main__":
    main()
