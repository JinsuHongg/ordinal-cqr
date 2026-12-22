"""Shared JSONL prediction schema and metrics for conference experiments."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any, cast

_WILSON_Z_95 = 1.959963984540054


def wilson_confidence_interval(
    successes: int, total: int, z: float = _WILSON_Z_95
) -> tuple[float, float]:
    """Return the two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    ) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)

REQUIRED = {
    "sample_id",
    "Y_ord",
    "Z",
    "point_prediction",
    "prediction_set_raw",
    "prediction_set_final",
}


def _set(value: object, k: int, field: str) -> list[int]:
    """Validate and return a sorted, deduplicated ordinal prediction set."""
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) or item < 0 or item >= k
        for item in cast(list[object], value)
    ):
        raise ValueError(f"invalid {field}")
    int_items = cast(list[int], value)
    if int_items != sorted(int_items) or len(int_items) != len(set(int_items)):
        raise ValueError(f"invalid {field}")
    return int_items


def load_predictions(path: Path, k: int) -> list[dict[str, Any]]:
    """Load and validate JSONL prediction rows against the conference schema."""
    rows: list[dict[str, Any]] = []
    ids: set[str] = set()
    for line in path.read_text().splitlines():
        row = cast(dict[str, Any], json.loads(line))
        missing = REQUIRED - row.keys()
        if missing:
            raise ValueError(f"missing fields {missing}")
        sample_id = row["sample_id"]
        y_ord = row["Y_ord"]
        z_val = row["Z"]
        if (
            sample_id in ids
            or not isinstance(y_ord, int)
            or isinstance(y_ord, bool)
            or y_ord not in range(k)
            or not isinstance(z_val, (int, float))
            or isinstance(z_val, bool)
        ):
            raise ValueError("invalid sample id or target")
        ids.add(str(sample_id))
        row["prediction_set_raw"] = _set(row["prediction_set_raw"], k, "prediction_set_raw")
        row["prediction_set_final"] = _set(row["prediction_set_final"], k, "prediction_set_final")
        rows.append(row)
    return rows


def _components(s: list[int]) -> int:
    """Count disconnected contiguous segments in a sorted ordinal set."""
    return sum(i == 0 or s[i - 1] != v - 1 for i, v in enumerate(s))


def _max_disjoint_jump(s: list[int]) -> int:
    """Return the largest gap of omitted classes inside a sorted ordinal set."""
    return max((right - left - 1 for left, right in pairwise(s)), default=0)


def _coverage(rows: list[dict[str, Any]], sets: list[list[int]]) -> float:
    """Compute empirical coverage across prediction sets."""
    return sum(int(row["Y_ord"]) in pred_set for row, pred_set in zip(rows, sets)) / len(rows)


def _summarize_sets(sets: list[list[int]], k: int) -> dict[str, float]:
    """Compute aggregate efficiency and structural contiguity metrics."""
    sizes = [len(s) for s in sets]
    comps = [_components(s) for s in sets]
    jumps = [_max_disjoint_jump(s) for s in sets]
    return {
        "mean_set_size": sum(sizes) / len(sizes),
        "median_set_size": float(median(sizes)),
        "mean_ordinal_span": sum((s[-1] - s[0] + 1) if s else 0 for s in sets) / len(sizes),
        "singleton_rate": sum(x == 1 for x in sizes) / len(sizes),
        "full_set_rate": sum(x == k for x in sizes) / len(sizes),
        "contiguous_set_rate": sum(x == 1 for x in comps) / len(sizes),
        "fragmented_set_rate": sum(x > 1 for x in comps) / len(sizes),
        "mean_connected_components": sum(comps) / len(comps),
        "avg_sfs": sum(comps) / len(comps),
        "avg_mdj": sum(jumps) / len(jumps),
    }


def evaluate(rows: list[dict[str, Any]], k: int, alpha: float, ocqr: bool = False) -> dict[str, Any]:
    """Compute aggregate and per-class evaluation metrics from prediction rows."""
    if not rows:
        raise ValueError("empty predictions")
    target = 1.0 - alpha
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_class[int(row["Y_ord"])].append(row)

    final: list[list[int]] = [cast(list[int], row["prediction_set_final"]) for row in rows]
    raw: list[list[int]] = [cast(list[int], row["prediction_set_raw"]) for row in rows]

    per_class_cov = {
        str(c): sum(int(r["Y_ord"]) in cast(list[int], r["prediction_set_final"]) for r in rs) / len(rs)
        for c, rs in by_class.items()
    }
    counts = {str(c): len(rs) for c, rs in by_class.items()}
    gaps = {c: v - target for c, v in per_class_cov.items()}

    aggregate: dict[str, float] = {
        "marginal_coverage": _coverage(rows, final),
        **_summarize_sets(final, k),
        "ccr": sum(int(r["Y_ord"]) in s and _components(s) == 1 for r, s in zip(rows, final)) / len(rows),
        "macro_class_coverage": sum(per_class_cov.values()) / len(per_class_cov),
        "worst_class_coverage": min(per_class_cov.values()),
        "worst_undercoverage": min(gaps.values()),
        "mean_absolute_class_coverage_deviation": sum(abs(v) for v in gaps.values()) / len(gaps),
        "classes_below_target": float(sum(v < 0 for v in gaps.values())),
        "classes_more_than_002_below_target": float(sum(v < -0.02 for v in gaps.values())),
    }
    per_class: list[dict[str, Any]] = []
    for c in sorted(per_class_cov, key=int):
        class_rows = by_class[int(c)]
        class_hits = sum(
            int(r["Y_ord"]) in cast(list[int], r["prediction_set_final"])
            for r in class_rows
        )
        ci_low, ci_high = wilson_confidence_interval(class_hits, counts[c])
        per_class.append(
            {
                "class_id": int(c),
                "count": counts[c],
                "coverage": per_class_cov[c],
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "coverage_gap": gaps[c],
                "mean_set_size": sum(
                    len(cast(list[int], r["prediction_set_final"])) for r in class_rows
                )
                / counts[c],
            }
        )
    size_counts = {str(s): 0 for s in range(k + 1)}
    for pred_set in final:
        size_counts[str(len(pred_set))] += 1
    size_rates = {
        size: count / len(final) for size, count in size_counts.items()
    }
    out: dict[str, Any] = {
        "aggregate": aggregate,
        "per_class": per_class,
        "set_size_distribution": {
            "counts": size_counts,
            "rates": size_rates,
        },
    }

    if ocqr:
        fallback = [
            list(range(k)) if bool(r.get("fallback_activated", not s)) else s
            for r, s in zip(rows, raw)
        ]
        aggregate.update(
            {
                "raw_marginal_coverage": _coverage(rows, raw),
                "final_marginal_coverage": _coverage(rows, final),
                "raw_mean_set_size": sum(map(len, raw)) / len(rows),
                "final_mean_set_size": sum(map(len, final)) / len(rows),
                "raw_empty_rate": sum(not s for s in raw) / len(rows),
                "fragmented_raw_set_rate": sum(_components(s) > 1 for s in raw) / len(rows),
                "fallback_activation_rate": sum(bool(r.get("fallback_activated", not s)) for r, s in zip(rows, raw))
                / len(rows),
                "hull_activation_rate": sum(
                    bool(r.get("hull_activated", len(f) != len(b))) for r, f, b in zip(rows, final, fallback)
                )
                / len(rows),
                "fallback_inflation": sum(len(f) - len(s) for f, s in zip(fallback, raw)) / len(rows),
                "hull_inflation": sum(len(f) - len(b) for f, b in zip(final, fallback)) / len(rows),
                "total_inflation": sum(len(f) - len(s) for f, s in zip(final, raw)) / len(rows),
            }
        )
    return out
