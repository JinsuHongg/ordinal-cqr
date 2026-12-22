from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from ordinal_cqr.experiments.prediction_artifacts import (
    evaluate,
    wilson_confidence_interval,
)
from ordinal_cqr.explainability import (
    ClsCPWrapper,
    ClusteredConformalWrapper,
    MondrianOrdinalAPSWrapper,
    RAPSWrapper,
    apply_ordinal_postprocessing,
    randomized_aps_prediction_sets,
    raps_prediction_sets,
    raps_scores,
)

STEP1A_PATH = (
    Path(__file__).parents[1] / "scripts/experiments/step1a_eval.py"
)
SPEC = importlib.util.spec_from_file_location("step1a_eval", STEP1A_PATH)
assert SPEC and SPEC.loader
STEP1A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STEP1A)


class _LogitTable(nn.Module):
    logits: torch.Tensor

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.register_buffer("logits", logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits[x.long()]


def test_apply_ordinal_postprocessing_tracks_fallback_and_hull() -> None:
    raw = torch.tensor(
        [
            [True, False, True, False],
            [False, False, False, False],
            [False, True, True, False],
        ]
    )
    out = apply_ordinal_postprocessing(
        raw, apply_empty_fallback=True, apply_ordinal_hull=True
    )
    assert torch.equal(
        out["final"],
        torch.tensor(
            [
                [True, True, True, False],
                [True, True, True, True],
                [False, True, True, False],
            ]
        ),
    )
    assert torch.equal(out["fallback_activated"], torch.tensor([False, True, False]))
    assert torch.equal(out["hull_activated"], torch.tensor([True, False, False]))


def test_raps_matches_aps_when_lambda_is_zero_and_penalizes_higher_ranks() -> None:
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    u = torch.tensor([[0.5]])
    s0 = raps_scores(probs, k_reg=1, lam=0.0, u=u)
    s_pen = raps_scores(probs, k_reg=1, lam=0.1, u=u)

    aps_set = randomized_aps_prediction_sets(probs, 0.85, u=u)
    raps_zero = raps_prediction_sets(probs, 0.85, k_reg=1, lam=0.0, u=u)
    assert torch.equal(aps_set, raps_zero)
    # Ranks: class 0 -> 1 (pen 0), class 1 -> 2 (pen 0.1), class 2 -> 3 (pen 0.2)
    torch.testing.assert_close(
        s_pen - s0, torch.tensor([[0.0, 0.1, 0.2, 0.3]])
    )


def test_raps_tunes_on_validation_and_calibrates() -> None:
    gen = torch.Generator().manual_seed(42)
    logits = 2.0 * torch.randn((400, 4), generator=gen)
    probs = torch.softmax(logits, dim=1)
    y = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(1)
    model = _LogitTable(logits)

    val_idx = torch.arange(0, 100)
    cal_idx = torch.arange(100, 250)
    test_idx = torch.arange(250, 400)
    zeros = torch.zeros(400, dtype=torch.float32)

    wrapper = RAPSWrapper(model, num_classes=4, alpha=0.1, seed=7)
    k_reg, lam = wrapper.tune_from_validation(
        [(val_idx, zeros[val_idx], y[val_idx])]
    )
    assert k_reg in (1, 2, 3)
    assert lam >= 0.0
    wrapper.calibrate([(cal_idx, zeros[cal_idx], y[cal_idx])])
    out = wrapper.predict_step((test_idx, zeros[test_idx], y[test_idx]), 0)
    cov = float(
        out["prediction_set"]
        .gather(1, y[test_idx].unsqueeze(1))
        .float()
        .mean()
        .item()
    )
    assert 0.80 <= cov <= 0.99


def test_mondrian_oaps_and_hull_preserve_mode_and_contiguity() -> None:
    logits = torch.log(
        torch.tensor(
            [
                [0.45, 0.10, 0.25, 0.20],
                [0.10, 0.60, 0.20, 0.10],
                [0.10, 0.15, 0.55, 0.20],
                [0.20, 0.10, 0.20, 0.50],
            ]
        )
    )
    model = _LogitTable(logits)
    idx = torch.arange(4)
    z = torch.zeros(4)
    y = torch.tensor([0, 1, 2, 3])
    loader = [(idx, z, y)]

    raw_wrapper = MondrianOrdinalAPSWrapper(
        model, num_classes=4, alpha=0.1, apply_ordinal_hull=False
    )
    hull_wrapper = MondrianOrdinalAPSWrapper(
        model, num_classes=4, alpha=0.1, apply_ordinal_hull=True
    )
    raw_wrapper.calibrate(loader)
    hull_wrapper.calibrate(loader)

    hull_out = hull_wrapper.predict_step((idx, z, y), 0)
    assert hull_out["prediction_set"].any(dim=1).all()
    for row in hull_out["prediction_set"]:
        active = torch.where(row)[0]
        assert int(active[-1] - active[0] + 1) == len(active)


def test_clustered_conformal_assigns_clusters_and_null_fallback() -> None:
    gen = torch.Generator().manual_seed(99)
    logits = torch.randn((150, 4), generator=gen)
    probs = torch.softmax(logits, dim=1)
    y = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(1)
    # Force class 3 to be absent in validation clustering split so it maps to -1
    y[:50] = torch.clamp(y[:50], max=2)
    model = _LogitTable(logits)
    z = torch.zeros(150)

    wrapper = ClusteredConformalWrapper(
        model, num_classes=4, alpha=0.1, num_clusters=2, min_cluster_samples=4, seed=3
    )
    wrapper.fit_clusters([(torch.arange(0, 50), z[:50], y[:50])])
    assert int(wrapper.cluster_assignments[3].item()) == -1
    wrapper.calibrate([(torch.arange(50, 100), z[50:100], y[50:100])])
    out = wrapper.predict_step((torch.arange(100, 150), z[100:150], y[100:150]), 0)
    assert out["prediction_set"].shape == (50, 4)


def test_clscp_test_step_handles_three_tuple_batches() -> None:
    logits = torch.log(torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2]]))
    model = _LogitTable(logits)
    wrapper = ClsCPWrapper(model, num_classes=3, alpha=0.25)
    x = torch.tensor([0, 1])
    z = torch.tensor([99.0, 105.0])  # continuous target out of [0, 3)
    y = torch.tensor([0, 1])
    wrapper.calibrate([(x, z, y)])
    out = wrapper.test_step((x, z, y), 0)
    assert torch.equal(out["target"], y)


def test_wilson_ci_and_set_size_distribution_in_evaluate() -> None:
    lo, hi = wilson_confidence_interval(16, 20)
    assert 0.58 < lo < 0.80 < hi < 0.94
    rows = [
        {
            "sample_id": "s0",
            "Y_ord": 0,
            "Z": 0.0,
            "point_prediction": 0,
            "prediction_set_raw": [0, 2],
            "prediction_set_final": [0, 1, 2],
            "fallback_activated": False,
            "hull_activated": True,
        },
        {
            "sample_id": "s1",
            "Y_ord": 1,
            "Z": 1.0,
            "point_prediction": 1,
            "prediction_set_raw": [1],
            "prediction_set_final": [1],
            "fallback_activated": False,
            "hull_activated": False,
        },
    ]
    res = evaluate(rows, k=3, alpha=0.1, ocqr=True)
    assert "ci95_low" in res["per_class"][0]
    assert res["set_size_distribution"]["counts"] == {"0": 0, "1": 1, "2": 0, "3": 1}


def test_step1a_calibrate_suite_end_to_end(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(2026)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    payload = {
        "dataset": "retinamnist",
        "seed": 0,
        "num_classes": 5,
        "val_logits": torch.randn((40, 5), generator=gen),
        "val_y": torch.randint(0, 5, (40,), generator=gen),
        "val_z": torch.zeros(40),
        "val_sample_ids": [f"v:{i}" for i in range(40)],
        "cal_logits": torch.randn((50, 5), generator=gen),
        "cal_y": torch.randint(0, 5, (50,), generator=gen),
        "cal_z": torch.zeros(50),
        "cal_sample_ids": [f"c:{i}" for i in range(50)],
        "test_logits": torch.randn((30, 5), generator=gen),
        "test_y": torch.randint(0, 5, (30,), generator=gen),
        "test_z": torch.zeros(30),
        "test_sample_ids": [f"t:{i}" for i in range(30)],
    }
    cast(Any, torch).save(payload, cache_dir / "retinamnist_seed0_logits.pt")

    cfg_path = Path(__file__).parents[1] / "configs/cls/CLS_step1a_eval.yaml"
    cfg = STEP1A.load_step1a_config(cfg_path)
    cal_cfg = cast(dict[str, Any], cfg["calibrate"])
    method_specs = cast(dict[str, dict[str, Any]], cal_cfg["methods"])
    assert cfg["extract"]["architecture"] == "resnet18"
    assert cfg["datasets"]["utkface"]["image_size"] == 128
    assert method_specs["m_lac_hull"]["apply_empty_fallback"] is True
    assert method_specs["m_lac_hull"]["apply_ordinal_hull"] is True
    assert method_specs["m_oaps_hull"]["apply_empty_fallback"] is False
    assert method_specs["m_oaps_hull"]["apply_ordinal_hull"] is True

    STEP1A.run_calibrate_suite(
        output_root=tmp_path,
        datasets=["retinamnist"],
        seeds=[0],
        alphas=[0.10],
        methods=list(method_specs.keys()),
        method_specs=method_specs,
        defaults=cast(dict[str, Any], cal_cfg["defaults"]),
        calibrate_cfg=cal_cfg,
        config_sha256=str(cfg["config_sha256"]),
        update_readme=True,
    )
    assert (tmp_path / "summary" / "step1a_summary.csv").is_file()
    assert (tmp_path / "summary" / "step1a_per_class_ci.csv").is_file()
    assert (tmp_path / "summary" / "step1a_set_size_dist.csv").is_file()
    assert (tmp_path / "summary" / "step1a_provenance.json").is_file()
    assert (tmp_path / "README.md").is_file()
    meta = json.loads(
        (tmp_path / "metrics" / "retinamnist_m_lac_hull_alpha0.10_seed0_metrics.json").read_text()
    )
    assert meta["method_meta"]["postprocessing"] == {
        "apply_empty_fallback": True,
        "apply_ordinal_hull": True,
    }
    assert meta["provenance"]["config_sha256"] == cfg["config_sha256"]
