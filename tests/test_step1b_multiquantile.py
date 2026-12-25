from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest
import torch

SCRIPT_PATH = Path(__file__).parents[1] / "scripts/experiments/step1b_eval.py"
SPEC = importlib.util.spec_from_file_location("step1b_eval", SCRIPT_PATH)
assert SPEC and SPEC.loader
STEP1B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STEP1B)


def test_multi_quantile_pinball_loss_matches_definition() -> None:
    preds = torch.tensor([[1.0, 2.0]])
    targets = torch.tensor([1.5])
    quantiles = torch.tensor([0.1, 0.9])

    loss = STEP1B.multi_quantile_pinball_loss(preds, targets, quantiles)
    # diff = [0.5, -0.5]
    # q=0.1: max(0.05, -0.45) = 0.05; q=0.9: max(-0.45, 0.05) = 0.05
    torch.testing.assert_close(loss, torch.tensor(0.05))


def test_resolve_quantile_pair_indices_for_all_step1b_alphas() -> None:
    cfg = STEP1B.load_step1b_config(
        Path(__file__).parents[1] / "configs/qr/QR_step1b_eval.yaml"
    )
    quantiles = [float(q) for q in cfg["quantiles"]]
    assert STEP1B.resolve_quantile_pair_indices(quantiles, 0.05) == (0, 7)
    assert STEP1B.resolve_quantile_pair_indices(quantiles, 0.10) == (1, 6)
    assert STEP1B.resolve_quantile_pair_indices(quantiles, 0.15) == (2, 5)
    assert STEP1B.resolve_quantile_pair_indices(quantiles, 0.20) == (3, 4)


def test_ocqr_raw_sets_respects_left_closed_right_open_bins_and_inf() -> None:
    thresholds = [20.0, 40.0, 60.0, 80.0]
    lower = torch.tensor([20.0, 10.0])
    upper = torch.tensor([40.0, 15.0])
    # Finite correction 0.0: [20, 40] hits [20,40) and [40,60) (classes 1 and 2)
    q_finite = torch.zeros(5)
    sets_finite = STEP1B._ocqr_raw_sets(lower, upper, q_finite, thresholds)  # pyright: ignore[reportPrivateUsage]
    assert torch.equal(
        sets_finite,
        torch.tensor(
            [
                [False, True, True, False, False],
                [True, False, False, False, False],
            ]
        ),
    )
    # Infinite correction includes every class
    q_inf = torch.full((5,), float("inf"))
    sets_inf = STEP1B._ocqr_raw_sets(lower, upper, q_inf, thresholds)  # pyright: ignore[reportPrivateUsage]
    assert sets_inf.all()


def test_step1b_calibrate_suite_end_to_end(tmp_path: Path) -> None:
    cfg = STEP1B.load_step1b_config(
        Path(__file__).parents[1] / "configs/qr/QR_step1b_eval.yaml"
    )
    quantiles = [float(q) for q in cfg["quantiles"]]
    gen = torch.Generator().manual_seed(123)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)

    def _make_split(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = torch.empty(n).uniform_(5.0, 95.0, generator=gen)
        offsets = torch.linspace(-10.0, 10.0, len(quantiles)).unsqueeze(0)
        q_pred = z.unsqueeze(1) + offsets + torch.randn((n, len(quantiles)), generator=gen)
        y = torch.bucketize(z, torch.tensor([20.0, 40.0, 60.0, 80.0]), right=True)
        return q_pred, z, y

    cal_q, cal_z, cal_y = _make_split(120)
    test_q, test_z, test_y = _make_split(80)
    payload = {
        "dataset": "utkface",
        "seed": 0,
        "num_classes": 5,
        "thresholds": [20.0, 40.0, 60.0, 80.0],
        "quantiles": quantiles,
        "manifest_sha256": "deadbeef",
        "checkpoint_path": "utkface_qr_seed0.pt",
        "checkpoint_epoch": 5,
        "checkpoint_val_loss": 0.9,
        "train_wall_seconds": 12.3,
        "cal_quantiles": cal_q,
        "cal_z": cal_z,
        "cal_y": cal_y,
        "test_quantiles": test_q,
        "test_z": test_z,
        "test_y": test_y,
        "test_sample_ids": [f"t:{i}" for i in range(80)],
    }
    cast(Any, torch).save(payload, cache_dir / "utkface_seed0_quantiles.pt")

    cal_cfg = cast(dict[str, Any], cfg["calibrate"])
    method_specs = cast(dict[str, dict[str, Any]], cal_cfg["methods"])
    STEP1B.run_calibrate_suite(
        output_root=tmp_path,
        datasets=["utkface"],
        seeds=[0],
        alphas=[0.05, 0.10, 0.15, 0.20],
        methods=list(method_specs.keys()),
        method_specs=method_specs,
        defaults=cast(dict[str, Any], cal_cfg["defaults"]),
        calibrate_cfg=cal_cfg,
        config_sha256=str(cfg["config_sha256"]),
        update_readme=True,
    )
    assert (tmp_path / "summary" / "step1b_summary.csv").is_file()
    assert (tmp_path / "summary" / "step1b_per_class_ci.csv").is_file()
    assert (tmp_path / "summary" / "step1b_set_size_dist.csv").is_file()
    assert (tmp_path / "summary" / "step1b_provenance.json").is_file()
    assert (tmp_path / "README.md").is_file()
    meta = json.loads(
        (tmp_path / "metrics" / "utkface_ocqr_alpha0.10_seed0_metrics.json").read_text()
    )
    assert meta["provenance"]["config_sha256"] == cfg["config_sha256"]
    assert meta["method_meta"]["lower_quantile_level"] == 0.05
    assert meta["method_meta"]["upper_quantile_level"] == 0.95


def test_step1b_wandb_init_respects_config_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    logged: list[tuple[dict[str, Any], int]] = []
    finished: list[int] = []

    class _FakeRun:
        def __init__(self) -> None:
            self.summary: dict[str, Any] = {}

        def log(self, data: dict[str, Any], step: int) -> None:
            logged.append((data, step))

        def finish(self, exit_code: int = 0) -> None:
            finished.append(exit_code)

    fake_run = _FakeRun()

    def _fake_init(**kwargs: Any) -> _FakeRun:
        captured.update(kwargs)
        return fake_run

    fake_wandb = types.SimpleNamespace(init=_fake_init)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)

    disabled = STEP1B._init_wandb_run(  # pyright: ignore[reportPrivateUsage]
        wandb_cfg={"enabled": False, "offline": True},
        mode_override=None,
        dataset_name="retinamnist",
        seed=0,
        architecture="resnet18",
        output_root=tmp_path,
        run_config={"seed": 0},
    )
    assert disabled is None

    disabled_by_flag = STEP1B._init_wandb_run(  # pyright: ignore[reportPrivateUsage]
        wandb_cfg={"enabled": True, "offline": True},
        mode_override="disabled",
        dataset_name="retinamnist",
        seed=0,
        architecture="resnet18",
        output_root=tmp_path,
        run_config={"seed": 0},
    )
    assert disabled_by_flag is None

    run = STEP1B._init_wandb_run(  # pyright: ignore[reportPrivateUsage]
        wandb_cfg={
            "enabled": True,
            "entity": None,
            "project": "test-project",
            "offline": True,
            "save_dir": str(tmp_path / "wb"),
            "save_code": False,
            "notes": "unit test",
            "tags": ["step1b", "qr"],
        },
        mode_override=None,
        dataset_name="utkface",
        seed=2,
        architecture="resnet18",
        output_root=tmp_path,
        run_config={"seed": 2, "dataset": "utkface"},
    )
    assert run is fake_run
    assert captured["entity"] is None
    assert captured["project"] == "test-project"
    assert captured["group"] == "step1b_utkface"
    assert captured["name"] == "utkface_resnet18_mqr_seed2"
    assert captured["mode"] == "offline"
    assert captured["dir"] == str(tmp_path / "wb")
    assert (tmp_path / "wb").is_dir()
    assert captured["tags"] == ["step1b", "qr", "utkface", "seed2"]

    STEP1B._finish_wandb_run(  # pyright: ignore[reportPrivateUsage]
        run, exit_code=0, summary={"best_epoch": 3, "best_val_loss": 0.42}
    )
    assert fake_run.summary == {"best_epoch": 3, "best_val_loss": 0.42}
    assert finished == [0]


def test_step1b_config_includes_wandb_section() -> None:
    cfg = STEP1B.load_step1b_config(
        Path(__file__).parents[1] / "configs/qr/QR_step1b_eval.yaml"
    )
    wb = cast(dict[str, Any], cfg["wandb"])
    assert wb["enabled"] is True
    assert wb["offline"] is True
    assert wb["project"] == "uncertainty-medmnist_classification"
    assert wb["entity"] is None
