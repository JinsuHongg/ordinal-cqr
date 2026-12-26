from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, cast

import torch

SCRIPT_PATH = Path(__file__).parents[1] / "scripts/experiments/step2_pretrained_eval.py"
SPEC = importlib.util.spec_from_file_location("step2_pretrained_eval", SCRIPT_PATH)
assert SPEC and SPEC.loader
STEP2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STEP2)


def test_step2_config_preserves_single_factor_control() -> None:
    cfg = STEP2.load_step2_config(
        Path(__file__).parents[1] / "configs/qr/QR_step2_pretrained.yaml"
    )
    assert cfg["train"]["weights"] == "IMAGENET1K_V1"
    assert cfg["train"]["learning_rate"] == 1e-4
    assert cfg["train"]["weight_decay"] == 0.01
    assert cfg["train"]["batch_size"] == 64
    assert cfg["datasets"]["retinamnist"]["image_size"] == 28
    assert cfg["datasets"]["retinamnist"]["norm_mean"] == [0.5]
    assert cfg["datasets"]["utkface"]["image_size"] == 128
    assert cfg["datasets"]["utkface"]["norm_mean"] == [0.485, 0.456, 0.406]
    assert cfg["wandb"]["entity"] == "gsu-dmlab"
    assert cfg["wandb"]["project"] == "ocqr-qr-training"
    assert cfg["wandb"]["offline"] is False


def test_build_resnet_backbone_output_dim() -> None:
    model_cls = STEP2.build_resnet_backbone("resnet18", None, 5, 0.5)
    model_mqr = STEP2.build_resnet_backbone("resnet18", None, 8, 0.5)
    x = torch.randn(2, 3, 28, 28)
    assert tuple(model_cls(x).shape) == (2, 5)
    assert tuple(model_mqr(x).shape) == (2, 8)


def test_step2_evaluate_suite_end_to_end(tmp_path: Path) -> None:
    cfg = STEP2.load_step2_config(
        Path(__file__).parents[1] / "configs/qr/QR_step2_pretrained.yaml"
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    gen = torch.Generator().manual_seed(99)
    quantiles = [float(q) for q in cfg["quantiles"]]

    cls_payload: dict[str, Any] = {
        "family": "cls",
        "dataset": "utkface",
        "seed": 0,
        "num_classes": 5,
        "checkpoint_val_loss": 0.8,
        "val_outputs": torch.randn((40, 5), generator=gen),
        "val_y": torch.randint(0, 5, (40,), generator=gen),
        "cal_outputs": torch.randn((80, 5), generator=gen),
        "cal_y": torch.randint(0, 5, (80,), generator=gen),
        "test_outputs": torch.randn((60, 5), generator=gen),
        "test_y": torch.randint(0, 5, (60,), generator=gen),
    }
    cal_z = torch.empty(80).uniform_(5.0, 95.0, generator=gen)
    test_z = torch.empty(60).uniform_(5.0, 95.0, generator=gen)
    offsets = torch.linspace(-10.0, 10.0, len(quantiles)).unsqueeze(0)
    mqr_payload: dict[str, Any] = {
        "family": "mqr",
        "dataset": "utkface",
        "seed": 0,
        "num_classes": 5,
        "thresholds": [20.0, 40.0, 60.0, 80.0],
        "quantiles": quantiles,
        "checkpoint_val_loss": 0.9,
        "cal_outputs": cal_z.unsqueeze(1) + offsets,
        "cal_z": cal_z,
        "cal_y": torch.bucketize(cal_z, torch.tensor([20.0, 40.0, 60.0, 80.0]), right=True),
        "test_outputs": test_z.unsqueeze(1) + offsets,
        "test_z": test_z,
        "test_y": torch.bucketize(test_z, torch.tensor([20.0, 40.0, 60.0, 80.0]), right=True),
    }
    cast(Any, torch).save(cls_payload, cache_dir / "utkface_cls_seed0.pt")
    cast(Any, torch).save(mqr_payload, cache_dir / "utkface_mqr_seed0.pt")

    STEP2.run_evaluate_suite(
        output_root=tmp_path, cfg=cfg, datasets=["utkface"], seeds=[0]
    )
    assert (tmp_path / "summary" / "step2_summary.csv").is_file()
    assert (tmp_path / "summary" / "step2_diagnostics.csv").is_file()
    assert (tmp_path / "summary" / "step2_per_class_ci.csv").is_file()
    assert (tmp_path / "summary" / "step2_provenance.json").is_file()
    assert (tmp_path / "README.md").is_file()
