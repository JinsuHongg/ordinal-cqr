from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, cast

import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
import pytest
import torch

SCRIPT_PATH = Path(__file__).parents[1] / "scripts/experiments/solar_temporal_eval.py"
SPEC = importlib.util.spec_from_file_location("solar_temporal_eval", SCRIPT_PATH)
assert SPEC and SPEC.loader
SOLAR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOLAR)


def test_ensure_max_intensity_csv_adds_expected_column(tmp_path: Path) -> None:
    src = tmp_path / "test.csv"
    dst = tmp_path / "enriched.csv"
    cast(
        Any,
        pd.DataFrame(
            {
                "timestamp": ["2020-01-01 00:00:00", "2024-01-01 00:00:00"],
                "max_goes_class": ["FQ", "X1.5"],
            }
        ),
    ).to_csv(src, index=False)

    out = SOLAR.ensure_max_intensity_csv(src, dst)
    df = pd.read_csv(out)
    assert "max_intensity" in df.columns
    values = [float(v) for v in cast(Any, df["max_intensity"]).tolist()]
    assert values == pytest.approx([1e-9, 1.5e-4])


def test_compute_slice_metrics_ignores_absent_classes() -> None:
    raw = torch.tensor(
        [
            [True, False, False, False, False],
            [False, True, True, False, False],
        ]
    )
    y = torch.tensor([0, 1])
    agg, pc = SOLAR.compute_slice_metrics(
        raw_sets=raw,
        final_sets=raw,
        hull_activated=torch.tensor([False, False]),
        y_true=y,
        num_classes=5,
    )
    assert agg["n_samples"] == 2
    assert agg["n_present_classes"] == 2
    assert agg["marginal_coverage"] == 1.0
    assert agg["macro_class_coverage"] == 1.0
    assert agg["worst_class_coverage"] == 1.0
    assert [row["class_id"] for row in pc] == [0, 1]


def test_solar_temporal_evaluate_suite_end_to_end(tmp_path: Path) -> None:
    cfg = SOLAR.load_solar_temporal_config(
        Path(__file__).parents[1] / "configs/qr/QR_solar_temporal.yaml"
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    gen = torch.Generator().manual_seed(7)

    def _cls_payload(family: str) -> dict[str, Any]:
        return {
            "family": family,
            "seed": 0,
            "val_outputs": torch.randn((40, 5), generator=gen),
            "val_y": torch.randint(0, 5, (40,), generator=gen),
            "cal_outputs": torch.randn((60, 5), generator=gen),
            "cal_y": torch.randint(0, 5, (60,), generator=gen),
            "test_outputs": torch.randn((50, 5), generator=gen),
            "test_y": torch.randint(0, 5, (50,), generator=gen),
            "test_timestamps": [
                f"{2020 + (i % 5)}-01-01 00:00:00" for i in range(50)
            ],
        }

    def _qr_payload() -> dict[str, Any]:
        cal_z = torch.empty(60).uniform_(1.0, 6.0, generator=gen)
        test_z = torch.empty(50).uniform_(1.0, 6.0, generator=gen)
        cal_y = torch.bucketize(cal_z, torch.tensor([2.0, 3.0, 4.0, 5.0]), right=True)
        test_y = torch.bucketize(test_z, torch.tensor([2.0, 3.0, 4.0, 5.0]), right=True)
        offsets = torch.tensor([[-0.5, 0.0, 0.5]])
        return {
            "family": "qr",
            "seed": 0,
            "cal_outputs": cal_z.unsqueeze(1) + offsets,
            "cal_z": cal_z,
            "cal_y": cal_y,
            "test_outputs": test_z.unsqueeze(1) + offsets,
            "test_z": test_z,
            "test_y": test_y,
            "test_timestamps": [
                f"{2020 + (i % 5)}-06-01 00:00:00" for i in range(50)
            ],
        }

    cast(Any, torch).save(_cls_payload("cls"), cache_dir / "cls_seed0.pt")
    cast(Any, torch).save(_cls_payload("copoc"), cache_dir / "copoc_seed0.pt")
    cast(Any, torch).save(_qr_payload(), cache_dir / "qr_seed0.pt")

    SOLAR.run_evaluate_suite(output_root=tmp_path, cfg=cfg, seeds=[0])
    assert (tmp_path / "summary" / "solar_temporal_summary.csv").is_file()
    assert (tmp_path / "summary" / "solar_temporal_per_class_ci.csv").is_file()
    assert (tmp_path / "summary" / "solar_temporal_provenance.json").is_file()
    assert (tmp_path / "README.md").is_file()
