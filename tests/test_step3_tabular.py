from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]

SCRIPT_PATH = Path(__file__).parents[1] / "scripts/experiments/step3_tabular_eval.py"
SPEC = importlib.util.spec_from_file_location("step3_tabular_eval", SCRIPT_PATH)
assert SPEC and SPEC.loader
STEP3 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STEP3)


def test_subject_disjoint_splits_have_zero_overlap() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(42), 10)
    z = rng.uniform(8.0, 50.0, size=len(groups))
    thresholds = [18.0, 24.0, 30.0, 36.0]
    y = np.digitize(z, thresholds, right=False)

    splits = STEP3.make_four_way_splits(
        y=y, z=z, groups=groups, split_ratios=[0.5, 0.15, 0.15, 0.2], seed=42, thresholds=thresholds
    )
    sets = [set(groups[idx].tolist()) for idx in splits.values()]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    assert sum(len(idx) for idx in splits.values()) == len(groups)


def test_step3_config_excludes_motor_updrs_leakage() -> None:
    cfg = STEP3.load_step3_config(
        Path(__file__).parents[1] / "configs/qr/QR_step3_tabular.yaml"
    )
    pk = cast(dict[str, Any], cfg["datasets"]["parkinsons_updrs"])
    assert "motor_UPDRS" in pk["drop_cols"]
    assert pk["group_col"] == "subject#"


def test_step3_tabular_suite_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 300
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    z = 2.5 + 0.8 * f1 + 0.4 * f2 + rng.normal(scale=0.3, size=n)
    csv_path = tmp_path / "synth.csv"
    cast(Any, pd.DataFrame({"f1": f1, "f2": f2, "target": z})).to_csv(csv_path, index=False)

    cfg: dict[str, Any] = STEP3.load_step3_config(
        Path(__file__).parents[1] / "configs/qr/QR_step3_tabular.yaml"
    )
    cfg["seeds"] = [0]
    cfg["alphas"] = [0.10]
    cfg["train"] = {
        "hidden_dims": [16],
        "dropout": 0.1,
        "learning_rate": 1e-2,
        "weight_decay": 0.0,
        "batch_size": 64,
        "max_epochs": 5,
        "device": "cpu",
    }
    cfg["datasets"] = {
        "synth": {
            "csv_path": str(csv_path),
            "target_col": "target",
            "group_col": None,
            "drop_cols": [],
            "thresholds": [1.8, 2.3, 2.8, 3.3],
            "num_classes": 5,
            "split_ratios": [0.6, 0.1, 0.15, 0.15],
        }
    }
    STEP3.run_tabular_suite(cfg, tmp_path / "out")
    assert (tmp_path / "out" / "summary" / "step3_summary.csv").is_file()
    assert (tmp_path / "out" / "summary" / "step3_per_class_ci.csv").is_file()
    assert (tmp_path / "out" / "README.md").is_file()
