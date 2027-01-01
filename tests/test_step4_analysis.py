from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

SCRIPT_PATH = Path(__file__).parents[1] / "scripts/experiments/step4_analysis.py"
SPEC = importlib.util.spec_from_file_location("step4_analysis", SCRIPT_PATH)
assert SPEC and SPEC.loader
STEP4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STEP4)


def test_exact_quantile_produces_inf_when_nk_below_rank_threshold() -> None:
    # At alpha=0.10, ceil((n+1)*0.9) > n whenever n < 9.
    gen = torch.Generator().manual_seed(0)
    cal_y = torch.arange(5).repeat_interleave(5)
    test_y = torch.arange(5).repeat_interleave(10)
    cal_probs = torch.softmax(torch.randn((25, 5), generator=gen), dim=1)
    test_probs = torch.softmax(torch.randn((50, 5), generator=gen), dim=1)
    cal_z = cal_y.float()
    res = STEP4._evaluate_four_mondrian(  # pyright: ignore[reportPrivateUsage]
        cal_probs=cal_probs,
        cal_y=cal_y,
        test_probs=test_probs,
        test_y=test_y,
        cal_lo=cal_z - 0.5,
        cal_hi=cal_z + 0.5,
        cal_z=cal_z,
        cal_qy=cal_y,
        test_lo=test_y.float() - 0.5,
        test_hi=test_y.float() + 0.5,
        test_qy=test_y,
        thresholds=[0.5, 1.5, 2.5, 3.5],
        num_classes=5,
        alpha=0.10,
        gen=gen,
    )
    for _method, _m, _w, _sz, qi_rate in res:
        assert qi_rate == 1.0


def test_stratified_half_split_preserves_class_support() -> None:
    rng = np.random.default_rng(42)
    labels = torch.arange(5).repeat_interleave(20)
    cal_i, test_i = STEP4._stratified_half_split(labels, 5, 0.5, rng)  # pyright: ignore[reportPrivateUsage]
    assert cal_i.numel() == 50
    assert test_i.numel() == 50
    assert len(set(cal_i.tolist()).intersection(test_i.tolist())) == 0
    for k in range(5):
        assert int((labels[cal_i] == k).sum().item()) == 10
        assert int((labels[test_i] == k).sum().item()) == 10


def test_markdown_and_latex_table_writer(tmp_path: Path) -> None:
    STEP4._write_markdown_and_latex_table(  # pyright: ignore[reportPrivateUsage]
        tmp_path,
        "demo",
        "Demo Table",
        ["Method", "Marg (%)"],
        [["m_lac", "90.1±1.2"]],
    )
    md = (tmp_path / "demo.md").read_text()
    tex = (tmp_path / "demo.tex").read_text()
    assert "m_lac" in md
    assert "m\\_lac" in tex
    assert "$\\pm$" in tex
    assert cast(Any, tex).startswith("\\begin{table}")
