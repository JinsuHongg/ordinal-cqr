from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "scripts/data/fetch_tabular.py"
SPEC = importlib.util.spec_from_file_location("fetch_tabular", SCRIPT_PATH)
assert SPEC and SPEC.loader
FETCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FETCH)


def test_verify_checksums_accepts_matching_digest(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("a,b\n1,2\n", encoding="utf-8")
    digest = FETCH.sha256_file(sample)
    FETCH.verify_checksums(tmp_path, expected={"sample.csv": digest})


def test_verify_checksums_rejects_corrupted_file(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FETCH.verify_checksums(tmp_path, expected={"sample.csv": "0" * 64})
