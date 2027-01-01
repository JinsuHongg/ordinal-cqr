"""Reproducibly download, preprocess, and verify checksums for Step 3 tabular CSVs."""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
from loguru import logger
from sklearn.datasets import fetch_california_housing  # pyright: ignore[reportMissingTypeStubs,reportUnknownVariableType]

EXPECTED_SHA256: dict[str, str] = {
    "california_housing.csv": "94ef369b909f5c725340b512b7c9a05c1550a554b6592d29303990e3ba521a1f",
    "parkinsons_updrs.csv": "f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39",
    "abalone.csv": "1828b7852a2b37aa922f6c3f18fb9c26613fe5cc3c2e2da2f852b81979cfbef9",
}

PARKINSONS_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "parkinsons/telemonitoring/parkinsons_updrs.data"
)
ABALONE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
)
ABALONE_COLUMNS = [
    "sex",
    "length",
    "diameter",
    "height",
    "whole_weight",
    "shucked_weight",
    "viscera_weight",
    "shell_weight",
    "rings",
]


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_all(output_dir: Path) -> None:
    """Download and preprocess all three Step 3 tabular CSV datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cal: Any = cast(Any, fetch_california_housing)(data_home=str(output_dir), as_frame=True)
    cal.frame.to_csv(output_dir / "california_housing.csv", index=False)
    logger.info(f"Wrote {output_dir / 'california_housing.csv'}")

    pk_csv = output_dir / "parkinsons_updrs.csv"
    urllib.request.urlretrieve(PARKINSONS_URL, pk_csv)
    logger.info(f"Wrote {pk_csv}")

    ab_raw = output_dir / "abalone.data"
    urllib.request.urlretrieve(ABALONE_URL, ab_raw)
    df_ab = pd.read_csv(ab_raw, header=None, names=ABALONE_COLUMNS)  # pyright: ignore[reportUnknownMemberType]
    df_enc = cast(Any, pd).get_dummies(df_ab, columns=["sex"], dtype=np.float32)
    ab_csv = output_dir / "abalone.csv"
    df_enc.to_csv(ab_csv, index=False)
    logger.info(f"Wrote {ab_csv}")


def verify_checksums(output_dir: Path, expected: dict[str, str] | None = None) -> None:
    """Verify SHA-256 digests for all expected tabular CSV files."""
    manifest = EXPECTED_SHA256 if expected is None else expected
    for filename, expected_digest in manifest.items():
        target = output_dir / filename
        if not target.is_file():
            raise FileNotFoundError(f"Missing tabular CSV: {target}")
        actual = sha256_file(target)
        if actual != expected_digest:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_digest}, got {actual}"
            )
        logger.info(f"Verified {filename}: {actual[:12]}...")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and verify Step 3 tabular datasets")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("TABULAR_DATA_DIR", "/scratch/users/jhong36/data/tabular")),
    )
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output_dir)
    if not args.verify_only:
        fetch_all(out_dir)
    verify_checksums(out_dir)


if __name__ == "__main__":
    main()
