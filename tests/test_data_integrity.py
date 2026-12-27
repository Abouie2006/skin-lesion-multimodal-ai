"""Integrity tests verifying zero lesion leakage and valid image paths."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SPLITS_CSV  # noqa: E402


def run_integrity_checks() -> None:
    """Verify row counts, lesion isolation, excluded leakage columns, and images."""
    assert SPLITS_CSV.is_file(), f"Missing splits file: {SPLITS_CSV}"
    df = pd.read_csv(SPLITS_CSV)

    assert len(df) == 10015, f"Expected 10015 rows, found {len(df)}"
    assert df["lesion_id"].nunique() == 7470, (
        f"Expected 7470 unique lesions, found {df['lesion_id'].nunique()}"
    )
    assert "dx_type" not in df.columns, "Target leakage column 'dx_type' found!"
    assert "MATCH IMAGE" not in df.columns, "Artifact column 'MATCH IMAGE' found!"

    train_ids = set(df.loc[df["split"] == "train", "lesion_id"])
    val_ids = set(df.loc[df["split"] == "val", "lesion_id"])
    test_ids = set(df.loc[df["split"] == "test", "lesion_id"])

    assert len(train_ids & val_ids) == 0, "Train/Val lesion_id overlap detected"
    assert len(train_ids & test_ids) == 0, "Train/Test lesion_id overlap detected"
    assert len(val_ids & test_ids) == 0, "Val/Test lesion_id overlap detected"

    missing_files = [
        rel_path
        for rel_path in df["image_path"]
        if not (PROJECT_ROOT / rel_path).is_file()
    ]
    assert not missing_files, (
        f"Found {len(missing_files)} missing image files, e.g. {missing_files[:5]}"
    )

    print("ALL INTEGRITY CHECKS PASSED")
    print(
        f"Verified {len(df)} images, {df['lesion_id'].nunique()} unique lesions, "
        "zero lesion leakage, and zero dx_type leakage."
    )


if __name__ == "__main__":
    run_integrity_checks()
