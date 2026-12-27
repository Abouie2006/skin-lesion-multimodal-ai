"""Create a leakage-free train/val/test split grouped by lesion_id."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    IMAGE_DIRS,
    LABEL_TO_IDX,
    METADATA_CSV,
    N_FOLDS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLITS_CSV,
)


def resolve_image_path(image_id: str) -> str:
    """Return the project-relative path for an image_id across part_1 and part_2."""
    filename = f"{image_id}.jpg"
    for directory in IMAGE_DIRS:
        candidate = directory / filename
        if candidate.is_file():
            return candidate.relative_to(PROJECT_ROOT).as_posix()
    raise FileNotFoundError(
        f"Missing image '{filename}' in {[str(d) for d in IMAGE_DIRS]}"
    )


def create_splits(metadata_path: Path = METADATA_CSV) -> pd.DataFrame:
    """Build StratifiedGroupKFold splits grouped by lesion_id without dx_type."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    df = pd.read_csv(metadata_path)
    required_cols = {"lesion_id", "image_id", "dx", "age", "sex", "localization"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata missing required columns: {sorted(missing_cols)}")

    df = df.copy()
    df["image_path"] = [resolve_image_path(img_id) for img_id in df["image_id"]]
    df["label_idx"] = df["dx"].map(LABEL_TO_IDX)
    if df["label_idx"].isna().any():
        unknown = df.loc[df["label_idx"].isna(), "dx"].unique().tolist()
        raise ValueError(f"Unknown diagnosis labels encountered: {unknown}")

    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED
    )
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(
        splitter.split(df, df["label_idx"], groups=df["lesion_id"])
    ):
        df.loc[val_idx, "fold"] = fold_idx

    # Fold 0 -> held-out test (20%), Fold 1 -> val (20%), Folds 2..4 -> train (60%)
    split_map = {0: "test", 1: "val", 2: "train", 3: "train", 4: "train"}
    df["split"] = df["fold"].map(split_map)

    # Enforce zero lesion-level leakage across splits
    train_lesions = set(df.loc[df["split"] == "train", "lesion_id"])
    val_lesions = set(df.loc[df["split"] == "val", "lesion_id"])
    test_lesions = set(df.loc[df["split"] == "test", "lesion_id"])

    assert len(train_lesions & val_lesions) == 0, "Leakage between train and val!"
    assert len(train_lesions & test_lesions) == 0, "Leakage between train and test!"
    assert len(val_lesions & test_lesions) == 0, "Leakage between val and test!"

    selected_columns = [
        "lesion_id",
        "image_id",
        "image_path",
        "dx",
        "label_idx",
        "age",
        "sex",
        "localization",
        "fold",
        "split",
    ]
    clean_df = df[selected_columns].copy()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(SPLITS_CSV, index=False)
    return clean_df


def print_split_summary(df: pd.DataFrame) -> None:
    """Print row counts, unique lesion counts, and class distributions per split."""
    print(f"Total images resolved: {len(df)} (0 missing)")
    print(f"Unique lesions: {df['lesion_id'].nunique()}")
    print("Lesion overlap across train/val/test: 0\n")

    for split_name in ["train", "val", "test"]:
        subset = df[df["split"] == split_name]
        pct = 100.0 * len(subset) / len(df)
        print(
            f"Split '{split_name}': {len(subset)} images ({pct:.1f}%), "
            f"{subset['lesion_id'].nunique()} unique lesions"
        )
        dist = (subset["dx"].value_counts(normalize=True) * 100.0).round(2)
        counts = subset["dx"].value_counts()
        summary = ", ".join(
            f"{cls}: {counts[cls]} ({dist[cls]:.1f}%)" for cls in sorted(counts.index)
        )
        print(f"  Classes -> {summary}")


if __name__ == "__main__":
    splits_df = create_splits()
    print_split_summary(splits_df)
    print(f"\nSaved leakage-free splits to: {SPLITS_CSV}")
