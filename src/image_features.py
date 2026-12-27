"""Extract dermoscopic handcrafted features from all skin lesion images."""

from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    HANDCRAFTED_FEATURES_CSV,
    IMAGE_SIZE,
    PROCESSED_DATA_DIR,
    SPLITS_CSV,
)

HANDCRAFTED_FEATURE_COLUMNS: list[str] = [
    "r_mean",
    "g_mean",
    "b_mean",
    "r_std",
    "g_std",
    "b_std",
    "h_mean",
    "s_mean",
    "v_mean",
    "h_std",
    "s_std",
    "v_std",
    "gray_mean",
    "gray_std",
    "gray_entropy",
    "laplacian_var",
    "center_border_r_diff",
    "center_border_g_diff",
    "center_border_b_diff",
    "center_border_gray_diff",
    "center_gray_std",
]


def _compute_shannon_entropy(gray_img: np.ndarray) -> float:
    """Compute 8-bit grayscale Shannon entropy in bits."""
    hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256]).ravel()
    probs = hist / (hist.sum() + 1e-12)
    nonzero = probs[probs > 0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def extract_single_image_features(image_path: Path) -> dict[str, float]:
    """Extract color, texture, and center-vs-border contrast features."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image file: {image_path}")

    bgr_resized = cv2.resize(bgr, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2GRAY)

    # Center 112x112 lesion region vs outer border ring (224x224 total)
    h, w = gray.shape
    h_start, h_end = h // 4, 3 * h // 4
    w_start, w_end = w // 4, 3 * w // 4
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[h_start:h_end, w_start:w_end] = True
    border_mask = ~center_mask

    rgb_f = rgb.astype(np.float32)
    gray_f = gray.astype(np.float32)

    center_rgb_mean = rgb_f[center_mask].mean(axis=0)
    border_rgb_mean = rgb_f[border_mask].mean(axis=0)
    center_gray_mean = float(gray_f[center_mask].mean())
    border_gray_mean = float(gray_f[border_mask].mean())

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    return {
        "r_mean": float(rgb_f[:, :, 0].mean()),
        "g_mean": float(rgb_f[:, :, 1].mean()),
        "b_mean": float(rgb_f[:, :, 2].mean()),
        "r_std": float(rgb_f[:, :, 0].std()),
        "g_std": float(rgb_f[:, :, 1].std()),
        "b_std": float(rgb_f[:, :, 2].std()),
        "h_mean": float(hsv[:, :, 0].mean()),
        "s_mean": float(hsv[:, :, 1].mean()),
        "v_mean": float(hsv[:, :, 2].mean()),
        "h_std": float(hsv[:, :, 0].std()),
        "s_std": float(hsv[:, :, 1].std()),
        "v_std": float(hsv[:, :, 2].std()),
        "gray_mean": float(gray_f.mean()),
        "gray_std": float(gray_f.std()),
        "gray_entropy": _compute_shannon_entropy(gray),
        "laplacian_var": laplacian_var,
        "center_border_r_diff": float(center_rgb_mean[0] - border_rgb_mean[0]),
        "center_border_g_diff": float(center_rgb_mean[1] - border_rgb_mean[1]),
        "center_border_b_diff": float(center_rgb_mean[2] - border_rgb_mean[2]),
        "center_border_gray_diff": center_gray_mean - border_gray_mean,
        "center_gray_std": float(gray_f[center_mask].std()),
    }


def extract_all_features(force: bool = False) -> pd.DataFrame:
    """Extract handcrafted features for every image in splits.csv and cache."""
    if HANDCRAFTED_FEATURES_CSV.is_file() and not force:
        cached = pd.read_csv(HANDCRAFTED_FEATURES_CSV)
        if len(cached) == 10015 and set(HANDCRAFTED_FEATURE_COLUMNS).issubset(
            cached.columns
        ):
            print(f"Loaded cached features from {HANDCRAFTED_FEATURES_CSV}")
            return cached

    if not SPLITS_CSV.is_file():
        raise FileNotFoundError(
            f"Splits file missing ({SPLITS_CSV}). Run src/dataset_split.py first."
        )

    splits_df = pd.read_csv(SPLITS_CSV)
    records: list[dict[str, float | str]] = []

    for row in tqdm(
        splits_df.itertuples(index=False),
        total=len(splits_df),
        desc="Extracting dermoscopic image features",
    ):
        feats = extract_single_image_features(PROJECT_ROOT / row.image_path)
        feats["image_id"] = row.image_id
        records.append(feats)

    features_df = pd.DataFrame(records)[["image_id"] + HANDCRAFTED_FEATURE_COLUMNS]

    # Guard against silent zeroing or missing values
    assert not features_df.isna().any().any(), "NaN values found in extracted features!"
    variances = features_df[HANDCRAFTED_FEATURE_COLUMNS].var()
    zero_var_cols = variances[variances <= 1e-8].index.tolist()
    assert not zero_var_cols, (
        f"Zero-variance image features detected: {zero_var_cols}"
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(HANDCRAFTED_FEATURES_CSV, index=False)
    print(
        f"Extracted {len(HANDCRAFTED_FEATURE_COLUMNS)} non-zero image features "
        f"for {len(features_df)} images -> {HANDCRAFTED_FEATURES_CSV}"
    )
    return features_df


if __name__ == "__main__":
    extract_all_features(force=True)
