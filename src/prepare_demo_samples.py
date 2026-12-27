"""Create 7 lightweight held-out test images (1 per class) for cloud demos."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_CODES, SPLITS_CSV  # noqa: E402
from src.explainability import load_inference_artifacts, predict_and_explain  # noqa: E402

DEMO_DIR = PROJECT_ROOT / "assets" / "demo_samples"
DEMO_METADATA_CSV = DEMO_DIR / "samples_metadata.csv"
DEMO_IMAGE_SIZE = (450, 450)


def build_demo_samples() -> pd.DataFrame:
    """Select 1 accurately classified held-out test lesion per class and save JPEGs."""
    if not SPLITS_CSV.is_file():
        raise FileNotFoundError(f"Missing splits file: {SPLITS_CSV}")

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for old_jpg in DEMO_DIR.glob("*.jpg"):
        old_jpg.unlink()

    model, preprocessor, device, _ = load_inference_artifacts(
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    df = pd.read_csv(SPLITS_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    selected_rows: list[dict[str, object]] = []
    for code in LABEL_CODES:
        candidates = test_df[test_df["dx"] == code].head(40)
        best_row = None
        best_conf = -1.0
        fallback_row = None

        for _, row in candidates.iterrows():
            src_path = PROJECT_ROOT / str(row["image_path"])
            if not src_path.is_file():
                continue
            if fallback_row is None:
                fallback_row = row

            age_val = 50.0 if pd.isna(row["age"]) else float(row["age"])
            sex_val = "unknown" if pd.isna(row["sex"]) else str(row["sex"])
            loc_val = (
                "unknown" if pd.isna(row["localization"]) else str(row["localization"])
            )
            with Image.open(src_path) as img:
                res = predict_and_explain(
                    image=img,
                    age=age_val,
                    sex=sex_val,
                    localization=loc_val,
                    model=model,
                    preprocessor=preprocessor,
                    device=device,
                )
            if res["pred_code"] == code and res["confidence"] > best_conf:
                best_conf = res["confidence"]
                best_row = row

        chosen = best_row if best_row is not None else fallback_row
        if chosen is None:
            raise RuntimeError(f"No valid test image found for class '{code}'")

        src_path = PROJECT_ROOT / str(chosen["image_path"])
        dest_name = f"{chosen['image_id']}.jpg"
        dest_path = DEMO_DIR / dest_name

        with Image.open(src_path) as img:
            resized = img.convert("RGB").resize(
                DEMO_IMAGE_SIZE, resample=Image.Resampling.LANCZOS
            )
            resized.save(dest_path, format="JPEG", quality=88, optimize=True)

        selected_rows.append(
            {
                "lesion_id": str(chosen["lesion_id"]),
                "image_id": str(chosen["image_id"]),
                "image_path": f"assets/demo_samples/{dest_name}",
                "dx": str(chosen["dx"]),
                "label_idx": int(chosen["label_idx"]),
                "age": 50.0 if pd.isna(chosen["age"]) else float(chosen["age"]),
                "sex": "unknown" if pd.isna(chosen["sex"]) else str(chosen["sex"]),
                "localization": (
                    "unknown"
                    if pd.isna(chosen["localization"])
                    else str(chosen["localization"])
                ),
            }
        )
        print(
            f"Bundled {code:<5} -> {dest_name} "
            f"({dest_path.stat().st_size / 1024:.1f} KB, conf={best_conf * 100:.1f}%)"
        )

    out_df = pd.DataFrame(selected_rows)
    out_df.to_csv(DEMO_METADATA_CSV, index=False)
    total_kb = sum(p.stat().st_size for p in DEMO_DIR.glob("*.jpg")) / 1024.0
    print(f"Saved {len(out_df)} cloud demo samples ({total_kb:.1f} KB total) -> {DEMO_METADATA_CSV}")
    return out_df


if __name__ == "__main__":
    build_demo_samples()
