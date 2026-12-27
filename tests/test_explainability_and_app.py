"""Tests verifying Grad-CAM inference, cloud demo samples, and bilingual Streamlit UI."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_CODES, SPLITS_CSV  # noqa: E402
from src.explainability import load_inference_artifacts, predict_and_explain  # noqa: E402

DEMO_SAMPLES_CSV = PROJECT_ROOT / "assets" / "demo_samples" / "samples_metadata.csv"


def run_inference_and_samples_tests() -> None:
    """Verify Grad-CAM pipeline outputs and bundled cloud demo sample integrity."""
    app_path = PROJECT_ROOT / "app.py"
    assert app_path.is_file(), "app.py is missing"
    py_compile.compile(str(app_path), doraise=True)

    # Check bundled cloud demo samples (1 per class)
    assert DEMO_SAMPLES_CSV.is_file(), f"Missing demo samples CSV: {DEMO_SAMPLES_CSV}"
    demo_df = pd.read_csv(DEMO_SAMPLES_CSV)
    assert len(demo_df) == 7, f"Expected 7 demo samples, found {len(demo_df)}"
    assert set(demo_df["dx"].unique()) == set(LABEL_CODES), "Demo samples missing classes"
    for rel_path in demo_df["image_path"]:
        assert (PROJECT_ROOT / str(rel_path)).is_file(), f"Missing demo image: {rel_path}"

    # Check Grad-CAM inference on CPU
    model, preprocessor, device, meta = load_inference_artifacts(
        device=torch.device("cpu")
    )
    assert meta["tabular_dim"] == 19, f"Unexpected tabular_dim: {meta['tabular_dim']}"

    source_csv = SPLITS_CSV if SPLITS_CSV.is_file() else DEMO_SAMPLES_CSV
    df = pd.read_csv(source_csv)
    if "split" in df.columns:
        row = df[df["split"] == "test"].iloc[0]
    else:
        row = df.iloc[0]
    img_path = PROJECT_ROOT / str(row["image_path"])
    assert img_path.is_file(), f"Test sample image missing: {img_path}"

    age_val = 50.0 if pd.isna(row["age"]) else float(row["age"])
    sex_val = "unknown" if pd.isna(row["sex"]) else str(row["sex"])
    loc_val = "unknown" if pd.isna(row["localization"]) else str(row["localization"])

    with Image.open(img_path) as img:
        result = predict_and_explain(
            image=img,
            age=age_val,
            sex=sex_val,
            localization=loc_val,
            model=model,
            preprocessor=preprocessor,
            device=device,
        )

    probs = result["probabilities"]
    assert set(probs.keys()) == set(LABEL_CODES), "Missing diagnostic class probabilities"
    assert abs(sum(probs.values()) - 1.0) < 1e-4, "Probabilities do not sum to 1.0"

    overlay = result["cam_overlay_rgb"]
    assert overlay.shape == (224, 224, 3) and overlay.dtype == np.uint8

    heatmap = result["heatmap_grayscale"]
    assert heatmap.shape == (224, 224)
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0
    assert float(heatmap.var()) > 1e-6, "Grad-CAM heatmap has zero variance"
    print(
        f"Inference & demo bundle OK (sample={row['image_id']}, "
        f"pred={result['pred_code']}, cam_var={float(heatmap.var()):.4f})"
    )


def run_bilingual_apptest() -> None:
    """Verify EN <-> FA toggle button preserves state and renders both languages."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45).run()
    assert not at.exception, f"Initial EN run failed: {at.exception}"
    assert at.session_state["lang"] == "en"
    assert "Multimodal skin lesion triage" in at.title[0].value
    assert len(at.echarts_chart) == 1, "Expected 1 ECharts probability chart"

    # Toggle English -> Persian
    at.button(key="lang_toggle_btn").click().run()
    assert not at.exception, f"FA toggle run failed: {at.exception}"
    assert at.session_state["lang"] == "fa"
    assert "تریاژ چندوجهی ضایعات پوستی" in at.title[0].value
    assert at.metric[0].label == "تشخیص پیش‌بینی‌شده"

    # Toggle Persian -> English
    at.button(key="lang_toggle_btn").click().run()
    assert not at.exception, f"EN toggle-back run failed: {at.exception}"
    assert at.session_state["lang"] == "en"
    assert "Multimodal skin lesion triage" in at.title[0].value
    assert at.metric[0].label == "Predicted diagnosis"

    print("ALL EXPLAINABILITY, DEMO BUNDLE, AND BILINGUAL APPTEST CHECKS PASSED")


if __name__ == "__main__":
    run_inference_and_samples_tests()
    run_bilingual_apptest()
