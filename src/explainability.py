"""Multimodal Grad-CAM explainability, single-sample inference, and final figures."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BASELINE_RESULTS_CSV,
    CLASS_NAMES,
    FIGURES_DIR,
    IMAGE_SIZE,
    LABEL_CODES,
    LABEL_TO_IDX,
    MELANOMA_CLASS,
    OUTPUTS_DIR,
    SPLITS_CSV,
)
from src.multimodal_dataset import get_image_transforms  # noqa: E402
from src.multimodal_model import MultimodalSkinNet  # noqa: E402

MODELS_DIR = OUTPUTS_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_multimodal_model.pt"
PREPROCESSOR_PATH = MODELS_DIR / "tabular_preprocessor.joblib"
DL_RESULTS_CSV = OUTPUTS_DIR / "dl_results.csv"

HIGH_RISK_CODES = {"mel", "bcc", "akiec"}


class _GradCAMModelWrapper(nn.Module):
    """Wraps a 2-input MultimodalSkinNet so GradCAM can call model(images)."""

    def __init__(
        self, multimodal_model: MultimodalSkinNet, tabular_tensor: torch.Tensor
    ) -> None:
        super().__init__()
        self.multimodal_model = multimodal_model
        self.tabular_tensor = tabular_tensor

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tab = self.tabular_tensor
        if tab.size(0) != images.size(0):
            tab = tab.expand(images.size(0), -1)
        return self.multimodal_model(images, tab)


def load_inference_artifacts(
    model_path: Path = BEST_MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    device: torch.device | None = None,
) -> tuple[MultimodalSkinNet, Any, torch.device, dict[str, Any]]:
    """Load trained MultimodalSkinNet checkpoint and fitted tabular preprocessor."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model checkpoint not found: {model_path}")
    if not preprocessor_path.is_file():
        raise FileNotFoundError(f"Tabular preprocessor not found: {preprocessor_path}")

    preprocessor = joblib.load(preprocessor_path)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    model = MultimodalSkinNet(
        tabular_dim=int(checkpoint["tabular_dim"]),
        backbone_name=str(checkpoint["backbone_name"]),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Disable in-place activations inside the target layer for PyTorch backward hooks
    target_layer = model.get_gradcam_target_layer()
    for module in target_layer.modules():
        if hasattr(module, "inplace"):
            module.inplace = False

    meta = {
        "epoch": int(checkpoint.get("epoch", -1)),
        "backbone_name": str(checkpoint["backbone_name"]),
        "tabular_dim": int(checkpoint["tabular_dim"]),
        "val_balanced_accuracy": float(checkpoint.get("val_balanced_accuracy", float("nan"))),
    }
    return model, preprocessor, device, meta


def predict_and_explain(
    image: Image.Image,
    age: float,
    sex: str,
    localization: str,
    model: MultimodalSkinNet,
    preprocessor: Any,
    device: torch.device,
    explain_class_idx: int | None = None,
) -> dict[str, Any]:
    """Run multimodal inference and generate Grad-CAM overlay for a single lesion."""
    img_rgb = image.convert("RGB")
    img_resized = img_rgb.resize(IMAGE_SIZE, resample=Image.Resampling.BILINEAR)
    rgb_uint8 = np.asarray(img_resized, dtype=np.uint8)
    rgb_float = rgb_uint8.astype(np.float32) / 255.0

    img_tensor = get_image_transforms(is_train=False)(img_rgb).unsqueeze(0).to(device)

    meta_df = pd.DataFrame(
        [
            {
                "age": float(age),
                "sex": str(sex) if sex is not None else "unknown",
                "localization": (
                    str(localization) if localization is not None else "unknown"
                ),
            }
        ]
    )
    tab_array = np.asarray(preprocessor.transform(meta_df), dtype=np.float32)
    tab_tensor = torch.from_numpy(tab_array).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(img_tensor, tab_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_code = LABEL_CODES[pred_idx]
    pred_name = CLASS_NAMES[pred_code]
    confidence = float(probs[pred_idx])

    target_idx = int(explain_class_idx) if explain_class_idx is not None else pred_idx
    target_code = LABEL_CODES[target_idx]

    wrapper = _GradCAMModelWrapper(model, tab_tensor)
    target_layers = [model.get_gradcam_target_layer()]

    with torch.enable_grad():
        with GradCAM(model=wrapper, target_layers=target_layers) as cam:
            grayscale_cam = cam(
                input_tensor=img_tensor,
                targets=[ClassifierOutputTarget(target_idx)],
            )[0]

    grayscale_cam = np.clip(grayscale_cam.astype(np.float32), 0.0, 1.0)
    cam_overlay_rgb = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    probs_dict = {code: float(probs[idx]) for idx, code in enumerate(LABEL_CODES)}
    risk_tier = (
        "High Risk (Malignant / Pre-Malignant)"
        if pred_code in HIGH_RISK_CODES
        else "Low Risk (Benign)"
    )

    return {
        "pred_idx": pred_idx,
        "pred_code": pred_code,
        "pred_name": pred_name,
        "confidence": confidence,
        "explain_idx": target_idx,
        "explain_code": target_code,
        "explain_name": CLASS_NAMES[target_code],
        "probabilities": probs_dict,
        "risk_tier": risk_tier,
        "melanoma_probability": probs_dict[MELANOMA_CLASS],
        "melanoma_alert": bool(probs_dict[MELANOMA_CLASS] >= 0.20),
        "original_rgb": rgb_uint8,
        "heatmap_grayscale": grayscale_cam,
        "cam_overlay_rgb": cam_overlay_rgb,
    }


def generate_gradcam_examples_figure(
    model: MultimodalSkinNet,
    preprocessor: Any,
    device: torch.device,
    out_path: Path = FIGURES_DIR / "gradcam_clinical_examples.png",
) -> Path:
    """Create a 4x3 Grad-CAM grid for correctly classified held-out test cases."""
    if not SPLITS_CSV.is_file():
        raise FileNotFoundError(f"Splits file missing: {SPLITS_CSV}")

    df = pd.read_csv(SPLITS_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    target_classes = ["mel", "bcc", "akiec", "nv"]

    selected_results: list[tuple[pd.Series, dict[str, Any]]] = []
    for code in target_classes:
        candidates = test_df[test_df["dx"] == code].head(40)
        best_pair: tuple[pd.Series, dict[str, Any]] | None = None
        best_conf = -1.0

        for _, row in candidates.iterrows():
            img_path = PROJECT_ROOT / row["image_path"]
            if not img_path.is_file():
                continue
            age_val = 50.0 if pd.isna(row["age"]) else float(row["age"])
            sex_val = "unknown" if pd.isna(row["sex"]) else str(row["sex"])
            loc_val = (
                "unknown" if pd.isna(row["localization"]) else str(row["localization"])
            )
            with Image.open(img_path) as img:
                res = predict_and_explain(
                    image=img,
                    age=age_val,
                    sex=sex_val,
                    localization=loc_val,
                    model=model,
                    preprocessor=preprocessor,
                    device=device,
                    explain_class_idx=LABEL_TO_IDX[code],
                )
            if res["pred_code"] == code and res["confidence"] > best_conf:
                best_conf = res["confidence"]
                best_pair = (row, res)

        if best_pair is not None:
            selected_results.append(best_pair)

    if not selected_results:
        raise RuntimeError("No matching correctly classified test examples found for Grad-CAM.")

    n_rows = len(selected_results)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 3.25 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (meta_row, res) in enumerate(selected_results):
        age_str = "N/A" if pd.isna(meta_row["age"]) else f"{int(meta_row['age'])}y"
        sex_str = "unknown" if pd.isna(meta_row["sex"]) else str(meta_row["sex"])
        loc_str = (
            "unknown"
            if pd.isna(meta_row["localization"])
            else str(meta_row["localization"])
        )
        gt_name = CLASS_NAMES[str(meta_row["dx"])]

        ax_orig, ax_heat, ax_over = axes[row_idx]
        ax_orig.imshow(res["original_rgb"])
        ax_orig.set_title(
            f"True: {gt_name} ({meta_row['image_id']})\n{age_str} | {sex_str} | {loc_str}",
            fontsize=9.5,
            pad=6,
        )
        ax_orig.axis("off")

        ax_heat.imshow(res["heatmap_grayscale"], cmap="jet", vmin=0.0, vmax=1.0)
        ax_heat.set_title("Grad-CAM Activation Map", fontsize=9.5, pad=6)
        ax_heat.axis("off")

        ax_over.imshow(res["cam_overlay_rgb"])
        ax_over.set_title(
            f"Pred: {res['pred_name']} ({res['confidence'] * 100:.1f}%)",
            fontsize=9.5,
            pad=6,
        )
        ax_over.axis("off")

    fig.suptitle(
        "Multimodal EfficientNet-B0 — Grad-CAM Clinical Explainability (Held-Out Test Set)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved Grad-CAM clinical examples -> {out_path}")
    return out_path


def generate_final_progression_figure(
    out_path: Path = FIGURES_DIR / "final_model_progression.png",
) -> Path:
    """Plot flagship comparison chart from Phase 1 baselines to Phase 2 Multimodal DL."""
    if not BASELINE_RESULTS_CSV.is_file() or not DL_RESULTS_CSV.is_file():
        raise FileNotFoundError(
            "Both outputs/baseline_results.csv and outputs/dl_results.csv are required."
        )

    base_df = pd.read_csv(BASELINE_RESULTS_CSV)
    dl_df = pd.read_csv(DL_RESULTS_CSV)

    stages = [
        (
            "Clinical Metadata\nOnly (LR)",
            base_df[
                (base_df["modality"] == "Metadata Only")
                & (base_df["model"] == "Logistic Regression")
            ].iloc[0],
        ),
        (
            "Handcrafted Image\nOnly (LR)",
            base_df[
                (base_df["modality"] == "Image Features Only")
                & (base_df["model"] == "Logistic Regression")
            ].iloc[0],
        ),
        (
            "Classical Multimodal\nFusion (LR)",
            base_df[
                (base_df["modality"] == "Multimodal Fusion")
                & (base_df["model"] == "Logistic Regression")
            ].iloc[0],
        ),
        (
            "Multimodal\nEfficientNet-B0 + MLP",
            dl_df.iloc[0],
        ),
    ]

    labels = [name for name, _ in stages]
    metrics = [
        ("balanced_accuracy", "Balanced Accuracy", "#264653"),
        ("macro_f1", "Macro F1-Score", "#2a9d8f"),
        ("macro_roc_auc", "Macro ROC-AUC", "#e9c46a"),
        ("accuracy", "Overall Accuracy", "#e76f51"),
    ]

    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12.2, 6.0))
    for idx, (col, title, color) in enumerate(metrics):
        values = [float(row[col]) for _, row in stages]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=title, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if idx == 0 else "normal",
            )

    ax.set_ylabel("Score (Held-Out Test Set, n=2,004)", fontsize=10.5)
    ax.set_title(
        "Model Progression Across Leakage-Free HAM10000 Lesion Splits",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=4, frameon=True, fontsize=9.3)

    # Highlight the +13.2 pp Balanced Accuracy gain over best Phase 1 baseline
    p1_bal = float(stages[2][1]["balanced_accuracy"])
    p2_bal = float(stages[3][1]["balanced_accuracy"])
    gain_pp = (p2_bal - p1_bal) * 100.0
    ax.annotate(
        f"+{gain_pp:.1f} pp\nBalanced Acc",
        xy=(3 - 1.5 * width, p2_bal + 0.055),
        xytext=(2.55, 0.98),
        fontsize=8.5,
        color="#1d3557",
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f1faee", ec="#264653", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#264653", lw=1.1),
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved model progression figure -> {out_path}")
    return out_path


def main() -> None:
    model, preprocessor, device, meta = load_inference_artifacts()
    print(
        f"Loaded {meta['backbone_name']} (Epoch {meta['epoch']}, "
        f"val_bal_acc={meta['val_balanced_accuracy']:.4f}) on {device}"
    )
    generate_gradcam_examples_figure(model, preprocessor, device)
    generate_final_progression_figure()


if __name__ == "__main__":
    main()
