"""Train and evaluate the Multimodal Deep Learning model on HAM10000."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_ml import (  # noqa: E402
    evaluate_predictions,
    plot_confusion_matrix_fig,
)
from src.config import (  # noqa: E402
    BASELINE_RESULTS_CSV,
    FIGURES_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
)
from src.multimodal_dataset import create_dataloaders  # noqa: E402
from src.multimodal_model import MultimodalSkinNet  # noqa: E402

MODELS_DIR = OUTPUTS_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_multimodal_model.pt"
PREPROCESSOR_PATH = MODELS_DIR / "tabular_preprocessor.joblib"
DL_RESULTS_CSV = OUTPUTS_DIR / "dl_results.csv"


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: MultimodalSkinNet,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    epoch_idx: int,
    total_epochs: int,
) -> float:
    """Run one training epoch over the train split with optional AMP."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch_idx:02d}/{total_epochs:02d} [Train]",
        leave=False,
    )
    for images, tabular, labels in pbar:
        images = images.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images, tabular)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_split(
    model: MultimodalSkinNet,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the model without gradients on the validation or test split."""
    model.eval()
    running_loss = 0.0
    total_samples = 0

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_prob: list[np.ndarray] = []

    for images, tabular, labels in loader:
        images = images.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images, tabular)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)

        preds = probs.argmax(dim=1)
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        all_true.append(labels.cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_prob.append(probs.float().cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)
    metrics = evaluate_predictions(y_true, y_pred, y_prob)
    avg_loss = running_loss / max(total_samples, 1)
    return avg_loss, metrics, y_true, y_pred, y_prob


def plot_training_curves(history_df: pd.DataFrame, out_path: Path) -> None:
    """Plot training/validation loss and clinical validation metrics per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Weighted Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(
        history_df["epoch"],
        history_df["val_balanced_accuracy"],
        marker="o",
        color="#2a9d8f",
        label="Val Balanced Accuracy",
    )
    axes[1].plot(
        history_df["epoch"],
        history_df["val_macro_f1"],
        marker="s",
        color="#264653",
        label="Val Macro F1",
    )
    axes[1].plot(
        history_df["epoch"],
        history_df["val_melanoma_recall"],
        marker="^",
        color="#e76f51",
        label="Val Melanoma Recall",
    )
    axes[1].set_title("Validation Clinical Metrics Across Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multimodal Deep Learning Skin Cancer Net.")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--backbone", type=str, default="efficientnet_b0", help="timm backbone.")
    args = parser.parse_args()

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Using device: {device} (Mixed Precision AMP={use_amp})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    loaders, preprocessor, class_weights, tabular_dim = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"Saved tabular preprocessor -> {PREPROCESSOR_PATH}")

    print(
        f"Initializing MultimodalSkinNet ({args.backbone}) "
        "[downloads ~21 MB pretrained weights on first run]..."
    )
    model = MultimodalSkinNet(
        tabular_dim=tabular_dim,
        backbone_name=args.backbone,
        pretrained=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    # Lower LR for pretrained CNN backbone and higher LR for new fusion heads
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 1e-4},
            {"params": model.tabular_mlp.parameters(), "lr": 5e-4},
            {"params": model.classifier.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, float | int]] = []
    best_val_bal_acc = -1.0
    best_epoch = -1
    start_time = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            epoch_idx=epoch,
            total_epochs=args.epochs,
        )
        val_loss, val_metrics, _, _, _ = evaluate_split(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step()

        is_best = val_metrics["balanced_accuracy"] > best_val_bal_acc
        marker = " *BEST*" if is_best else ""
        if is_best:
            best_val_bal_acc = float(val_metrics["balanced_accuracy"])
            best_epoch = int(epoch)
            torch.save(
                {
                    "epoch": best_epoch,
                    "backbone_name": args.backbone,
                    "tabular_dim": int(tabular_dim),
                    "val_balanced_accuracy": best_val_bal_acc,
                    "model_state_dict": model.state_dict(),
                },
                BEST_MODEL_PATH,
            )

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_mel_recall={val_metrics['melanoma_recall']:.4f}{marker}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_macro_roc_auc": val_metrics["macro_roc_auc"],
                "val_melanoma_recall": val_metrics["melanoma_recall"],
            }
        )

    elapsed_min = (time.monotonic() - start_time) / 60.0
    print(
        f"\nTraining finished in {elapsed_min:.2f} min. "
        f"Best Val Balanced Accuracy: {best_val_bal_acc:.4f} (Epoch {best_epoch})"
    )

    history_df = pd.DataFrame(history)
    plot_training_curves(history_df, FIGURES_DIR / "dl_training_curves.png")

    # Final evaluation of the best checkpoint on the held-out test set
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, test_metrics, y_true, y_pred, _ = evaluate_split(
        model=model,
        loader=loaders["test"],
        criterion=criterion,
        device=device,
        use_amp=use_amp,
    )

    dl_row = {
        "modality": "Multimodal Deep Learning",
        "model": f"EfficientNet-B0 + Clinical MLP (Epoch {best_epoch})",
        **test_metrics,
    }
    dl_df = pd.DataFrame([dl_row])
    dl_df.to_csv(DL_RESULTS_CSV, index=False)

    plot_confusion_matrix_fig(
        y_true,
        y_pred,
        f"Normalized Confusion Matrix — Multimodal EfficientNet-B0 (Epoch {best_epoch})",
        FIGURES_DIR / "dl_confusion_matrix.png",
    )

    print("\n=== Phase 2 Held-Out Test Set Results ===")
    print(dl_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if BASELINE_RESULTS_CSV.is_file():
        base_df = pd.read_csv(BASELINE_RESULTS_CSV)
        best_p1 = base_df.sort_values("balanced_accuracy", ascending=False).iloc[0]
        gain = (test_metrics["balanced_accuracy"] - best_p1["balanced_accuracy"]) * 100.0
        print(
            f"\nComparison vs Best Phase 1 ({best_p1['modality']} - {best_p1['model']}):\n"
            f"  Phase 1 Balanced Accuracy: {best_p1['balanced_accuracy']:.4f}\n"
            f"  Phase 2 Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f} "
            f"({gain:+.2f} percentage points)"
        )


if __name__ == "__main__":
    main()
