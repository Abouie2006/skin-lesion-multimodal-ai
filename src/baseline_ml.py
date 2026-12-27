"""Leakage-free classical ML ablation study and medical evaluation metrics."""

from __future__ import annotations

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BASELINE_RESULTS_CSV,
    CLASS_NAMES,
    CLINICAL_CATEGORICAL_FEATURES,
    CLINICAL_NUMERIC_FEATURES,
    FIGURES_DIR,
    LABEL_CODES,
    MELANOMA_IDX,
    OUTPUTS_DIR,
    RANDOM_SEED,
    SPLITS_CSV,
)
from src.image_features import (  # noqa: E402
    HANDCRAFTED_FEATURE_COLUMNS,
    extract_all_features,
)


def build_preprocessor(modality: str) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for the requested modality."""
    transformers = []

    if modality in {"Metadata Only", "Multimodal Fusion"}:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("clinical_num", num_pipe, CLINICAL_NUMERIC_FEATURES))
        transformers.append(("clinical_cat", cat_pipe, CLINICAL_CATEGORICAL_FEATURES))

    if modality in {"Image Features Only", "Multimodal Fusion"}:
        img_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("image_feats", img_pipe, HANDCRAFTED_FEATURE_COLUMNS))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, float]:
    """Compute clinically meaningful multiclass metrics for imbalanced data."""
    per_class_recall = recall_score(
        y_true, y_pred, labels=list(range(len(LABEL_CODES))), average=None, zero_division=0
    )
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_roc_auc": float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        ),
        "melanoma_recall": float(per_class_recall[MELANOMA_IDX]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def plot_ablation_metrics(results_df: pd.DataFrame, out_path: Path) -> None:
    """Plot a grouped bar chart comparing ablation modalities and models."""
    metrics = [
        ("balanced_accuracy", "Balanced Accuracy"),
        ("macro_f1", "Macro F1"),
        ("macro_roc_auc", "Macro ROC-AUC"),
        ("melanoma_recall", "Melanoma Recall"),
    ]
    labels = [
        f"{row.modality}\n({row.model})" for row in results_df.itertuples(index=False)
    ]
    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(13, 6))
    colors = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    for idx, (col, title) in enumerate(metrics):
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, results_df[col], width, label=title, color=colors[idx])
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Score (Held-Out Test Set)")
    ax.set_title("Classical Baseline Ablation Study (Leakage-Free Lesion Split)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix_fig(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path
) -> None:
    """Plot row-normalized confusion matrix with clinical lesion names."""
    cm = confusion_matrix(
        y_true, y_pred, labels=list(range(len(LABEL_CODES))), normalize="true"
    )
    display_labels = [f"{code}\n({CLASS_NAMES[code].split()[0]})" for code in LABEL_CODES]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=True)
    ax.set_title(title, fontsize=11, pad=12)
    plt.xticks(rotation=25, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_feature_importance_fig(
    pipeline: Pipeline, out_path: Path, top_k: int = 15
) -> None:
    """Plot top-k feature importances from the multimodal Random Forest pipeline."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf: RandomForestClassifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.split("__", 1)[-1] for name in feature_names
    ]

    imp_df = (
        pd.DataFrame({"feature": clean_names, "importance": clf.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(top_k)
    )

    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="#2a9d8f")
    ax.set_xlabel("Gini Feature Importance")
    ax.set_title("Top 15 Features — Multimodal Random Forest (No Data Leakage)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_ablation_study() -> pd.DataFrame:
    """Train and evaluate all classical baseline models strictly on train -> test."""
    splits_df = pd.read_csv(SPLITS_CSV)
    features_df = extract_all_features(force=False)
    df = splits_df.merge(features_df, on="image_id", how="inner")
    assert len(df) == 10015, f"Expected 10015 merged rows, got {len(df)}"

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    y_train = train_df["label_idx"].to_numpy()
    y_test = test_df["label_idx"].to_numpy()

    modalities = ["Metadata Only", "Image Features Only", "Multimodal Fusion"]
    model_factories = {
        "Logistic Regression": lambda: LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    rows: list[dict[str, object]] = []
    best_macro_f1 = -1.0
    best_label = ""
    best_preds: np.ndarray | None = None
    multimodal_rf_pipeline: Pipeline | None = None

    for modality in modalities:
        for model_name, make_clf in model_factories.items():
            pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(modality)),
                    ("classifier", make_clf()),
                ]
            )
            pipe.fit(train_df, y_train)
            y_pred = pipe.predict(test_df)
            y_prob = pipe.predict_proba(test_df)

            metrics = evaluate_predictions(y_test, y_pred, y_prob)
            row = {"modality": modality, "model": model_name, **metrics}
            rows.append(row)

            if metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = metrics["macro_f1"]
                best_label = f"{modality} — {model_name}"
                best_preds = y_pred

            if modality == "Multimodal Fusion" and model_name == "Random Forest":
                multimodal_rf_pipeline = pipe

    results_df = pd.DataFrame(rows)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(BASELINE_RESULTS_CSV, index=False)

    plot_ablation_metrics(results_df, FIGURES_DIR / "baseline_ablation_metrics.png")
    assert best_preds is not None
    plot_confusion_matrix_fig(
        y_test,
        best_preds,
        f"Normalized Confusion Matrix ({best_label})",
        FIGURES_DIR / "baseline_confusion_matrix.png",
    )
    assert multimodal_rf_pipeline is not None
    plot_feature_importance_fig(
        multimodal_rf_pipeline, FIGURES_DIR / "baseline_feature_importance.png"
    )

    print("\n=== Classical Baseline Ablation Results (Held-Out Test Set) ===")
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved metrics to: {BASELINE_RESULTS_CSV}")
    print(f"Saved figures to: {FIGURES_DIR}")
    return results_df


if __name__ == "__main__":
    run_ablation_study()
