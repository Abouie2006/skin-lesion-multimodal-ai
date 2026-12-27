"""Multimodal PyTorch Dataset combining dermoscopic images and clinical metadata."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLINICAL_CATEGORICAL_FEATURES,
    CLINICAL_NUMERIC_FEATURES,
    IMAGE_SIZE,
    LABEL_CODES,
    SPLITS_CSV,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_tabular_preprocessor() -> ColumnTransformer:
    """Fit-on-train clinical metadata preprocessor (age, sex, localization)."""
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
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, CLINICAL_NUMERIC_FEATURES),
            ("cat", cat_pipe, CLINICAL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_image_transforms(is_train: bool) -> transforms.Compose:
    """Dermoscopic image transforms (augmentations only on training split)."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize(IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class SkinLesionMultimodalDataset(Dataset):
    """Returns (image_tensor, tabular_tensor, label_tensor) for each lesion sample."""

    def __init__(
        self,
        df: pd.DataFrame,
        tabular_features: np.ndarray,
        is_train: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tabular = tabular_features.astype(np.float32)
        self.labels = self.df["label_idx"].to_numpy(dtype=np.int64)
        self.image_paths = [PROJECT_ROOT / p for p in self.df["image_path"]]
        self.transform = get_image_transforms(is_train=is_train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as img:
            img_rgb = img.convert("RGB")
            image_tensor = self.transform(img_rgb)

        tabular_tensor = torch.from_numpy(self.tabular[idx])
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        return image_tensor, tabular_tensor, label_tensor


def create_dataloaders(
    batch_size: int = 32,
    num_workers: int = 2,
) -> tuple[dict[str, DataLoader], ColumnTransformer, torch.Tensor, int]:
    """Build leakage-free train/val/test DataLoaders and balanced class weights."""
    df = pd.read_csv(SPLITS_CSV)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    preprocessor = build_tabular_preprocessor()
    X_train_tab = preprocessor.fit_transform(train_df)
    X_val_tab = preprocessor.transform(val_df)
    X_test_tab = preprocessor.transform(test_df)

    tabular_dim = X_train_tab.shape[1]

    y_train = train_df["label_idx"].to_numpy()
    classes = np.arange(len(LABEL_CODES))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = torch.tensor(weights, dtype=torch.float32)

    datasets = {
        "train": SkinLesionMultimodalDataset(train_df, X_train_tab, is_train=True),
        "val": SkinLesionMultimodalDataset(val_df, X_val_tab, is_train=False),
        "test": SkinLesionMultimodalDataset(test_df, X_test_tab, is_train=False),
    }

    use_pin_memory = torch.cuda.is_available()
    loaders = {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=use_pin_memory,
        )
        for split, ds in datasets.items()
    }

    return loaders, preprocessor, class_weights, tabular_dim


if __name__ == "__main__":
    loaders, preprocessor, class_weights, tabular_dim = create_dataloaders(
        batch_size=16, num_workers=0
    )
    images, tabular, labels = next(iter(loaders["train"]))
    print(f"Tabular feature dimension: {tabular_dim}")
    print(f"Image batch shape:   {tuple(images.shape)} | dtype={images.dtype}")
    print(f"Tabular batch shape: {tuple(tabular.shape)} | dtype={tabular.dtype}")
    print(f"Labels batch shape:  {tuple(labels.shape)} | dtype={labels.dtype}")
    print("Class weights:", [round(w, 3) for w in class_weights.tolist()])
