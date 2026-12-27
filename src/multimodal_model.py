"""Multimodal Deep Learning architecture fusing CNN visual features and clinical MLP."""

from __future__ import annotations

import sys
from pathlib import Path
import timm
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_CODES  # noqa: E402


class MultimodalSkinNet(nn.Module):
    """Fuses a timm CNN image backbone with a clinical metadata MLP."""

    def __init__(
        self,
        tabular_dim: int,
        num_classes: int = len(LABEL_CODES),
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name

        # 1. Image branch: drop classification head (num_classes=0) for 1280-D embeddings
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        image_feat_dim: int = self.backbone.num_features

        # 2. Clinical metadata branch: project encoded patient attributes to 64-D
        tabular_hidden_dim = 64
        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_dim, tabular_hidden_dim),
            nn.BatchNorm1d(tabular_hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(tabular_hidden_dim, tabular_hidden_dim),
            nn.BatchNorm1d(tabular_hidden_dim),
            nn.SiLU(),
        )

        # 3. Multimodal fusion head (1280 + 64 = 1344) -> 7 lesion classes
        fusion_dim = image_feat_dim + tabular_hidden_dim
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final spatial convolutional activation layer for Grad-CAM."""
        if hasattr(self.backbone, "bn2"):
            return self.backbone.bn2
        if hasattr(self.backbone, "conv_head"):
            return self.backbone.conv_head
        raise AttributeError(
            f"Grad-CAM target layer not configured for backbone '{self.backbone_name}'."
        )

    def forward(self, images: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        """Forward pass combining dermoscopic image features and clinical metadata."""
        img_feats = self.backbone(images)
        tab_feats = self.tabular_mlp(tabular)
        fused = torch.cat([img_feats, tab_feats], dim=1)
        logits = self.classifier(fused)
        return logits


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalSkinNet(tabular_dim=19, pretrained=False).to(device)
    model.eval()

    dummy_images = torch.randn(8, 3, 224, 224, device=device)
    dummy_tabular = torch.randn(8, 19, device=device)

    with torch.no_grad():
        out_logits = model(dummy_images, dummy_tabular)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device used:          {device}")
    print(f"Trainable parameters: {total_params:,}")
    print(f"Output logits shape:  {tuple(out_logits.shape)}")
    print(f"Grad-CAM layer type:  {type(model.get_gradcam_target_layer()).__name__}")
