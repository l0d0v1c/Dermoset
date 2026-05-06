"""PyTorch DINOv2-Base classifier for the dermoset 8-class task.

Loads the timm port of DINOv2-Base (`vit_base_patch14_dinov2.lvd142m`) and attaches
a fresh Linear head. Designed to run on CUDA (A100) with bf16 autocast.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from src.data.taxonomy_v2 import NUM_CLASSES

DEFAULT_BACKBONE = "vit_base_patch14_dinov2.lvd142m"


class DermosetClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.4,
        pretrained: bool = True,
        img_size: int = 518,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        # timm DINOv2 supports flexible input size via dynamic_img_size=True (interpolates pos emb).
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,                # remove ImageNet head (DINOv2 has none anyway)
            global_pool="token",          # DINOv2 was trained with CLS-token pooling
            dynamic_img_size=True,
            img_size=img_size,
        )
        in_features = self.backbone.num_features  # 768 for Base

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
