"""EfficientNet-B7 backbone (timm) + classification head for 7-class skin lesion typing."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from src.data.taxonomy import NUM_CLASSES


class SkinLesionClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str = "tf_efficientnet_b7.ns_jft_in1k",
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.4,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        in_features = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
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

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Enable gradient checkpointing on the timm backbone — trades ~25% extra compute
        for a ~3-4× reduction in activation memory during backprop."""
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(enable)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
