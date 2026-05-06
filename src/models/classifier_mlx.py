"""DINOv2-Large backbone (mlx-image) wrapped for 7-class skin lesion classification in MLX.

mlx-image's `create_model("vit_large_patch14_518.dinov2", num_classes=N)` already replaces
the head with a fresh Linear(N). We just expose a small façade with freeze/unfreeze APIs and
a head-only optimization helper.
"""

from __future__ import annotations

from typing import Iterable

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlxim.model import create_model

from src.data.taxonomy import NUM_CLASSES

# Default backbone: DINOv2-Large at native 518 patch14 resolution.
DEFAULT_BACKBONE = "vit_large_patch14_518.dinov2"


def build_model(
    backbone_name: str = DEFAULT_BACKBONE,
    num_classes: int = NUM_CLASSES,
    dtype: mx.Dtype | None = mx.bfloat16,
) -> nn.Module:
    """Create the model with a fresh classification head and optionally cast to bf16.

    Some mlx-image variants (e.g. DINOv2-Base) silently ignore `num_classes` and leave the
    head as `nn.Identity`. We detect that and attach a proper Linear head ourselves so that
    `model.heads` always contains real trainable params.
    """
    model = create_model(backbone_name, num_classes=num_classes)

    needs_manual_head = (
        not hasattr(model, "heads")
        or isinstance(model.heads, nn.Identity)
        or getattr(model, "num_classes", num_classes) != num_classes
    )
    if needs_manual_head:
        feat_dim = int(getattr(model, "hidden_dim", 768))
        # Mirror mlx-image's `Sequential(Linear)` layout so freeze/unfreeze keys remain
        # `heads.layers.0.weight` / `heads.layers.0.bias`.
        model.heads = nn.Sequential(nn.Linear(feat_dim, num_classes))
        model.num_classes = num_classes

    if dtype is not None:
        model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Count parameters (size = number of scalar values).

    `trainable_only=True` honours `mlx.nn.Module.freeze()` flags by inspecting
    `trainable_parameters()`.
    """
    if trainable_only:
        params = model.trainable_parameters()
    else:
        params = model.parameters()
    return sum(v.size for _, v in tree_flatten(params))


def head_keys(model: nn.Module) -> list[str]:
    """Return the parameter keys belonging to the classification head.

    mlx-image's ViT exposes the head as `model.heads` (a Sequential), so its parameters live
    under keys starting with `"heads."` in the flattened parameter tree.
    """
    keys = [k for k, _ in tree_flatten(model.parameters())]
    return [k for k in keys if k.startswith("heads.")]


def freeze_backbone(model: nn.Module) -> None:
    """Freeze everything except the classification head."""
    model.freeze()
    if hasattr(model, "heads"):
        model.heads.unfreeze()


def unfreeze_all(model: nn.Module) -> None:
    model.unfreeze()
