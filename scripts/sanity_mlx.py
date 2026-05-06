"""End-to-end sanity check for the MLX training pipeline.

Loads 1 batch from the val split, performs fwd+bwd, optimizer step, save & reload checkpoint.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.data.dataset import SkinLesionDataset, build_train_transforms, compute_class_weights
from src.data.taxonomy import NUM_CLASSES, CRITICAL_INDICES
from src.models.classifier_mlx import build_model, count_params, freeze_backbone, unfreeze_all
from src.training.trainer_mlx import (
    build_class_weights,
    load_checkpoint,
    make_loss_fn,
    save_checkpoint,
    torch_labels_to_mx,
    torch_nchw_to_mx_nhwc,
)


def main() -> None:
    print("[1] Building model (DINOv2-L bf16) ...")
    t0 = time.time()
    model = build_model(dtype=mx.bfloat16)
    print(f"  params: {count_params(model):,}, time {time.time()-t0:.1f}s")

    print("[2] Class weights ...")
    train_manifest = pd.read_csv("data/metadata/splits/train.csv")
    class_w = build_class_weights(train_manifest, critical_boost=1.5)
    print(f"  weights: {np.asarray(class_w).tolist()}")

    print("[3] Loss fn + value_and_grad + compile ...")
    loss_fn = make_loss_fn(model, class_w, label_smoothing=0.05)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    loss_and_grad = mx.compile(loss_and_grad)

    print("[4] Phase 1 — freeze backbone, train head only ...")
    freeze_backbone(model)
    trainable = count_params(model, trainable_only=True)
    print(f"  trainable: {trainable}")
    assert trainable == 7175, f"expected 7175 trainable head params, got {trainable}"

    optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=1e-4)

    print("[5] Loading 1 batch from val split (image_size=518, bs=4) ...")
    val_ds = SkinLesionDataset("data/metadata/splits/val.csv", transforms=build_train_transforms(518))
    loader = DataLoader(val_ds, batch_size=4, shuffle=True, num_workers=2)
    batch = next(iter(loader))
    print(f"  image: {tuple(batch['image'].shape)}, label: {batch['label'].tolist()}")

    print("[6] Convert to mx (NHWC bf16) + first fwd+bwd (compile) ...")
    x = torch_nchw_to_mx_nhwc(batch["image"], mx.bfloat16)
    y = torch_labels_to_mx(batch["label"])
    print(f"  mx x shape: {x.shape}, y shape: {y.shape}")

    t0 = time.time()
    loss_v, grads = loss_and_grad(x, y)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss_v)
    print(f"  loss = {float(loss_v):.4f}, time {time.time()-t0:.2f}s (incl. compile)")

    print("[7] Second pass (compiled, head only) ...")
    t0 = time.time()
    loss_v, grads = loss_and_grad(x, y)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss_v)
    print(f"  loss = {float(loss_v):.4f}, time {time.time()-t0:.2f}s")

    print("[8] Save / load checkpoint roundtrip ...")
    ckpt = Path("models/mlx_pilot/sanity_check")
    save_checkpoint(model, ckpt, {"sanity": True})

    fresh = build_model(dtype=mx.bfloat16)
    load_checkpoint(fresh, ckpt)
    print(f"  saved + loaded {ckpt}.safetensors")

    print("[9] Phase 2 — unfreeze, single fwd+bwd ...")
    unfreeze_all(model)
    print(f"  trainable: {count_params(model, trainable_only=True):,}")
    optimizer = optim.AdamW(learning_rate=1e-5, weight_decay=1e-4)
    # Re-create compiled fn now that more params are trainable
    loss_and_grad2 = mx.compile(nn.value_and_grad(model, loss_fn))
    t0 = time.time()
    loss_v, grads = loss_and_grad2(x, y)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss_v)
    print(f"  loss = {float(loss_v):.4f}, fwd+bwd+update time {time.time()-t0:.2f}s (incl. compile)")

    t0 = time.time()
    loss_v, grads = loss_and_grad2(x, y)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss_v)
    print(f"  steady-state full-backbone fwd+bwd+update: {time.time()-t0:.2f}s")

    print("\nSANITY CHECK OK")


if __name__ == "__main__":
    main()
