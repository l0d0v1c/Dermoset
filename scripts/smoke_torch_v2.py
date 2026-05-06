"""End-to-end PyTorch CUDA smoke test on the dermoset 8-class pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.data.dataset_v2 import (
    DermosetDataset,
    build_train_transforms,
    compute_class_weights,
    load_split_manifest,
)
from src.data.taxonomy_v2 import CLASS_NAMES, CRITICAL_INDICES, NUM_CLASSES
from src.models.classifier_torch_v2 import DermosetClassifier
from src.training.trainer_torch_v2 import build_class_weights_t, get_device, make_autocast_ctx


def main() -> None:
    device = get_device()
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"CUDA: {torch.cuda.get_device_name(0)}, mem total {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    parquet = Path("/workspace/dermoset/manifests/dermoset_v1.parquet")
    root = Path("/workspace/dermoset")

    print("[1] Load val manifest ...", flush=True)
    val_m = load_split_manifest(parquet, "val")
    print(f"  {len(val_m)} samples", flush=True)

    print("[2] Build dataset + loader (bs=4, no workers) ...", flush=True)
    ds = DermosetDataset(val_m, root, transforms=build_train_transforms(518))
    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2)
    batch = next(iter(loader))
    print(f"  image: {tuple(batch['image'].shape)}, dtype: {batch['image'].dtype}, label: {batch['label'].tolist()}", flush=True)

    print("[3] Build model (DINOv2-Base, 8 classes) ...", flush=True)
    t0 = time.time()
    model = DermosetClassifier(num_classes=NUM_CLASSES, pretrained=True, img_size=518).to(device)
    print(f"  loaded in {time.time()-t0:.1f}s, total params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    print("[4] Class weights ...", flush=True)
    train_m = load_split_manifest(parquet, "train")
    w = build_class_weights_t(train_m, critical_boost=1.5).to(device)
    print(f"  weights: {w.cpu().tolist()}", flush=True)

    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    autocast = make_autocast_ctx(device, enabled=True)

    print("[5] Phase 1 — head only fwd+bwd+update ...", flush=True)
    model.freeze_backbone()
    print(f"  trainable: {model.trainable_parameter_count():,}", flush=True)
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    x = batch["image"].to(device)
    y = batch["label"].to(device)
    t0 = time.time()
    with autocast():
        logits = model(x)
        loss = criterion(logits, y)
    loss.backward()
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  loss = {float(loss):.4f}, fwd+bwd+update {time.time()-t0:.2f}s", flush=True)

    print("[6] Phase 2 — full backbone fwd+bwd+update ...", flush=True)
    model.unfreeze_backbone()
    print(f"  trainable: {model.trainable_parameter_count():,}", flush=True)
    opt = AdamW(model.parameters(), lr=5e-6)
    t0 = time.time()
    with autocast():
        logits = model(x)
        loss = criterion(logits, y)
    loss.backward()
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  loss = {float(loss):.4f}, fwd+bwd+update {time.time()-t0:.2f}s", flush=True)

    print("[7] Bigger batch fwd+bwd timing (bs=64) ...", flush=True)
    big_loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=4)
    big_batch = next(iter(big_loader))
    bx = big_batch["image"].to(device)
    by = big_batch["label"].to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with autocast():
        logits = model(bx)
        loss = criterion(logits, by)
    loss.backward()
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  bs=64 fwd+bwd+update: {time.time()-t0:.2f}s, samples/s = {64/(time.time()-t0):.1f}", flush=True)

    if device.type == "cuda":
        print(f"\nGPU memory after: {torch.cuda.memory_allocated()/1e9:.2f} GB allocated, {torch.cuda.max_memory_allocated()/1e9:.2f} GB peak", flush=True)

    print("\nSMOKE TEST OK", flush=True)


if __name__ == "__main__":
    main()
