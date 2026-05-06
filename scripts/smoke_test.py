"""Quick end-to-end check: load a sample, run a forward pass on MPS in 1024."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.data.dataset import SkinLesionDataset, build_eval_transforms
from src.models.classifier import SkinLesionClassifier
from src.training.trainer import get_device, make_autocast_ctx


def main() -> None:
    device = get_device()
    print(f"Device: {device}", flush=True)

    ds = SkinLesionDataset("data/metadata/splits/val.csv", transforms=build_eval_transforms(1024))
    print(f"Dataset size: {len(ds)}", flush=True)

    t0 = time.time()
    sample = ds[0]
    print(
        f"Sample image shape: {tuple(sample['image'].shape)}, label: {int(sample['label'])}, "
        f"load time: {time.time() - t0:.2f}s",
        flush=True,
    )

    print("Loading model with pretrained weights...", flush=True)
    t0 = time.time()
    model = SkinLesionClassifier(pretrained=True).to(device)
    model.eval()
    print(
        f"Model loaded in {time.time() - t0:.1f}s, trainable params: {model.trainable_parameter_count():,}",
        flush=True,
    )

    autocast_ctx = make_autocast_ctx(device, enabled=True)

    with torch.no_grad():
        x = sample["image"].unsqueeze(0).to(device)
        with autocast_ctx():
            t0 = time.time()
            out = model(x)
            if device.type == "mps":
                torch.mps.synchronize()
            print(
                f"Single fwd pass: out={tuple(out.shape)} dtype={out.dtype}, time={time.time() - t0:.2f}s",
                flush=True,
            )

    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)
    batch = next(iter(loader))
    print(f"Batch image shape: {tuple(batch['image'].shape)}", flush=True)
    with torch.no_grad():
        with autocast_ctx():
            t0 = time.time()
            out = model(batch["image"].to(device))
            if device.type == "mps":
                torch.mps.synchronize()
            print(
                f"Batch fwd pass (bs=4 @ 1024²): out={tuple(out.shape)}, time={time.time() - t0:.2f}s",
                flush=True,
            )

    print("SMOKE TEST OK", flush=True)


if __name__ == "__main__":
    main()
