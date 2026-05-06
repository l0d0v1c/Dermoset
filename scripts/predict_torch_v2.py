"""Predict the lesion class for one or more images using a trained PyTorch checkpoint.

Mirrors predict_mlx.py but uses the dermoset 8-class taxonomy and PyTorch backbones.

Features:
- Per-image prediction (default).
- Multi-image fusion (`--fuse`): average probabilities across images of the same lesion.
- Test-time augmentation (`--tta` 1-8): N forward passes on flipped/rotated copies.
- Shannon entropy uncertainty score + clinical recommendation.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch

from src.data.dataset_v2 import build_eval_transforms
from src.data.taxonomy_v2 import (
    CLASS_NAMES,
    CRITICAL_CLASSES,
    LABELS_FR,
    NUM_CLASSES,
)
from src.models.classifier_torch_v2 import DermosetClassifier
from src.training.trainer_torch_v2 import get_device, make_autocast_ctx

MAX_ENTROPY = math.log(NUM_CLASSES)  # log(8) ≈ 2.079 nats


def softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def entropy_nats(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


TTA_OPS = {
    "identity": lambda im: im,
    "hflip": lambda im: im[:, ::-1, :].copy(),
    "vflip": lambda im: im[::-1, :, :].copy(),
    "rot90": lambda im: np.rot90(im, k=1).copy(),
    "rot180": lambda im: np.rot90(im, k=2).copy(),
    "rot270": lambda im: np.rot90(im, k=3).copy(),
    "hflip_rot90": lambda im: np.rot90(im[:, ::-1, :], k=1).copy(),
    "vflip_rot90": lambda im: np.rot90(im[::-1, :, :], k=1).copy(),
}


def predict_image_probs(model, image_path: Path, transform, device, autocast_ctx, tta: int = 1) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = transform(image=img)
    img_t = out["image"]  # (C, H, W)
    arr = img_t.permute(1, 2, 0).contiguous().numpy()  # (H, W, C)

    n_aug = max(1, min(tta, len(TTA_OPS)))
    op_keys = list(TTA_OPS.keys())[:n_aug]

    probs_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
    with torch.no_grad():
        for key in op_keys:
            aug = TTA_OPS[key](arr)
            x = torch.from_numpy(aug).permute(2, 0, 1).unsqueeze(0).to(device).float()
            with autocast_ctx():
                logits = model(x)
            logits = logits.float().cpu().numpy()
            probs_sum += softmax(logits)[0]
    return probs_sum / n_aug


def recommend(top_class: str, top_prob: float, entropy: float, critical_top3_prob: float) -> str:
    high_uncertainty = entropy > 1.4  # ≈ 67% du max pour 8 classes
    if top_class in CRITICAL_CLASSES and top_prob >= 0.5:
        return "🔴 Suspicion forte de classe critique → consultation dermatologique en urgence"
    if critical_top3_prob >= 0.5:
        return "🟠 Classe critique dans le top-3 → biopsie / avis spécialisé recommandé"
    if high_uncertainty:
        return "🟡 Diagnostic incertain (entropie élevée) → avis spécialisé requis"
    if top_class in CRITICAL_CLASSES:
        return "🟠 Classe critique probable → consultation dermatologique"
    return "🟢 Lésion probablement bénigne → suivi de routine"


def render_prediction(label: str, probs: np.ndarray) -> dict:
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_class = CLASS_NAMES[top_idx]
    ent = entropy_nats(probs)
    critical_top3_prob = sum(
        float(probs[int(i)]) for i in order[:3] if CLASS_NAMES[int(i)] in CRITICAL_CLASSES
    )
    rec = recommend(top_class, float(probs[top_idx]), ent, critical_top3_prob)

    print(f"\n=== {label} ===")
    print(f"  Predicted    : {top_class} — {LABELS_FR[top_class]}")
    print(f"  Confidence   : {float(probs[top_idx]):.3f}")
    print(f"  Critical     : {'YES' if top_class in CRITICAL_CLASSES else 'no'}")
    print(f"  Entropy      : {ent:.3f} / {MAX_ENTROPY:.3f} nats  ({ent/MAX_ENTROPY*100:.1f}% of max)")
    print(f"  Top-3:")
    for i in order[:3]:
        c = CLASS_NAMES[int(i)]
        mark = " ⚠" if c in CRITICAL_CLASSES else "  "
        print(f"    {mark} {c:5s} ({LABELS_FR[c]:46s}) : {float(probs[int(i)]):.3f}")
    print(f"  All probs:")
    for i in order:
        c = CLASS_NAMES[int(i)]
        print(f"      {c:5s}: {float(probs[int(i)]):.4f}")
    print(f"  Recommendation: {rec}")
    return {
        "predicted_class": top_class,
        "predicted_label_fr": LABELS_FR[top_class],
        "confidence": float(probs[top_idx]),
        "entropy_nats": ent,
        "is_critical": top_class in CRITICAL_CLASSES,
        "critical_top3_prob": critical_top3_prob,
        "recommendation": rec,
        "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    p.add_argument("--image-size", type=int, default=518)
    p.add_argument("--tta", type=int, default=1)
    p.add_argument("--fuse", action="store_true")
    p.add_argument("images", nargs="+", type=Path)
    args = p.parse_args()

    device = get_device()
    print(f"Loading model from {args.checkpoint} on {device} ...", flush=True)
    t0 = time.time()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {}) if cfg else {}
    backbone = model_cfg.get("backbone", args.backbone)
    dropout = float(model_cfg.get("dropout", 0.4))

    model = DermosetClassifier(
        backbone_name=backbone, num_classes=NUM_CLASSES, dropout=dropout,
        pretrained=False, img_size=args.image_size,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s. TTA={args.tta}, fuse={args.fuse}", flush=True)

    transform = build_eval_transforms(args.image_size)
    autocast_ctx = make_autocast_ctx(device, enabled=True)

    per_image: list[tuple[Path, np.ndarray]] = []
    for img_path in args.images:
        if not img_path.exists():
            print(f"\n!! Not found: {img_path}", flush=True)
            continue
        probs = predict_image_probs(model, img_path, transform, device, autocast_ctx, tta=args.tta)
        per_image.append((img_path, probs))
        if not args.fuse:
            render_prediction(img_path.name, probs)

    if args.fuse and per_image:
        print("\n" + "=" * 60)
        print("Per-image probabilities (before fusion):")
        for path, probs in per_image:
            top_idx = int(np.argmax(probs))
            print(f"  {path.name:30s} → {CLASS_NAMES[top_idx]} ({float(probs[top_idx]):.3f})")
        avg_probs = np.mean([p for _, p in per_image], axis=0)
        render_prediction(f"FUSED ({len(per_image)} images)", avg_probs)


if __name__ == "__main__":
    main()
