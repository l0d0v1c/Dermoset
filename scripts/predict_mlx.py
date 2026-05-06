"""Predict the lesion class for one or more images using a trained MLX checkpoint.

Features:
- Per-image prediction (default).
- Optional multi-image fusion (`--fuse`): average probabilities across N input images
  of the same lesion (e.g. lumière + polarisé) → single consolidated verdict.
- Optional test-time augmentation (`--tta`): N forward passes on flipped/rotated copies
  of each image, averaged → smoother probability estimate.
- Always reports Shannon entropy (uncertainty score) and a clinical recommendation.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import mlx.core as mx
import numpy as np

from src.data.dataset import build_eval_transforms
from src.data.taxonomy import CLASS_NAMES, CRITICAL_CLASSES, LABELS_FR, NUM_CLASSES
from src.models.classifier_mlx import build_model
from src.training.trainer_mlx import load_checkpoint

MAX_ENTROPY = math.log(NUM_CLASSES)  # 1.946 nats for 7 classes


def softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def entropy_nats(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


# ---------- TTA augmentations (numpy-level on the (H,W,C) image) ------------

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


def predict_image_probs(model, image_path: Path, transform, dtype: mx.Dtype, tta: int = 1) -> np.ndarray:
    """Returns averaged softmax probabilities (NUM_CLASSES,) for a single image."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    out = transform(image=img)
    img_t = out["image"]  # (C, H, W) torch tensor
    arr = img_t.permute(1, 2, 0).contiguous().numpy()  # (H, W, C)

    n_aug = max(1, min(tta, len(TTA_OPS)))
    op_keys = list(TTA_OPS.keys())[:n_aug]

    probs_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
    for key in op_keys:
        aug = TTA_OPS[key](arr)
        x = mx.array(aug).astype(dtype)[None]
        logits = model(x).astype(mx.float32)
        mx.eval(logits)
        probs = softmax(np.asarray(logits))[0]
        probs_sum += probs
    return probs_sum / n_aug


def recommend(top_class: str, top_prob: float, entropy: float, critical_top3_prob: float) -> str:
    """Return a one-line clinical recommendation."""
    high_uncertainty = entropy > 1.2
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
        print(f"    {mark} {c:6s} ({LABELS_FR[c]:38s}) : {float(probs[int(i)]):.3f}")
    print(f"  All probs:")
    for i in order:
        c = CLASS_NAMES[int(i)]
        print(f"      {c:6s}: {float(probs[int(i)]):.4f}")
    print(f"  Recommendation: {rec}")
    return {
        "predicted_class": top_class,
        "confidence": float(probs[top_idx]),
        "entropy": ent,
        "is_critical": top_class in CRITICAL_CLASSES,
        "critical_top3_prob": critical_top3_prob,
        "recommendation": rec,
        "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--backbone", default="vit_base_patch14_518.dinov2")
    p.add_argument("--image-size", type=int, default=518)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tta", type=int, default=1, help="Number of TTA augmentations per image (1-8)")
    p.add_argument(
        "--fuse",
        action="store_true",
        help="Treat all input images as different views of the SAME lesion: average probabilities → one verdict",
    )
    p.add_argument("images", nargs="+", type=Path)
    args = p.parse_args()

    dtype = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}[args.dtype]

    print(f"Loading model from {args.checkpoint} ...", flush=True)
    t0 = time.time()
    model = build_model(backbone_name=args.backbone, num_classes=NUM_CLASSES, dtype=dtype)
    load_checkpoint(model, args.checkpoint)
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s. TTA={args.tta}, fuse={args.fuse}", flush=True)

    transform = build_eval_transforms(args.image_size)

    per_image_probs: list[tuple[Path, np.ndarray]] = []
    for img_path in args.images:
        if not img_path.exists():
            print(f"\n!! Not found: {img_path}", flush=True)
            continue
        t0 = time.time()
        probs = predict_image_probs(model, img_path, transform, dtype, tta=args.tta)
        per_image_probs.append((img_path, probs))
        if not args.fuse:
            render_prediction(img_path.name, probs)
            print(f"  Inference time: {time.time() - t0:.2f}s")

    if args.fuse and per_image_probs:
        print("\n" + "=" * 60)
        print("Per-image probabilities (before fusion):")
        for path, probs in per_image_probs:
            top_idx = int(np.argmax(probs))
            print(f"  {path.name:30s} → {CLASS_NAMES[top_idx]} ({float(probs[top_idx]):.3f})")
        avg_probs = np.mean([p for _, p in per_image_probs], axis=0)
        label = f"FUSED ({len(per_image_probs)} images)"
        render_prediction(label, avg_probs)


if __name__ == "__main__":
    main()
