"""Evaluate a trained checkpoint on the test split.

Outputs:
    results/evaluation_report.json   — full metrics
    results/confusion_matrix.png     — confusion matrix heatmap
    results/per_class_metrics.csv    — per-class precision / recall / F1 / AUC

Usage:
    python scripts/evaluate.py --checkpoint models/best_model.pth
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import SkinLesionDataset, build_eval_transforms  # noqa: E402
from src.data.taxonomy import (  # noqa: E402
    CLASS_NAMES,
    CRITICAL_CLASSES,
    NUM_CLASSES,
    is_critical,
)
from src.models.classifier import SkinLesionClassifier  # noqa: E402
from src.training.metrics import compute_metrics  # noqa: E402
from src.training.trainer import get_device, make_autocast_ctx  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=1, keepdims=True)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path, normalize: bool = True) -> None:
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_n = np.nan_to_num(cm_n)
        data, fmt, vmax = cm_n, ".2f", 1.0
        title = "Confusion Matrix (row-normalized)"
    else:
        data, fmt, vmax = cm, "d", cm.max()
        title = "Confusion Matrix"

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            txt = format(data[i, j], fmt)
            color = "white" if data[i, j] > (vmax * 0.6) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path,
    test_csv: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    output_dir: Path,
) -> dict:
    device = get_device()
    logger.info("Device: %s", device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    backbone = model_cfg.get("backbone", "tf_efficientnet_b7.ns_jft_in1k")
    dropout = float(model_cfg.get("dropout", 0.4))

    logger.info("Loading model %s", backbone)
    model = SkinLesionClassifier(
        backbone_name=backbone,
        num_classes=NUM_CLASSES,
        dropout=dropout,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_manifest = pd.read_csv(test_csv)
    test_ds = SkinLesionDataset(test_manifest, transforms=build_eval_transforms(image_size))
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    autocast_ctx = make_autocast_ctx(device, enabled=True)

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    paths: list[str] = []
    with torch.no_grad():
        for i, batch in enumerate(test_loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"]
            with autocast_ctx():
                logits = model(images)
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(labels.numpy())
            paths.extend(batch["image_path"])
            if i % 20 == 0:
                logger.info("  batch %d/%d", i, len(test_loader))

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    proba = softmax(logits)
    preds = proba.argmax(axis=1)

    metrics = compute_metrics(labels, preds, proba, loss=float("nan"))

    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-class report CSV
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        support = int((labels == i).sum())
        rows.append({
            "class": name,
            "is_critical": name in CRITICAL_CLASSES,
            "support": support,
            "precision": metrics.per_class_precision[name],
            "recall": metrics.per_class_recall[name],
            "auc": metrics.per_class_auc[name],
        })
    per_class_df = pd.DataFrame(rows)
    per_class_df.to_csv(output_dir / "per_class_metrics.csv", index=False)

    # Confusion matrix plot
    plot_confusion_matrix(metrics.confusion, output_dir / "confusion_matrix.png", normalize=True)
    plot_confusion_matrix(metrics.confusion, output_dir / "confusion_matrix_counts.png", normalize=False)

    # Misclassified critical (false negatives on cancer/precancer)
    critical_indices = {i for i, n in enumerate(CLASS_NAMES) if n in CRITICAL_CLASSES}
    fn_critical_mask = np.array([is_critical(int(t)) and int(p) != int(t) for t, p in zip(labels, preds)])
    fn_critical_count = int(fn_critical_mask.sum())
    critical_total = int(np.isin(labels, list(critical_indices)).sum())
    miss_rate = fn_critical_count / max(critical_total, 1)

    # JSON report
    report = {
        "checkpoint": str(checkpoint_path),
        "test_split": str(test_csv),
        "n_samples": int(len(labels)),
        "accuracy": metrics.accuracy,
        "macro_auc": metrics.macro_auc,
        "macro_f1": metrics.macro_f1,
        "critical_recall_min": metrics.critical_recall_min,
        "critical_false_negatives": fn_critical_count,
        "critical_total": critical_total,
        "critical_miss_rate": miss_rate,
        "per_class": {
            name: {
                "support": int((labels == i).sum()),
                "precision": metrics.per_class_precision[name],
                "recall": metrics.per_class_recall[name],
                "auc": metrics.per_class_auc[name],
                "is_critical": name in CRITICAL_CLASSES,
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": metrics.confusion.tolist(),
        "class_names": CLASS_NAMES,
    }
    (output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2))

    # Print summary
    print("\n=== Evaluation Summary ===")
    print(f"Samples           : {report['n_samples']}")
    print(f"Accuracy          : {report['accuracy']:.4f}")
    print(f"Macro AUC         : {report['macro_auc']:.4f}")
    print(f"Macro F1          : {report['macro_f1']:.4f}")
    print(f"Critical recall ↓ : {report['critical_recall_min']:.4f}")
    print(f"Critical FN       : {fn_critical_count} / {critical_total} ({miss_rate * 100:.1f}%)")
    print("\nPer-class:")
    print(per_class_df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)))

    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("models/best_model.pth"))
    p.add_argument("--test-csv", type=Path, default=Path("data/metadata/splits/test.csv"))
    p.add_argument("--image-size", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    args = p.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.test_csv.exists():
        raise FileNotFoundError(f"Test split not found: {args.test_csv}")

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        test_csv=args.test_csv,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
