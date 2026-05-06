"""Evaluate a dermoset PyTorch checkpoint on the test split."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset_v2 import DermosetDataset, build_eval_transforms, load_split_manifest
from src.data.taxonomy_v2 import CLASS_NAMES, CRITICAL_CLASSES, NUM_CLASSES, is_critical
from src.models.classifier_torch_v2 import DermosetClassifier
from src.training.trainer_torch_v2 import compute_metrics, get_device, make_autocast_ctx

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

    fig, ax = plt.subplots(figsize=(9, 8))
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("/workspace/dermoset/manifests/dermoset_v1.parquet"))
    p.add_argument("--dataset-root", type=Path, default=Path("/workspace/dermoset"))
    p.add_argument("--split", default="test")
    p.add_argument("--image-size", type=int, default=518)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--output-dir", type=Path, default=Path("/workspace/skinrisk/results/dermoset_v1"))
    p.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    p.add_argument("--dropout", type=float, default=0.4)
    args = p.parse_args()

    device = get_device()
    logger.info("Device: %s", device)

    logger.info("Loading checkpoint %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {}) if cfg else {}
    backbone = model_cfg.get("backbone", args.backbone)
    dropout = float(model_cfg.get("dropout", args.dropout))

    model = DermosetClassifier(
        backbone_name=backbone, num_classes=NUM_CLASSES, dropout=dropout,
        pretrained=False, img_size=args.image_size,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logger.info("Loading split=%s ...", args.split)
    manifest = load_split_manifest(args.manifest, args.split, dataset_root=args.dataset_root)
    logger.info("  %d samples", len(manifest))
    ds = DermosetDataset(manifest, args.dataset_root, transforms=build_eval_transforms(args.image_size))
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    autocast_ctx = make_autocast_ctx(device, enabled=True)

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for i, batch in enumerate(loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            labels = batch["label"]
            with autocast_ctx():
                logits = model(x)
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(labels.numpy())
            if i % 10 == 0:
                logger.info("  batch %d/%d", i, len(loader))

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    proba = softmax(logits)
    preds = proba.argmax(axis=1)

    metrics = compute_metrics(labels, preds, proba, loss=float("nan"))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, name in enumerate(CLASS_NAMES):
        rows.append({
            "class": name,
            "is_critical": name in CRITICAL_CLASSES,
            "support": int((labels == i).sum()),
            "precision": metrics["per_class_precision"][name],
            "recall": metrics["per_class_recall"][name],
            "auc": metrics["per_class_auc"][name],
        })
    per_class_df = pd.DataFrame(rows)
    per_class_df.to_csv(args.output_dir / "per_class_metrics.csv", index=False)

    cm = np.array(metrics["confusion"])
    plot_confusion_matrix(cm, args.output_dir / "confusion_matrix.png", normalize=True)
    plot_confusion_matrix(cm, args.output_dir / "confusion_matrix_counts.png", normalize=False)

    fn_critical_mask = np.array([is_critical(int(t)) and int(p) != int(t) for t, p in zip(labels, preds)])
    fn_critical = int(fn_critical_mask.sum())
    crit_idx = {i for i, n in enumerate(CLASS_NAMES) if n in CRITICAL_CLASSES}
    crit_total = int(np.isin(labels, list(crit_idx)).sum())
    miss_rate = fn_critical / max(crit_total, 1)

    report = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_samples": int(len(labels)),
        "accuracy": metrics["accuracy"],
        "macro_auc": metrics["macro_auc"],
        "macro_f1": metrics["macro_f1"],
        "critical_recall_min": metrics["critical_recall_min"],
        "critical_recall_mean": metrics["critical_recall_mean"],
        "critical_false_negatives": fn_critical,
        "critical_total": crit_total,
        "critical_miss_rate": miss_rate,
        "per_class": {
            name: {
                "support": int((labels == i).sum()),
                "precision": metrics["per_class_precision"][name],
                "recall": metrics["per_class_recall"][name],
                "auc": metrics["per_class_auc"][name],
                "is_critical": name in CRITICAL_CLASSES,
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": metrics["confusion"],
        "class_names": CLASS_NAMES,
    }
    (args.output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2))

    print("\n=== Evaluation Summary ===")
    print(f"Samples           : {report['n_samples']}")
    print(f"Accuracy          : {report['accuracy']:.4f}")
    print(f"Macro AUC         : {report['macro_auc']:.4f}")
    print(f"Macro F1          : {report['macro_f1']:.4f}")
    print(f"Critical recall ↓ : {report['critical_recall_min']:.4f}  (mean {report['critical_recall_mean']:.4f})")
    print(f"Critical FN       : {fn_critical} / {crit_total} ({miss_rate * 100:.1f}%)")
    print("\nPer-class:")
    print(per_class_df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)))


if __name__ == "__main__":
    main()
