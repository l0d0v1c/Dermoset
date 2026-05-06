"""PyTorch CUDA trainer for dermoset 8-class.

Uses bf16 autocast on A100. 2-phase strategy (head-only → full fine-tune).
Supports WeightedRandomSampler + weighted CE with critical-class boost.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset_v2 import (
    DermosetDataset,
    build_eval_transforms,
    build_train_transforms,
    compute_class_weights,
    compute_sample_weights,
    load_split_manifest,
)
from src.data.taxonomy_v2 import (
    CLASS_NAMES,
    CRITICAL_CLASSES,
    CRITICAL_INDICES,
    NUM_CLASSES,
)
from src.models.classifier_torch_v2 import DermosetClassifier

logger = logging.getLogger(__name__)

CRITICAL_NAMES = list(CRITICAL_CLASSES)


# ----------------------------------------------------------------------------
# Config + device
# ----------------------------------------------------------------------------

def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# Loss / sampling
# ----------------------------------------------------------------------------

def build_class_weights_t(
    train_manifest: pd.DataFrame,
    critical_boost: float = 1.5,
) -> torch.Tensor:
    w = compute_class_weights(train_manifest, NUM_CLASSES)
    for idx in CRITICAL_INDICES:
        w[idx] *= critical_boost
    w = w / w.mean()
    return torch.from_numpy(w).float()


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=1, keepdims=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, loss: float) -> dict:
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    n = len(y_true)
    accuracy = float((y_pred == y_true).mean()) if n else 0.0

    labels_full = list(range(NUM_CLASSES))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=labels_full))
    per_recall = recall_score(y_true, y_pred, average=None, zero_division=0, labels=labels_full)
    per_prec = precision_score(y_true, y_pred, average=None, zero_division=0, labels=labels_full)

    per_class_recall = {CLASS_NAMES[i]: float(per_recall[i]) for i in range(NUM_CLASSES)}
    per_class_precision = {CLASS_NAMES[i]: float(per_prec[i]) for i in range(NUM_CLASSES)}

    per_class_auc: dict[str, float] = {}
    aucs: list[float] = []
    for c in range(NUM_CLASSES):
        present = (y_true == c).any() and (y_true != c).any()
        if not present:
            per_class_auc[CLASS_NAMES[c]] = float("nan")
            continue
        try:
            a = float(roc_auc_score((y_true == c).astype(int), y_proba[:, c]))
        except ValueError:
            a = float("nan")
        per_class_auc[CLASS_NAMES[c]] = a
        if not np.isnan(a):
            aucs.append(a)
    macro_auc = float(np.mean(aucs)) if aucs else float("nan")

    critical_recalls = [per_class_recall[c] for c in CRITICAL_NAMES]
    critical_recall_min = float(min(critical_recalls)) if critical_recalls else float("nan")
    critical_recall_mean = float(np.mean(critical_recalls)) if critical_recalls else float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=labels_full)

    return {
        "loss": float(loss),
        "accuracy": accuracy,
        "macro_auc": macro_auc,
        "macro_f1": macro_f1,
        "per_class_recall": per_class_recall,
        "per_class_precision": per_class_precision,
        "per_class_auc": per_class_auc,
        "critical_recall_min": critical_recall_min,
        "critical_recall_mean": critical_recall_mean,
        "confusion": cm.tolist(),
    }


def metrics_summary(m: dict) -> dict[str, float]:
    out = {
        "loss": m["loss"],
        "accuracy": m["accuracy"],
        "macro_auc": m["macro_auc"],
        "macro_f1": m["macro_f1"],
        "critical_recall_min": m["critical_recall_min"],
        "critical_recall_mean": m["critical_recall_mean"],
    }
    out.update({f"recall/{k}": v for k, v in m["per_class_recall"].items()})
    out.update({f"auc/{k}": v for k, v in m["per_class_auc"].items()})
    return out


# ----------------------------------------------------------------------------
# Eval loop
# ----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
             autocast_ctx) -> dict:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    n = 0

    log_every = max(1, len(loader) // 10)
    for i, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with autocast_ctx():
            logits = model(images)
            loss = criterion(logits, labels)
        bs = labels.size(0)
        total_loss += float(loss.detach()) * bs
        n += bs
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        if i % log_every == 0:
            logger.info("  eval batch %d/%d", i, len(loader))

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    proba = _softmax(logits)
    preds = proba.argmax(axis=1)
    return compute_metrics(labels, preds, proba, loss=total_loss / max(n, 1))


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------

def make_autocast_ctx(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext
    if device.type == "cuda":
        return lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return lambda: torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
    return nullcontext


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    autocast_ctx,
    accum_steps: int,
    log_prefix: str = "",
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    n = 0
    log_every = max(1, len(loader) // 10)

    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast_ctx():
            logits = model(images)
            loss = criterion(logits, labels) / accum_steps

        loss.backward()

        if step % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        bs = labels.size(0)
        total_loss += float(loss.detach()) * accum_steps * bs
        n += bs

        if step % log_every == 0:
            logger.info("%s step %d/%d loss=%.4f", log_prefix, step, len(loader), total_loss / max(n, 1))

    return total_loss / max(n, 1)


def save_checkpoint(model: nn.Module, path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), **meta}, path)


def train(
    config_path: str | Path,
    init_from: str | Path | None = None,
    start_epoch: int = 1,
) -> Path:
    cfg = load_config(config_path)

    seed = int(cfg["training"].get("random_seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = get_device()
    logger.info("Using device: %s", device)
    if device.type == "cuda":
        logger.info("CUDA device: %s", torch.cuda.get_device_name(0))

    # ---- Data ----------------------------------------------------------
    image_size = int(cfg["training"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"].get("num_workers", 8))
    accum_steps = int(cfg["training"].get("gradient_accumulation_steps", 1))

    paths_cfg = cfg["paths"]
    parquet_path = Path(paths_cfg["manifest"])
    dataset_root = Path(paths_cfg["dataset_root"])

    train_manifest = load_split_manifest(parquet_path, "train", dataset_root=dataset_root)
    val_manifest = load_split_manifest(parquet_path, "val", dataset_root=dataset_root)
    logger.info("Train: %d  Val: %d", len(train_manifest), len(val_manifest))

    train_ds = DermosetDataset(train_manifest, dataset_root, transforms=build_train_transforms(image_size))
    val_ds = DermosetDataset(val_manifest, dataset_root, transforms=build_eval_transforms(image_size))

    sampler_cfg = cfg.get("sampler", {})
    use_sampler = bool(sampler_cfg.get("weighted", False))
    if use_sampler:
        sample_w = compute_sample_weights(
            train_manifest,
            NUM_CLASSES,
            critical_indices=CRITICAL_INDICES,
            critical_boost=float(sampler_cfg.get("critical_boost", 1.0)),
        )
        train_sampler: WeightedRandomSampler | None = WeightedRandomSampler(
            weights=torch.from_numpy(sample_w).double(),
            num_samples=len(train_ds),
            replacement=True,
        )
        logger.info("WeightedRandomSampler enabled (sample_weights min=%.6f max=%.6f)",
                    float(sample_w.min()), float(sample_w.max()))
    else:
        train_sampler = None

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    # ---- Model + loss --------------------------------------------------
    model_cfg = cfg["model"]
    model = DermosetClassifier(
        backbone_name=model_cfg.get("backbone", "vit_base_patch14_dinov2.lvd142m"),
        num_classes=NUM_CLASSES,
        dropout=float(model_cfg.get("dropout", 0.4)),
        pretrained=True,
        img_size=image_size,
    ).to(device)
    if device.type == "cuda" and bool(model_cfg.get("compile", False)):
        model = torch.compile(model, mode="default")
        logger.info("torch.compile enabled")

    if init_from is not None:
        logger.info("Loading initial weights from %s", init_from)
        ckpt = torch.load(init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    loss_cfg = cfg.get("loss", {})
    weights = build_class_weights_t(
        train_manifest,
        critical_boost=float(loss_cfg.get("critical_class_boost", 1.5)),
    ).to(device)
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.05))
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    logger.info("Class weights: %s", weights.detach().cpu().tolist())

    # ---- Optimizer / strategy ------------------------------------------
    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg["scheduler"]
    strategy = cfg["strategy"]

    epochs = int(cfg["training"]["epochs"])
    phase1_epochs = int(strategy.get("phase1_epochs", 4))
    phase1_lr = float(strategy.get("phase1_lr", 1e-3))
    phase2_lr = float(strategy.get("phase2_lr", 1e-5))
    early_stop_patience = int(strategy.get("early_stopping_patience", 5))
    weight_decay = float(opt_cfg.get("weight_decay", 1e-4))
    mixed_precision = bool(strategy.get("mixed_precision", True))
    autocast_ctx = make_autocast_ctx(device, mixed_precision)

    def make_optimizer(lr: float, params) -> AdamW:
        return AdamW(params, lr=lr, weight_decay=weight_decay)

    starting_in_phase2 = start_epoch > phase1_epochs
    if starting_in_phase2:
        logger.info("Resuming directly in phase 2 at epoch %d (skipping phase 1).", start_epoch)
        model.unfreeze_backbone() if hasattr(model, "unfreeze_backbone") else None
        optimizer = make_optimizer(phase2_lr, model.parameters())
        scheduler: CosineAnnealingLR | None = CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - phase1_epochs),
            eta_min=float(sched_cfg.get("eta_min", 1e-6)),
        )
        for _ in range(start_epoch - phase1_epochs - 1):
            scheduler.step()
    else:
        if hasattr(model, "freeze_backbone"):
            model.freeze_backbone()
        optimizer = make_optimizer(phase1_lr, [p for p in model.parameters() if p.requires_grad])
        scheduler = None

    if hasattr(model, "trainable_parameter_count"):
        logger.info("Trainable params: %d", model.trainable_parameter_count())

    # ---- MLflow + checkpoints ------------------------------------------
    mlflow.set_tracking_uri(cfg.get("mlflow", {}).get("tracking_uri", "file:./mlruns"))
    mlflow.set_experiment(cfg.get("mlflow", {}).get("experiment_name", "dermoset-v1"))

    ckpt_dir = Path(cfg["paths"].get("checkpoint_dir", "models/dermoset_v1"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_model.pth"
    last_path = ckpt_dir / "last_model.pth"

    best_metric = -float("inf")
    epochs_since_improvement = 0

    with mlflow.start_run():
        mlflow.log_params({
            "backbone": model_cfg.get("backbone"),
            "num_classes": NUM_CLASSES,
            "image_size": image_size,
            "batch_size": batch_size,
            "grad_accum_steps": accum_steps,
            "effective_batch": batch_size * accum_steps,
            "epochs": epochs,
            "phase1_epochs": phase1_epochs,
            "phase1_lr": phase1_lr,
            "phase2_lr": phase2_lr,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "critical_class_boost": loss_cfg.get("critical_class_boost", 1.5),
            "use_sampler": use_sampler,
            "sampler_critical_boost": sampler_cfg.get("critical_boost", 1.0),
            "mixed_precision": mixed_precision,
            "device": device.type,
            "seed": seed,
        })

        for epoch in range(start_epoch, epochs + 1):
            if not starting_in_phase2 and epoch == phase1_epochs + 1:
                logger.info("=== Phase 2: unfreezing backbone, lr=%.1e ===", phase2_lr)
                if hasattr(model, "unfreeze_backbone"):
                    model.unfreeze_backbone()
                optimizer = make_optimizer(phase2_lr, model.parameters())
                scheduler = CosineAnnealingLR(
                    optimizer, T_max=max(1, epochs - phase1_epochs),
                    eta_min=float(sched_cfg.get("eta_min", 1e-6)),
                )
                if hasattr(model, "trainable_parameter_count"):
                    logger.info("Phase 2 trainable params: %d", model.trainable_parameter_count())

            phase = 1 if epoch <= phase1_epochs else 2
            t0 = time.time()
            train_loss = _train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                autocast_ctx=autocast_ctx,
                accum_steps=accum_steps,
                log_prefix=f"[epoch {epoch}/{epochs} phase{phase}]",
            )
            val_metrics = evaluate(model, val_loader, criterion, device, autocast_ctx)

            elapsed = time.time() - t0
            logger.info(
                "epoch %d/%d phase%d | train_loss=%.4f val_loss=%.4f val_auc=%.4f "
                "val_f1=%.4f val_critmin=%.3f val_critmean=%.3f | %.1fs",
                epoch, epochs, phase,
                train_loss,
                val_metrics["loss"], val_metrics["macro_auc"],
                val_metrics["macro_f1"],
                val_metrics["critical_recall_min"],
                val_metrics["critical_recall_mean"],
                elapsed,
            )

            mlflow.log_metric("train/loss", train_loss, step=epoch)
            for k, v in metrics_summary(val_metrics).items():
                if isinstance(v, (int, float)) and not np.isnan(v):
                    mlflow.log_metric(f"val/{k}", v, step=epoch)

            save_checkpoint(model, last_path, {"epoch": epoch, "phase": phase, "config": cfg, "val": val_metrics})

            score = val_metrics["macro_auc"]
            if not np.isnan(val_metrics["critical_recall_min"]):
                score = val_metrics["macro_auc"] + 0.5 * val_metrics["critical_recall_min"]

            if score > best_metric:
                best_metric = score
                epochs_since_improvement = 0
                save_checkpoint(model, best_path, {"epoch": epoch, "phase": phase, "config": cfg, "val": val_metrics, "score": score})
                logger.info("  ↳ new best (score=%.4f), saved to %s", score, best_path)
            else:
                epochs_since_improvement += 1
                if phase == 2 and epochs_since_improvement >= early_stop_patience:
                    logger.info("Early stopping (no improvement for %d epochs)", early_stop_patience)
                    break

            if scheduler is not None and phase == 2:
                scheduler.step()

        mlflow.log_artifact(str(best_path))

    return best_path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training_dermoset.yaml")
    p.add_argument("--init-from", default=None)
    p.add_argument("--start-epoch", type=int, default=1)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    train(args.config, init_from=args.init_from, start_epoch=args.start_epoch)
