"""2-phase training loop for the skin lesion classifier with MLflow tracking and MPS mixed precision."""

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
from torch.utils.data import DataLoader

from src.data.dataset import (
    SkinLesionDataset,
    build_eval_transforms,
    build_train_transforms,
    compute_class_weights,
)
from src.data.taxonomy import CRITICAL_INDICES, NUM_CLASSES
from src.models.classifier import SkinLesionClassifier
from src.training.metrics import EpochMetrics, compute_metrics

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def build_class_weights(
    train_manifest: pd.DataFrame,
    critical_boost: float = 1.5,
) -> torch.Tensor:
    w = compute_class_weights(train_manifest, NUM_CLASSES)
    for idx in CRITICAL_INDICES:
        w[idx] *= critical_boost
    w = w / w.mean()  # keep mean magnitude ≈ 1 for stable LR
    return torch.from_numpy(w).float()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    autocast_ctx,
) -> EpochMetrics:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    n = 0
    for batch in loader:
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

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    proba = _softmax(logits)
    preds = proba.argmax(axis=1)
    return compute_metrics(labels, preds, proba, loss=total_loss / max(n, 1))


def _softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=1, keepdims=True)


def make_autocast_ctx(device: torch.device, enabled: bool):
    """Returns a callable producing the autocast context manager appropriate for the device."""
    if not enabled:
        return nullcontext

    if device.type == "cuda":
        return lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if device.type == "mps":
        return lambda: torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
    return nullcontext


def train(
    config_path: str | Path,
    init_from: str | Path | None = None,
    start_epoch: int = 1,
) -> Path:
    cfg = load_config(config_path)

    # ---- Reproducibility ------------------------------------------------
    seed = int(cfg["training"].get("random_seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = get_device()
    logger.info("Using device: %s", device)

    # ---- Data -----------------------------------------------------------
    image_size = int(cfg["training"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"].get("num_workers", 8))
    accum_steps = int(cfg["training"].get("gradient_accumulation_steps", 1))

    metadata_dir = Path(cfg["paths"].get("metadata_dir", "data/metadata"))
    train_csv = metadata_dir / "splits" / "train.csv"
    val_csv = metadata_dir / "splits" / "val.csv"

    train_manifest = pd.read_csv(train_csv)
    val_manifest = pd.read_csv(val_csv)

    train_ds = SkinLesionDataset(train_manifest, transforms=build_train_transforms(image_size))
    val_ds = SkinLesionDataset(val_manifest, transforms=build_eval_transforms(image_size))

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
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

    # ---- Model + loss ---------------------------------------------------
    model_cfg = cfg["model"]
    model = SkinLesionClassifier(
        backbone_name=model_cfg.get("backbone", "tf_efficientnet_b7.ns_jft_in1k"),
        num_classes=int(model_cfg.get("num_classes", NUM_CLASSES)),
        dropout=float(model_cfg.get("dropout", 0.4)),
        pretrained=True,
    ).to(device)

    if bool(model_cfg.get("grad_checkpointing", True)):
        model.set_grad_checkpointing(True)
        logger.info("Gradient checkpointing enabled on backbone")

    if init_from is not None:
        logger.info("Loading initial weights from %s", init_from)
        ckpt = torch.load(init_from, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)

    loss_cfg = cfg.get("loss", {})
    weights = build_class_weights(
        train_manifest,
        critical_boost=float(loss_cfg.get("critical_class_boost", 1.5)),
    ).to(device)
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.05))
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    logger.info("Class weights: %s", weights.detach().cpu().tolist())

    # ---- Optimizer / scheduler / mixed precision ------------------------
    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg["scheduler"]
    strategy = cfg["strategy"]

    epochs = int(cfg["training"]["epochs"])
    phase1_epochs = int(strategy.get("phase1_epochs", 10))
    phase1_lr = float(strategy.get("phase1_lr", 1e-3))
    phase2_lr = float(strategy.get("phase2_lr", 1e-5))
    early_stop_patience = int(strategy.get("early_stopping_patience", 7))
    mixed_precision = bool(strategy.get("mixed_precision", True))
    autocast_ctx = make_autocast_ctx(device, mixed_precision)
    grad_scaler = torch.amp.GradScaler() if (mixed_precision and device.type == "cuda") else None

    def make_optimizer(lr: float, params) -> AdamW:
        return AdamW(params, lr=lr, weight_decay=float(opt_cfg.get("weight_decay", 1e-4)))

    # If start_epoch lands in phase 2, skip phase 1 entirely.
    starting_in_phase2 = start_epoch > phase1_epochs

    if starting_in_phase2:
        logger.info("Resuming directly in phase 2 at epoch %d (skipping phase 1).", start_epoch)
        model.unfreeze_backbone()
        optimizer = make_optimizer(phase2_lr, model.parameters())
        scheduler: CosineAnnealingLR | None = CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - phase1_epochs),
            eta_min=float(sched_cfg.get("eta_min", 1e-6)),
        )
        # advance scheduler to its position relative to start_epoch
        for _ in range(start_epoch - phase1_epochs - 1):
            scheduler.step()
        logger.info("Phase 2 trainable params: %d", model.trainable_parameter_count())
    else:
        model.freeze_backbone()
        optimizer = make_optimizer(phase1_lr, [p for p in model.parameters() if p.requires_grad])
        scheduler: CosineAnnealingLR | None = None
        logger.info("Phase 1 trainable params: %d", model.trainable_parameter_count())

    # ---- MLflow ---------------------------------------------------------
    tracking_uri = cfg.get("mlflow", {}).get("tracking_uri", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.get("mlflow", {}).get("experiment_name", "skin-lesion-7class"))

    ckpt_dir = Path(cfg["paths"].get("checkpoint_dir", "models"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_model.pth"
    last_path = ckpt_dir / "last_model.pth"

    best_metric = -float("inf")
    epochs_since_improvement = 0

    with mlflow.start_run() as run:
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
            "weight_decay": opt_cfg.get("weight_decay", 1e-4),
            "label_smoothing": label_smoothing,
            "critical_class_boost": loss_cfg.get("critical_class_boost", 1.5),
            "mixed_precision": mixed_precision,
            "device": device.type,
            "seed": seed,
        })

        for epoch in range(start_epoch, epochs + 1):
            # Phase transition (only if we started in phase 1)
            if not starting_in_phase2 and epoch == phase1_epochs + 1:
                logger.info("=== Phase 2: unfreezing backbone, lr=%.1e ===", phase2_lr)
                model.unfreeze_backbone()
                optimizer = make_optimizer(phase2_lr, model.parameters())
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, epochs - phase1_epochs),
                    eta_min=float(sched_cfg.get("eta_min", 1e-6)),
                )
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
                grad_scaler=grad_scaler,
                accum_steps=accum_steps,
                log_prefix=f"[epoch {epoch}/{epochs} phase{phase}]",
            )
            val_metrics = evaluate(model, val_loader, criterion, device, autocast_ctx)

            mlflow.log_metric("train/loss", train_loss, step=epoch)
            for k, v in val_metrics.summary().items():
                mlflow.log_metric(f"val/{k}", v, step=epoch)

            elapsed = time.time() - t0
            logger.info(
                "epoch %d/%d phase%d | train_loss=%.4f val_loss=%.4f val_auc=%.4f "
                "val_f1=%.4f val_critmin=%.3f | %.1fs",
                epoch, epochs, phase, train_loss, val_metrics.loss, val_metrics.macro_auc,
                val_metrics.macro_f1, val_metrics.critical_recall_min, elapsed,
            )

            # Save last
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "val_metrics": _metrics_to_jsonable(val_metrics),
            }, last_path)

            # Track best (composite metric: macro_auc + 0.5 * critical_recall_min)
            score = val_metrics.macro_auc
            if not np.isnan(val_metrics.critical_recall_min):
                score = val_metrics.macro_auc + 0.5 * val_metrics.critical_recall_min
            if score > best_metric:
                best_metric = score
                epochs_since_improvement = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "val_metrics": _metrics_to_jsonable(val_metrics),
                    "score": score,
                }, best_path)
                logger.info("  ↳ new best (score=%.4f), saved to %s", score, best_path)
            else:
                epochs_since_improvement += 1
                if phase == 2 and epochs_since_improvement >= early_stop_patience:
                    logger.info("Early stopping (no improvement for %d epochs)", early_stop_patience)
                    break

            if scheduler is not None and phase == 2:
                scheduler.step()

        mlflow.log_artifact(str(best_path))
        run_dir = Path(mlflow.get_artifact_uri().replace("file://", ""))
        logger.info("MLflow run dir: %s", run_dir)

    return best_path


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    autocast_ctx,
    grad_scaler: torch.amp.GradScaler | None,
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

        if grad_scaler is not None:
            grad_scaler.scale(loss).backward()
        else:
            loss.backward()

        if step % accum_steps == 0:
            if grad_scaler is not None:
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        bs = labels.size(0)
        total_loss += float(loss.detach()) * accum_steps * bs
        n += bs

        if step % log_every == 0:
            logger.info("%s step %d/%d loss=%.4f", log_prefix, step, len(loader), total_loss / max(n, 1))

    return total_loss / max(n, 1)


def _metrics_to_jsonable(m: EpochMetrics) -> dict[str, Any]:
    d = asdict(m)
    d["confusion"] = m.confusion.tolist()
    return d


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training.yaml")
    p.add_argument("--init-from", default=None, help="Path to a checkpoint to load weights from before training.")
    p.add_argument("--start-epoch", type=int, default=1, help="Epoch to start at; if > phase1_epochs, skip phase 1.")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    train(args.config, init_from=args.init_from, start_epoch=args.start_epoch)
