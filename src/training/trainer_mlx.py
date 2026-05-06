"""MLX 2-phase trainer for the DINOv2-L skin lesion classifier.

Pipeline:
  - PyTorch DataLoader for parallel data loading (cv2 + albumentations on CPU)
  - Convert NCHW float32 torch tensors → NHWC bf16 mx.array at the model boundary
  - mlx-image VisionTransformer in bf16 (cast model weights once, keep loss in fp32)
  - 2-phase strategy: phase 1 head-only (backbone frozen), phase 2 full fine-tune
  - mx.compile on the loss+grad function for ~10% speedup
  - Gradient accumulation: bs_physical × accum_steps = effective batch
  - Weighted cross-entropy with optional boost for clinically-critical classes
  - MLflow tracking + checkpoint save (npz of trainable parameters)
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd
import torch
import yaml
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset import (
    SkinLesionDataset,
    build_eval_transforms,
    build_train_transforms,
    compute_class_weights,
    compute_sample_weights,
)
from src.data.taxonomy import CRITICAL_INDICES, NUM_CLASSES
from src.models.classifier_mlx import (
    build_model,
    count_params,
    freeze_backbone,
    unfreeze_all,
)
from src.training.metrics import EpochMetrics, compute_metrics

logger = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Tensor adapters
# ---------------------------------------------------------------------------

def torch_nchw_to_mx_nhwc(t: torch.Tensor, dtype: mx.Dtype) -> mx.array:
    """(B, C, H, W) torch float32 → (B, H, W, C) mx.array (specified dtype)."""
    arr = t.permute(0, 2, 3, 1).contiguous().numpy()
    return mx.array(arr).astype(dtype)


def torch_labels_to_mx(t: torch.Tensor) -> mx.array:
    return mx.array(t.numpy().astype(np.int32))


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------

def build_class_weights(train_manifest: pd.DataFrame, critical_boost: float = 1.5) -> mx.array:
    w = compute_class_weights(train_manifest, NUM_CLASSES)
    for idx in CRITICAL_INDICES:
        w[idx] *= critical_boost
    w = w / w.mean()
    return mx.array(w.astype(np.float32))


# ---------------------------------------------------------------------------
# Loss and grad
# ---------------------------------------------------------------------------

def make_loss_fn(model: nn.Module, class_weights: mx.array, label_smoothing: float = 0.0) -> Callable:
    """Returns a closure (x, y) -> scalar weighted CE loss.

    Note: `nn.value_and_grad` does NOT pass `model` to the wrapped function — it injects the
    model's parameters via `model.update(...)` and calls `fn(*args)`. So the closure captures
    `model` directly.
    """
    n_classes = int(class_weights.size)
    smoothed = label_smoothing > 0
    on = 1.0 - label_smoothing
    off = label_smoothing / n_classes

    def loss_fn(x: mx.array, y: mx.array) -> mx.array:
        logits = model(x).astype(mx.float32)  # logits in fp32 for numerical stability
        log_probs = nn.log_softmax(logits, axis=-1)

        if smoothed:
            target = mx.full(log_probs.shape, off, dtype=log_probs.dtype)
            idx = mx.arange(y.shape[0])
            target[idx, y] = on  # type: ignore[index]
            sample_loss = -(log_probs * target).sum(axis=-1)
        else:
            idx = mx.arange(y.shape[0])
            sample_loss = -log_probs[idx, y]

        w = class_weights[y]
        return (sample_loss * w).sum() / w.sum()

    return loss_fn


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    class_weights: mx.array,
    label_smoothing: float,
    dtype: mx.Dtype,
) -> EpochMetrics:
    """Single-forward eval: compute logits once, then derive both loss and predictions from them."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    total_loss = 0.0
    n = 0
    n_classes = int(class_weights.size)
    log_every = max(1, len(loader) // 10)

    for i, batch in enumerate(loader, start=1):
        x = torch_nchw_to_mx_nhwc(batch["image"], dtype)
        y = torch_labels_to_mx(batch["label"])

        logits = model(x).astype(mx.float32)

        # Loss inline (no second forward)
        log_probs = nn.log_softmax(logits, axis=-1)
        idx = mx.arange(y.shape[0])
        if label_smoothing > 0:
            on = 1.0 - label_smoothing
            off = label_smoothing / n_classes
            target = mx.full(log_probs.shape, off, dtype=log_probs.dtype)
            target[idx, y] = on  # type: ignore[index]
            sample_loss = -(log_probs * target).sum(axis=-1)
        else:
            sample_loss = -log_probs[idx, y]
        w = class_weights[y]
        loss = (sample_loss * w).sum() / w.sum()

        mx.eval(logits, loss)

        bs = int(y.shape[0])
        total_loss += float(loss) * bs
        n += bs
        all_logits.append(np.asarray(logits))
        all_labels.append(np.asarray(y))

        if i % log_every == 0:
            logger.info("  eval batch %d/%d", i, len(loader))

    logits_all = np.concatenate(all_logits, axis=0)
    labels_all = np.concatenate(all_labels, axis=0)
    proba = _softmax(logits_all)
    preds = proba.argmax(axis=1)
    return compute_metrics(labels_all, preds, proba, loss=total_loss / max(n, 1))


def _softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(model: nn.Module, path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(path.with_suffix(".safetensors")), flat)
    with open(path.with_suffix(".meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def load_checkpoint(model: nn.Module, path: Path) -> dict[str, Any]:
    """Load weights from a `.safetensors` (or `.npz`) checkpoint into the model in-place."""
    p = Path(path)
    if p.suffix == "":
        p = p.with_suffix(".safetensors")
    flat = list(mx.load(str(p)).items())
    model.update(tree_unflatten(flat))
    mx.eval(model.parameters())
    meta_path = p.with_name(p.stem + ".meta.json")
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_and_grad: Callable,
    optimizer: optim.Optimizer,
    dtype: mx.Dtype,
    accum_steps: int,
    log_prefix: str = "",
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    log_every = max(1, len(loader) // 10)
    accumulated_grads: dict[str, mx.array] | None = None

    for step, batch in enumerate(loader, start=1):
        x = torch_nchw_to_mx_nhwc(batch["image"], dtype)
        y = torch_labels_to_mx(batch["label"])

        loss_v, grads = loss_and_grad(x, y)
        # Scale by 1/accum_steps so the accumulated gradient matches an averaged gradient
        scaled = tree_map(lambda g: g / accum_steps, grads)

        if accumulated_grads is None:
            accumulated_grads = scaled
        else:
            accumulated_grads = tree_map(lambda a, b: a + b, accumulated_grads, scaled)

        if step % accum_steps == 0:
            optimizer.update(model, accumulated_grads)
            mx.eval(model.parameters(), optimizer.state)
            accumulated_grads = None
        else:
            mx.eval(loss_v)  # ensure compute is done so memory is reclaimed

        bs = int(y.shape[0])
        total_loss += float(loss_v) * bs
        n += bs

        if step % log_every == 0:
            logger.info("%s step %d/%d loss=%.4f", log_prefix, step, len(loader), total_loss / max(n, 1))

    # Final partial accumulation
    if accumulated_grads is not None:
        optimizer.update(model, accumulated_grads)
        mx.eval(model.parameters(), optimizer.state)

    return total_loss / max(n, 1)


def train(
    config_path: str | Path,
    init_from: str | Path | None = None,
    start_epoch: int = 1,
) -> Path:
    cfg = load_config(config_path)

    seed = int(cfg["training"].get("random_seed", 42))
    np.random.seed(seed)
    mx.random.seed(seed)
    torch.manual_seed(seed)

    # ---- Data ----------------------------------------------------------
    image_size = int(cfg["training"]["image_size"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"].get("num_workers", 4))
    accum_steps = int(cfg["training"].get("gradient_accumulation_steps", 1))

    metadata_dir = Path(cfg["paths"].get("metadata_dir", "data/metadata"))
    train_csv = metadata_dir / "splits" / "train.csv"
    val_csv = metadata_dir / "splits" / "val.csv"

    train_manifest = pd.read_csv(train_csv)
    val_manifest = pd.read_csv(val_csv)

    train_ds = SkinLesionDataset(train_manifest, transforms=build_train_transforms(image_size))
    val_ds = SkinLesionDataset(val_manifest, transforms=build_eval_transforms(image_size))

    sampler_cfg = cfg.get("sampler", {})
    use_sampler = bool(sampler_cfg.get("weighted", False))
    if use_sampler:
        sample_w = compute_sample_weights(
            train_manifest,
            NUM_CLASSES,
            critical_indices=CRITICAL_INDICES,
            critical_boost=float(sampler_cfg.get("critical_boost", 1.0)),
        )
        train_sampler = WeightedRandomSampler(
            weights=sample_w.tolist(),
            num_samples=len(train_ds),
            replacement=True,
        )
        logger.info("WeightedRandomSampler enabled (sample_weights min=%.6f max=%.6f)",
                    float(sample_w.min()), float(sample_w.max()))
    else:
        train_sampler = None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    # ---- Model ---------------------------------------------------------
    model_cfg = cfg["model"]
    backbone = model_cfg.get("backbone", "vit_large_patch14_518.dinov2")
    dtype_str = str(model_cfg.get("dtype", "bfloat16"))
    dtype = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}[dtype_str]

    model = build_model(backbone_name=backbone, num_classes=NUM_CLASSES, dtype=dtype)
    logger.info("Model %s, total params: %d", backbone, count_params(model))

    if init_from is not None:
        logger.info("Loading initial weights from %s", init_from)
        load_checkpoint(model, Path(init_from))

    # ---- Loss / class weights -----------------------------------------
    loss_cfg = cfg.get("loss", {})
    class_w = build_class_weights(
        train_manifest,
        critical_boost=float(loss_cfg.get("critical_class_boost", 1.5)),
    )
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))
    logger.info("Class weights: %s", np.asarray(class_w).tolist())
    loss_fn = make_loss_fn(model, class_w, label_smoothing=label_smoothing)
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    # On MLX 0.24 + DINOv2-L, mx.compile slows fwd+bwd ~4× after a few steps (graph rebuild
     # under value_and_grad with model.update). Default to False; can be re-enabled via config.
    use_compile = bool(cfg.get("strategy", {}).get("compile", False))

    def make_loss_and_grad():
        lg = nn.value_and_grad(model, loss_fn)
        return mx.compile(lg) if use_compile else lg

    loss_and_grad_compiled = make_loss_and_grad()
    if use_compile:
        logger.info("mx.compile enabled on loss+grad")

    # ---- Optimizer / schedule ------------------------------------------
    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg["scheduler"]
    strategy = cfg["strategy"]

    epochs = int(cfg["training"]["epochs"])
    phase1_epochs = int(strategy.get("phase1_epochs", 4))
    phase1_lr = float(strategy.get("phase1_lr", 1e-3))
    phase2_lr = float(strategy.get("phase2_lr", 1e-5))
    early_stop_patience = int(strategy.get("early_stopping_patience", 5))
    weight_decay = float(opt_cfg.get("weight_decay", 1e-4))

    starting_in_phase2 = start_epoch > phase1_epochs

    if starting_in_phase2:
        logger.info("Resuming directly in phase 2 at epoch %d (skipping phase 1).", start_epoch)
        unfreeze_all(model)
        optimizer = optim.AdamW(learning_rate=phase2_lr, weight_decay=weight_decay)
        cosine_t_max = max(1, epochs - phase1_epochs)
    else:
        freeze_backbone(model)
        optimizer = optim.AdamW(learning_rate=phase1_lr, weight_decay=weight_decay)
        cosine_t_max = 0

    logger.info("Trainable params: %d", count_params(model, trainable_only=True))

    # ---- MLflow + checkpoint paths -------------------------------------
    try:
        import mlflow

        tracking_uri = cfg.get("mlflow", {}).get("tracking_uri", "file:./mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(cfg.get("mlflow", {}).get("experiment_name", "skin-lesion-mlx"))
        mlflow_ctx = mlflow.start_run()
    except Exception as e:  # noqa: BLE001
        logger.warning("MLflow disabled: %s", e)
        mlflow = None
        mlflow_ctx = nullcontext()

    ckpt_dir = Path(cfg["paths"].get("checkpoint_dir", "models/mlx"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_model"
    last_path = ckpt_dir / "last_model"

    best_metric = -float("inf")
    epochs_since_improvement = 0

    with mlflow_ctx:
        if mlflow is not None:
            mlflow.log_params({
                "backbone": backbone,
                "dtype": dtype_str,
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
                "compile": use_compile,
                "seed": seed,
            })

        for epoch in range(start_epoch, epochs + 1):
            if not starting_in_phase2 and epoch == phase1_epochs + 1:
                logger.info("=== Phase 2: unfreezing backbone, lr=%.1e ===", phase2_lr)
                unfreeze_all(model)
                optimizer = optim.AdamW(learning_rate=phase2_lr, weight_decay=weight_decay)
                # Rebuild value_and_grad (and recompile) so it captures the new set of trainable params
                loss_and_grad_compiled = make_loss_and_grad()
                logger.info("Phase 2 trainable params: %d", count_params(model, trainable_only=True))

            phase = 1 if epoch <= phase1_epochs else 2
            t0 = time.time()
            train_loss = _train_one_epoch(
                model=model,
                loader=train_loader,
                loss_and_grad=loss_and_grad_compiled,
                optimizer=optimizer,
                dtype=dtype,
                accum_steps=accum_steps,
                log_prefix=f"[epoch {epoch}/{epochs} phase{phase}]",
            )
            val_metrics = evaluate(model, val_loader, class_w, label_smoothing, dtype=dtype)

            elapsed = time.time() - t0
            logger.info(
                "epoch %d/%d phase%d | train_loss=%.4f val_loss=%.4f val_auc=%.4f "
                "val_f1=%.4f val_critmin=%.3f | %.1fs",
                epoch, epochs, phase, train_loss, val_metrics.loss, val_metrics.macro_auc,
                val_metrics.macro_f1, val_metrics.critical_recall_min, elapsed,
            )

            if mlflow is not None:
                mlflow.log_metric("train/loss", train_loss, step=epoch)
                for k, v in val_metrics.summary().items():
                    mlflow.log_metric(f"val/{k}", v, step=epoch)

            meta = {
                "epoch": epoch,
                "phase": phase,
                "config": cfg,
                "val": val_metrics.summary(),
            }
            save_checkpoint(model, last_path, meta)

            score = val_metrics.macro_auc
            if not np.isnan(val_metrics.critical_recall_min):
                score = val_metrics.macro_auc + 0.5 * val_metrics.critical_recall_min
            if score > best_metric:
                best_metric = score
                epochs_since_improvement = 0
                save_checkpoint(model, best_path, {**meta, "score": score})
                logger.info("  ↳ new best (score=%.4f), saved to %s.safetensors", score, best_path)
            else:
                epochs_since_improvement += 1
                if phase == 2 and epochs_since_improvement >= early_stop_patience:
                    logger.info("Early stopping (no improvement for %d epochs)", early_stop_patience)
                    break

        if mlflow is not None:
            mlflow.log_artifact(str(best_path) + ".safetensors")

    return best_path.with_suffix(".safetensors")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training_mlx.yaml")
    p.add_argument("--init-from", default=None)
    p.add_argument("--start-epoch", type=int, default=1)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    train(args.config, init_from=args.init_from, start_epoch=args.start_epoch)
