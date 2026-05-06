"""PyTorch Dataset + albumentations transforms for skin lesion images."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transforms(image_size: int = 1024) -> A.Compose:
    # Note: albumentations 1.4.1 API (skinrisk env) — RandomResizedCrop uses height/width,
    # CoarseDropout uses max_*/min_* instead of *_range.
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_AREA),
            A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=cv2.BORDER_REFLECT_101),
            A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.7),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.CoarseDropout(max_holes=4, max_height=64, max_width=64, min_holes=1, min_height=16, min_width=16, p=0.3),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_eval_transforms(image_size: int = 1024) -> A.Compose:
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_AREA),
            A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=cv2.BORDER_REFLECT_101),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class SkinLesionDataset(Dataset):
    """Reads images from disk on the fly. Manifest must have `image_path` and `label_idx` columns."""

    def __init__(self, manifest: pd.DataFrame | str | Path, transforms: A.Compose | None = None):
        if isinstance(manifest, (str, Path)):
            manifest = pd.read_csv(manifest)
        self.df = manifest.reset_index(drop=True)
        if "image_path" not in self.df.columns or "label_idx" not in self.df.columns:
            raise ValueError("manifest must have 'image_path' and 'label_idx' columns")
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int | str]:
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        label = int(row["label_idx"])

        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transforms is not None:
            out = self.transforms(image=img)
            img_t = out["image"]
        else:
            img_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        return {
            "image": img_t,
            "label": torch.tensor(label, dtype=torch.long),
            "image_path": image_path,
        }


def compute_class_weights(manifest: pd.DataFrame, num_classes: int) -> np.ndarray:
    """Inverse-frequency weights for weighted CE."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for c in manifest["label_idx"].astype(int).values:
        counts[c] += 1
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return weights.astype(np.float32)


def compute_sample_weights(
    manifest: pd.DataFrame,
    num_classes: int,
    critical_indices: set[int] | None = None,
    critical_boost: float = 1.0,
) -> np.ndarray:
    """Per-sample weights for WeightedRandomSampler.

    Each sample's weight is the inverse of its class frequency, optionally boosted further for
    samples belonging to the clinically-critical classes. Resulting in ~uniform class sampling
    within each epoch (with critical classes slightly oversampled if boost > 1).
    """
    counts = np.zeros(num_classes, dtype=np.float64)
    for c in manifest["label_idx"].astype(int).values:
        counts[c] += 1
    counts = np.maximum(counts, 1.0)

    class_w = 1.0 / counts  # inverse frequency
    if critical_indices is not None and critical_boost != 1.0:
        for idx in critical_indices:
            class_w[idx] *= critical_boost

    labels = manifest["label_idx"].astype(int).values
    sample_w = class_w[labels]
    return sample_w.astype(np.float64)
