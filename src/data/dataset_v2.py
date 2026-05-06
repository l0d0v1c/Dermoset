"""PyTorch dataset for the dermoset v1 manifest.

The dermoset manifest is a parquet file with columns:
    src_id, source, modality, label, patient_id, dst_path, split
where `dst_path` is a path relative to the dataset root (e.g. `processed/isic2019/foo.jpg`)
and `label` is one of NV, MEL, BCC, AK, SCC, BKL, DF, VASC.

Albumentations 2.x API is used (RandomResizedCrop(size=...), CoarseDropout(*_range=...)).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from src.data.taxonomy_v2 import CLASS_TO_IDX, NUM_CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transforms(image_size: int = 518) -> A.Compose:
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_AREA),
            A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=cv2.BORDER_REFLECT_101),
            A.RandomResizedCrop(size=(image_size, image_size), scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.7),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(16, 64), hole_width_range=(16, 64), p=0.3),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_eval_transforms(image_size: int = 518) -> A.Compose:
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_AREA),
            A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=cv2.BORDER_REFLECT_101),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class DermosetDataset(Dataset):
    """Loads dermoset images from disk on the fly via the manifest."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        dataset_root: Path | str,
        transforms: A.Compose | None = None,
    ):
        self.df = manifest.reset_index(drop=True)
        self.root = Path(dataset_root)
        if "dst_path" not in self.df.columns or "label" not in self.df.columns:
            raise ValueError("manifest must have 'dst_path' and 'label' columns")
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int | str]:
        row = self.df.iloc[idx]
        rel = row["dst_path"]
        path = self.root / rel
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transforms is not None:
            out = self.transforms(image=img)
            img_t = out["image"]
        else:
            img_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        label_str = str(row["label"])
        label_idx = CLASS_TO_IDX[label_str]
        return {
            "image": img_t,
            "label": torch.tensor(label_idx, dtype=torch.long),
            "image_path": str(path),
        }


def load_split_manifest(
    parquet_path: Path | str,
    split: str,
    dataset_root: Path | str | None = None,
) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    df = df[df["split"] == split].copy()
    if df.empty:
        raise ValueError(f"No rows for split={split} in {parquet_path}")
    df = df[df["label"].isin(CLASS_TO_IDX.keys())].copy()
    df["label_idx"] = df["label"].map(CLASS_TO_IDX).astype(int)

    if dataset_root is not None:
        root = Path(dataset_root)
        before = len(df)
        df = df[df["dst_path"].apply(lambda p: (root / p).exists())].copy()
        dropped = before - len(df)
        if dropped:
            import logging

            logging.getLogger(__name__).warning(
                "Dropped %d/%d %s rows whose image files are missing under %s",
                dropped, before, split, root,
            )
    return df


def compute_class_weights(manifest: pd.DataFrame, num_classes: int = NUM_CLASSES) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.float64)
    for c in manifest["label"].map(CLASS_TO_IDX).astype(int).values:
        counts[c] += 1
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return weights.astype(np.float32)


def compute_sample_weights(
    manifest: pd.DataFrame,
    num_classes: int = NUM_CLASSES,
    critical_indices: Iterable[int] | None = None,
    critical_boost: float = 1.0,
) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.float64)
    for c in manifest["label"].map(CLASS_TO_IDX).astype(int).values:
        counts[c] += 1
    counts = np.maximum(counts, 1.0)

    class_w = 1.0 / counts
    if critical_indices is not None and critical_boost != 1.0:
        for idx in critical_indices:
            class_w[idx] *= critical_boost

    labels = manifest["label"].map(CLASS_TO_IDX).astype(int).values
    return class_w[labels].astype(np.float64)
