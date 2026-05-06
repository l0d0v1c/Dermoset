"""Build a unified manifest from HAM10000 + ISIC 2020 and produce train/val/test splits.

Outputs CSV manifests in `data/metadata/`:
- manifest.csv         : full unified manifest (image_path, label_str, label_idx, source, lesion_id)
- splits/train.csv
- splits/val.csv
- splits/test.csv

Stratification :
- Stratified by class label (the 7 HAM classes).
- Group-aware on `lesion_id` for HAM10000 entries (multiple photos per lesion exist there) so
  the same lesion never appears in two splits.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.data.taxonomy import CLASS_TO_IDX, map_isic2020_diagnosis

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _find_ham_image_dir(root: Path) -> Path:
    """HAM10000 Kaggle dump unzips to {root}/HAM10000_images_part_1 + part_2.
    We accept several layouts."""
    candidates = [
        root / "HAM10000_images_part_1",
        root,
    ]
    for c in candidates:
        if c.exists() and any(c.glob("*.jpg")):
            return c
    raise FileNotFoundError(f"Could not locate HAM10000 image directory under {root}")


def build_ham_manifest(ham_root: Path) -> pd.DataFrame:
    """Build manifest rows for HAM10000."""
    metadata_csv = ham_root / "HAM10000_metadata.csv"
    if not metadata_csv.exists():
        # Some Kaggle dumps name it differently
        alt = list(ham_root.glob("HAM10000_metadata*.csv"))
        if not alt:
            raise FileNotFoundError(f"HAM10000_metadata.csv not found in {ham_root}")
        metadata_csv = alt[0]

    df = pd.read_csv(metadata_csv)
    # Expected columns: lesion_id, image_id, dx, dx_type, age, sex, localization
    if "dx" not in df.columns or "image_id" not in df.columns:
        raise ValueError(f"Unexpected HAM10000 metadata schema: {df.columns.tolist()}")

    img_dirs = [d for d in [
        ham_root / "HAM10000_images_part_1",
        ham_root / "HAM10000_images_part_2",
        ham_root / "HAM10000_images",
        ham_root,
    ] if d.exists()]

    def resolve(image_id: str) -> str | None:
        for d in img_dirs:
            p = d / f"{image_id}.jpg"
            if p.exists():
                return str(p.resolve())
        return None

    df["image_path"] = df["image_id"].apply(resolve)
    missing = df["image_path"].isna().sum()
    if missing:
        logger.warning("HAM10000: %d images referenced in metadata are missing on disk", missing)
    df = df.dropna(subset=["image_path"]).copy()

    df["label_str"] = df["dx"].astype(str)
    df = df[df["label_str"].isin(CLASS_TO_IDX)].copy()
    df["label_idx"] = df["label_str"].map(CLASS_TO_IDX).astype(int)
    df["source"] = "ham10000"
    df = df.rename(columns={"lesion_id": "lesion_id"})
    if "lesion_id" not in df.columns:
        df["lesion_id"] = df["image_id"]

    return df[["image_path", "label_str", "label_idx", "source", "lesion_id", "image_id"]]


def build_isic2020_manifest(isic_root: Path) -> pd.DataFrame:
    """Build manifest rows for ISIC 2020 (cdeotte/jpeg-melanoma-1024x1024 layout)."""
    train_csv = isic_root / "train.csv"
    if not train_csv.exists():
        alt = list(isic_root.glob("train*.csv"))
        if not alt:
            raise FileNotFoundError(f"train.csv not found in {isic_root}")
        train_csv = alt[0]

    df = pd.read_csv(train_csv)
    # Schema in cdeotte/jpeg-melanoma-1024x1024:
    # image_name, patient_id, sex, age_approx, anatom_site_general_challenge,
    # diagnosis, benign_malignant, target, tfrecord, width, height
    if "diagnosis" not in df.columns or "image_name" not in df.columns:
        raise ValueError(f"Unexpected ISIC 2020 metadata schema: {df.columns.tolist()}")

    img_dir = None
    for cand in (isic_root / "train", isic_root / "jpeg" / "train", isic_root):
        if cand.exists() and any(cand.glob("*.jpg")):
            img_dir = cand
            break
    if img_dir is None:
        raise FileNotFoundError(f"Could not locate ISIC 2020 image directory under {isic_root}")

    df["image_path"] = df["image_name"].apply(lambda x: str((img_dir / f"{x}.jpg").resolve()))
    df = df[df["image_path"].apply(lambda p: Path(p).exists())].copy()

    df["label_str"] = df["diagnosis"].apply(map_isic2020_diagnosis)
    df = df.dropna(subset=["label_str"]).copy()
    df["label_idx"] = df["label_str"].map(CLASS_TO_IDX).astype(int)
    df["source"] = "isic2020"
    # ISIC 2020 has patient_id but lesion_id ≈ image_name (1 photo per lesion in this dataset)
    df["lesion_id"] = df["image_name"]
    df["image_id"] = df["image_name"]

    return df[["image_path", "label_str", "label_idx", "source", "lesion_id", "image_id"]]


def stratified_group_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split honoring `lesion_id` groups.

    Strategy: 5 group folds → take 1 fold (~20%) and split it 75/25 into val/test
    (so ~15% / ~5%), then re-balance via a second split pass to land near 70/15/15.

    Simpler equivalent: do StratifiedGroupKFold with n_splits=20 (5% folds) and pick
    the right number of folds for each split. We use that approach.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    df = df.reset_index(drop=True)

    n_splits = 20  # 5% folds
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(df), dtype=int)
    for fold_idx, (_, test_idx) in enumerate(sgkf.split(df, df["label_idx"], groups=df["lesion_id"])):
        folds[test_idx] = fold_idx

    # 14 folds train, 3 folds val, 3 folds test  → 70/15/15
    train_folds = set(range(0, 14))
    val_folds = set(range(14, 17))
    test_folds = set(range(17, 20))

    train_df = df.iloc[np.where(np.isin(folds, list(train_folds)))[0]].copy()
    val_df = df.iloc[np.where(np.isin(folds, list(val_folds)))[0]].copy()
    test_df = df.iloc[np.where(np.isin(folds, list(test_folds)))[0]].copy()

    # Sanity: no lesion overlap
    for a_name, a in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for b_name, b in [("val", val_df), ("test", test_df), ("train", train_df)]:
            if a_name == b_name:
                continue
            overlap = set(a["lesion_id"]) & set(b["lesion_id"])
            if overlap:
                logger.warning("%s/%s lesion_id overlap: %d", a_name, b_name, len(overlap))

    return train_df, val_df, test_df


def class_distribution(df: pd.DataFrame) -> dict[str, int]:
    return df["label_str"].value_counts().to_dict()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ham-root", type=Path, default=Path("data/raw/ham10000"))
    p.add_argument("--isic-root", type=Path, default=Path("data/raw/isic2020_1024"))
    p.add_argument("--metadata-out", type=Path, default=Path("data/metadata"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-isic", action="store_true", help="Build manifest from HAM10000 only.")
    args = p.parse_args()

    args.metadata_out.mkdir(parents=True, exist_ok=True)
    (args.metadata_out / "splits").mkdir(parents=True, exist_ok=True)

    parts: list[pd.DataFrame] = []
    logger.info("Building HAM10000 manifest from %s", args.ham_root)
    parts.append(build_ham_manifest(args.ham_root))
    if not args.no_isic:
        logger.info("Building ISIC 2020 manifest from %s", args.isic_root)
        parts.append(build_isic2020_manifest(args.isic_root))

    manifest = pd.concat(parts, ignore_index=True)
    manifest.to_csv(args.metadata_out / "manifest.csv", index=False)
    logger.info("Total samples: %d", len(manifest))
    logger.info("Class distribution: %s", class_distribution(manifest))

    train, val, test = stratified_group_split(manifest, seed=args.seed)
    train.to_csv(args.metadata_out / "splits" / "train.csv", index=False)
    val.to_csv(args.metadata_out / "splits" / "val.csv", index=False)
    test.to_csv(args.metadata_out / "splits" / "test.csv", index=False)

    logger.info("train=%d val=%d test=%d", len(train), len(val), len(test))
    for name, d in [("train", train), ("val", val), ("test", test)]:
        logger.info("  %-5s class dist: %s", name, class_distribution(d))


if __name__ == "__main__":
    main()
