"""HAM10000 7-class taxonomy + ISIC 2020 mapping."""

from __future__ import annotations

NUM_CLASSES = 7

CLASS_NAMES: list[str] = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]

CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

LABELS_FR: dict[str, str] = {
    "nv": "Naevus mélanocytaire (grain de beauté)",
    "mel": "Mélanome",
    "bkl": "Kératose bénigne",
    "bcc": "Carcinome basocellulaire",
    "akiec": "Kératose actinique / Bowen",
    "vasc": "Lésion vasculaire",
    "df": "Dermatofibrome",
}

LABELS_EN: dict[str, str] = {
    "nv": "Melanocytic nevus",
    "mel": "Melanoma",
    "bkl": "Benign keratosis",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / Bowen's",
    "vasc": "Vascular lesion",
    "df": "Dermatofibroma",
}

# Cancereuses ou précancéreuses — recall surveillé (faux négatifs critiques)
CRITICAL_CLASSES: set[str] = {"mel", "bcc", "akiec"}
CRITICAL_INDICES: set[int] = {CLASS_TO_IDX[c] for c in CRITICAL_CLASSES}


def is_critical(label: str | int) -> bool:
    if isinstance(label, int):
        return label in CRITICAL_INDICES
    return label in CRITICAL_CLASSES


# ---- ISIC 2020 -> HAM10000 mapping --------------------------------------
# `diagnosis` column in ISIC 2020 metadata → HAM10000 class name.
# Entries not in this dict are dropped (ambiguous: 'unknown',
# 'atypical melanocytic proliferation', 'cafe-au-lait macule').
ISIC2020_TO_HAM: dict[str, str] = {
    "melanoma": "mel",
    "nevus": "nv",
    "seborrheic keratosis": "bkl",
    "lichenoid keratosis": "bkl",
    "solar lentigo": "bkl",
    "lentigo NOS": "bkl",
}


def map_isic2020_diagnosis(diagnosis: str | None) -> str | None:
    """Returns the HAM10000 class name for an ISIC 2020 `diagnosis` value, or None to drop."""
    if diagnosis is None:
        return None
    return ISIC2020_TO_HAM.get(str(diagnosis).strip().lower())
