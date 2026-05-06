"""Dermoset v1 taxonomy — 8 classes, including SCC split out from akiec."""

from __future__ import annotations

NUM_CLASSES = 8

# Order matches typical clinical hierarchy: common benign → critical → rare benign
CLASS_NAMES: list[str] = ["NV", "MEL", "BCC", "AK", "SCC", "BKL", "DF", "VASC"]

CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

LABELS_FR: dict[str, str] = {
    "NV":   "Naevus mélanocytaire (grain de beauté)",
    "MEL":  "Mélanome",
    "BCC":  "Carcinome basocellulaire",
    "AK":   "Kératose actinique",
    "SCC":  "Carcinome épidermoïde (cellules squameuses)",
    "BKL":  "Kératose bénigne",
    "DF":   "Dermatofibrome",
    "VASC": "Lésion vasculaire",
}

LABELS_EN: dict[str, str] = {
    "NV":   "Melanocytic nevus",
    "MEL":  "Melanoma",
    "BCC":  "Basal cell carcinoma",
    "AK":   "Actinic keratosis",
    "SCC":  "Squamous cell carcinoma",
    "BKL":  "Benign keratosis",
    "DF":   "Dermatofibroma",
    "VASC": "Vascular lesion",
}

# Cancereuses ou précancéreuses — recall surveillé (faux négatifs critiques)
CRITICAL_CLASSES: set[str] = {"MEL", "BCC", "AK", "SCC"}
CRITICAL_INDICES: set[int] = {CLASS_TO_IDX[c] for c in CRITICAL_CLASSES}


def is_critical(label: str | int) -> bool:
    if isinstance(label, int):
        return label in CRITICAL_INDICES
    return label in CRITICAL_CLASSES
