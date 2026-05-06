"""Build the unified manifest + train/val/test splits from raw HAM10000 + ISIC 2020 dumps.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --no-isic   # HAM10000 only
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.splits import main  # noqa: E402

if __name__ == "__main__":
    main()
