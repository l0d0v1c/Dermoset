"""Entry point for training the skin lesion classifier.

Usage:
    python scripts/train.py --config configs/training.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow `python scripts/train.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import train  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    p = argparse.ArgumentParser(description="Train the skin lesion classifier.")
    p.add_argument("--config", default="configs/training.yaml")
    p.add_argument("--init-from", default=None, help="Path to a checkpoint to load weights from.")
    p.add_argument("--start-epoch", type=int, default=1, help="Epoch to start at; >phase1_epochs skips phase 1.")
    args = p.parse_args()

    best_path = train(args.config, init_from=args.init_from, start_epoch=args.start_epoch)
    print(f"\nBest checkpoint: {best_path}")


if __name__ == "__main__":
    main()
