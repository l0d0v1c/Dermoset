"""Entry point: train the skin lesion classifier in MLX (DINOv2-L)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer_mlx import train  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training_pilot_mlx.yaml")
    p.add_argument("--init-from", default=None, help="Path to a .safetensors checkpoint.")
    p.add_argument("--start-epoch", type=int, default=1)
    args = p.parse_args()
    best = train(args.config, init_from=args.init_from, start_epoch=args.start_epoch)
    print(f"\nBest checkpoint: {best}")


if __name__ == "__main__":
    main()
