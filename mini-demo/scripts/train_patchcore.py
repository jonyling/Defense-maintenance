#!/usr/bin/env python3
"""Train PatchCore memory banks (DINOv2 features) per MVTec category."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CATEGORIES, CHECKPOINTS_DIR, DEVICE
from src.pipeline.data import available_categories, list_images, load_image
from src.pipeline.detector import PatchCoreDetector
from src.pipeline.features import DinoFeatureExtractor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument(
        "--max-train",
        type=int,
        default=80,
        help="Cap normal training images per category (speed)",
    )
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip categories that already have a saved memory bank",
    )
    args = parser.parse_args()

    categories = args.categories or available_categories() or CATEGORIES
    print(f"Device: {args.device} | categories: {categories}")
    extractor = DinoFeatureExtractor(device=args.device)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    for cat in categories:
        if args.skip_existing and (CHECKPOINTS_DIR / cat / "memory_bank.npy").exists():
            print(f"[skip] {cat} (checkpoint exists)")
            continue
        paths = list_images(cat, split="train", defect="good")
        if args.max_train:
            paths = paths[: args.max_train]
        print(f"\n=== Training {cat}: {len(paths)} normal images ===")
        images = [load_image(p) for p in paths]
        det = PatchCoreDetector(cat, extractor=extractor, device=args.device)
        det.fit(images)
        out = det.save()
        print(f"Saved {out} (threshold={det.threshold:.4f}, bank={det.memory_bank.shape})")


if __name__ == "__main__":
    main()
