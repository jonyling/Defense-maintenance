#!/usr/bin/env python3
"""
Train PatchCore memory banks (DINOv2 features), one per part category.

Covers both the public proxy categories and any category the operator has built
up through the app, including ones that exist only as collected images.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CALIBRATION_MAX_IMAGES, CHECKPOINTS_DIR, DEVICE
from src.pipeline.data import (
    categories_with_data,
    load_image,
    split_train_calibration,
    train_normal_paths,
)
from src.pipeline.detector import PatchCoreDetector
from src.pipeline.features import DinoFeatureExtractor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Defaults to every category with defect-free training images",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=80,
        help="Cap normal images used to build the memory bank (speed)",
    )
    parser.add_argument(
        "--max-calib",
        type=int,
        default=CALIBRATION_MAX_IMAGES,
        help=(
            "Cap normal images used to calibrate the threshold. Taken from the "
            "train split AFTER the bank images, so the two sets never overlap."
        ),
    )
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip categories that already have a saved memory bank",
    )
    args = parser.parse_args()

    # Every category with training images — NOT only those that already have a
    # checkpoint, or a newly added category could never get its first bank.
    categories = categories_with_data(args.categories)
    if args.categories:
        missing = [c for c in args.categories if c not in categories]
        if missing:
            print(f"[warn] no defect-free training images for {missing}; skipping")
    if not categories:
        raise SystemExit(
            "No categories with training images. Run scripts/download_data.py, or "
            "collect defect-free images for a new part through the app."
        )

    print(f"Device: {args.device} | categories: {categories}")
    extractor = DinoFeatureExtractor(device=args.device)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    for cat in categories:
        if args.skip_existing and (CHECKPOINTS_DIR / cat / "memory_bank.npy").exists():
            print(f"[skip] {cat} (checkpoint exists)")
            continue
        bank_paths, calib_paths = split_train_calibration(cat, args.max_train, args.max_calib)
        if not bank_paths:
            print(f"[skip] {cat} (no defect-free images)")
            continue
        _, collected = train_normal_paths(cat)
        provenance = f", {len(collected)} operator-collected" if collected else ""
        print(
            f"\n=== Training {cat}: {len(bank_paths)} bank + "
            f"{len(calib_paths)} calibration normal images{provenance} ==="
        )
        det = PatchCoreDetector(cat, extractor=extractor, device=args.device)
        det.fit(
            [load_image(p) for p in bank_paths],
            calibration_images=[load_image(p) for p in calib_paths],
        )
        out = det.save()
        cal = det.calibration
        print(
            f"Saved {out} (threshold={det.threshold:.4f} via {cal.get('source')} "
            f"on {cal.get('n_calibration_images')} images, bank={det.memory_bank.shape})"
        )


if __name__ == "__main__":
    main()
