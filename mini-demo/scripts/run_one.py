#!/usr/bin/env python3
"""CLI: run full pipeline on a single image."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import InspectionPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--category",
        default="auto",
        help="Part category or 'auto' (CLS-prototype routing; Out of Scope if none match)",
    )
    parser.add_argument("--no-vlm", action="store_true")
    parser.add_argument("--overlay-out", type=Path, default=None)
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Also call Grok for deep diagnosis (requires XAI_API_KEY)",
    )
    args = parser.parse_args()

    pipe = InspectionPipeline(load_vlm=not args.no_vlm)
    img = Image.open(args.image).convert("RGB")
    result = pipe.run(img, args.category)
    if args.deep and not result.out_of_scope:
        overlay = Image.fromarray(result.detection.overlay)
        result.grok = pipe.deep_analysis(img, result, overlay=overlay)
    print(json.dumps(result.summary(), indent=2))
    if args.overlay_out:
        Image.fromarray(result.detection.overlay).save(args.overlay_out)
        print(f"Wrote overlay → {args.overlay_out}")


if __name__ == "__main__":
    main()
