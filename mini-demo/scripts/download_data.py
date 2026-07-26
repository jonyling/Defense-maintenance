#!/usr/bin/env python3
"""Download MVTec AD categories used by the mini-demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CATEGORIES
from src.pipeline.data import download_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--categories",
        nargs="+",
        default=CATEGORIES,
        help="MVTec AD and/or VisA categories to fetch",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_all(args.categories, force=args.force)


if __name__ == "__main__":
    main()
