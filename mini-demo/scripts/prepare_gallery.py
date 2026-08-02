#!/usr/bin/env python3
"""Copy a small seeded gallery of good/bad MVTec images for the Gradio demo."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EXAMPLES_DIR
from src.pipeline.data import available_categories, list_images


def main():
    if EXAMPLES_DIR.exists():
        shutil.rmtree(EXAMPLES_DIR)
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for cat in available_categories():
        # A freshly collected category may have no test split yet; fall back to a
        # defect-free training image so it still shows up in the gallery.
        good = list_images(cat, "test", "good")[:1] or list_images(cat, "train", "good")[:1]
        bad = [p for p in list_images(cat, "test", "*") if p.parent.name != "good"][:2]
        if not good and not bad:
            print(f"[skip] {cat} (no images)")
            continue
        for p in good + bad:
            label = "good" if p.parent.name == "good" else p.parent.name
            dest = EXAMPLES_DIR / f"{cat}__{label}__{p.name}"
            shutil.copy2(p, dest)
            n += 1
    print(f"Gallery ready: {n} images in {EXAMPLES_DIR}")


if __name__ == "__main__":
    main()
