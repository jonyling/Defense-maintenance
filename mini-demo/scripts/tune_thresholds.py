#!/usr/bin/env python3
"""Optional CLI for src.pipeline.threshold — prefer the Gradio study buttons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import SCORE_THRESHOLD_PERCENTILE
from src.pipeline.pipeline import InspectionPipeline
from src.pipeline.threshold import reset_category, tune_category


def main():
    parser = argparse.ArgumentParser(
        description="Tune or reset thresholds from collected labels (same as Gradio)."
    )
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--max-per-class", type=int, default=40)
    parser.add_argument(
        "--reset",
        action="store_true",
        help=f"Restore p{SCORE_THRESHOLD_PERCENTILE:.0f} percentile thresholds",
    )
    args = parser.parse_args()

    pipe = InspectionPipeline(load_vlm=False)
    categories = args.categories or pipe.available_categories()
    if not categories:
        raise SystemExit("No checkpoints found. Run scripts/train_patchcore.py first.")

    for cat in categories:
        det = pipe.detectors[cat]
        if args.reset:
            r = reset_category(det)
            if r["reset"]:
                print(f"[reset] {cat} -> {r['threshold']:.4f}")
            else:
                print(f"[skip] {cat} — {r['reason']}")
            continue

        print(f"Tuning {cat} (collected labels only)...")
        r = tune_category(cat, det, max_per_class=args.max_per_class)
        if r["tuned"]:
            print(
                f"  {r['previous_threshold']:.4f} -> {r['threshold']:.4f} "
                f"(F1 {r['tuning_f1']:.3f}, FP {r['tuning_fp_rate']:.0%})"
            )
        else:
            print(f"  kept {r['threshold']:.4f} — {r['reason']}")


if __name__ == "__main__":
    main()
