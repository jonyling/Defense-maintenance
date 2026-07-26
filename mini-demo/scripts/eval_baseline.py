#!/usr/bin/env python3
"""Evaluate image-level AUROC / F1 on MVTec test splits; write reports/metrics.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CATEGORIES, CHECKPOINTS_DIR, DEVICE, REPORTS_DIR
from src.pipeline.data import available_categories, list_images, load_image, test_label
from src.pipeline.detector import PatchCoreDetector
from src.pipeline.features import DinoFeatureExtractor


def eval_category(cat: str, extractor: DinoFeatureExtractor, max_test: int | None) -> dict:
    det = PatchCoreDetector(cat, extractor=extractor, device=DEVICE)
    det.load(CHECKPOINTS_DIR / cat)
    good = list_images(cat, split="test", defect="good")
    bad = [p for p in list_images(cat, split="test", defect="*") if p.parent.name != "good"]
    if max_test:
        # Balanced sample: half normal / half anomaly (or as many as available)
        n_each = max(1, max_test // 2)
        paths = good[:n_each] + bad[:n_each]
    else:
        paths = good + bad
    y_true, y_score, y_pred = [], [], []
    latencies = []
    for p in paths:
        img = load_image(p)
        result = det.predict(img)
        y_true.append(test_label(p))
        y_score.append(result.anomaly_score)
        y_pred.append(1 if result.is_anomaly else 0)
        latencies.append(result.latency_ms)
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    y_pred = np.array(y_pred)
    auroc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "category": cat,
        "n_test": int(len(paths)),
        "n_anomaly": int(y_true.sum()),
        "n_normal": int((1 - y_true).sum()),
        "auroc": auroc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "threshold": det.threshold,
        "latency_ms_mean": float(np.mean(latencies)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
    }


def write_markdown(results: list[dict], path: Path) -> None:
    import numpy as _np

    from src.config import (
        DINO_MODEL_ID,
        FEATURE_LAYERS,
        IMAGE_SIZE,
        NEIGHBOURHOOD,
        SCORE_THRESHOLD_PERCENTILE,
        XAI_MODEL,
    )

    aurocs = [r["auroc"] for r in results if not _np.isnan(r["auroc"])]
    f1s = [r["f1"] for r in results]
    lat = [r["latency_ms_mean"] for r in results]

    lines = [
        "# Halfway-stack metrics (proxy data)",
        "",
        "> **Caveat:** Results are on public **MVTec AD** and **VisA** categories.",
        "> They do **not** represent SAF operational performance. Domain gap is expected.",
        "",
        f"Device: `{DEVICE}` · categories evaluated: **{len(results)}**",
        "",
        f"**Mean AUROC {_np.mean(aurocs):.3f}** · mean F1 {_np.mean(f1s):.3f} "
        f"· mean latency {_np.mean(lat):.0f} ms",
        "",
        "| Category | N test | AUROC | Precision | Recall | F1 | Mean latency (ms) |",
        "|----------|--------|-------|-----------|--------|----|-------------------|",
    ]
    for r in results:
        lines.append(
            f"| {r['category']} | {r['n_test']} | {r['auroc']:.3f} | {r['precision']:.3f} | "
            f"{r['recall']:.3f} | {r['f1']:.3f} | {r['latency_ms_mean']:.0f} |"
        )
    lines += [
        "",
        "## Method",
        f"- Backbone: `{DINO_MODEL_ID}`, input {IMAGE_SIZE}px",
        f"- Features: hidden layers {FEATURE_LAYERS} concatenated, "
        f"{NEIGHBOURHOOD}x{NEIGHBOURHOOD} local neighbourhood aggregation (PatchCore recipe)",
        "- Anomaly: coreset memory bank + kNN patch distance (GPU matmul on L2-normalized features)",
        f"- Threshold: {SCORE_THRESHOLD_PERCENTILE:.0f}th percentile of training-normal scores",
        "- Routing: nearest-normal across all banks + CLS-prototype out-of-scope gate",
        f"- Deep diagnosis: `{XAI_MODEL}` (external API, preview only)",
        "",
        "## Interpretation",
        "Image-level AUROC is threshold-free and is the fair headline number. Precision/recall",
        "depend on the automatically fitted threshold, which is deliberately recall-leaning:",
        "borderline calls are escalated to the deep-analysis step rather than silently passed.",
        "",
        "## Mapping to full SAF stack",
        "This build covers auto part routing, anomaly scoring + heatmap, local screening,",
        "manual retrieval, and LLM root-cause analysis. Full feasibility adds Grounded-SAM",
        "localisation, an on-premise VLM replacing the external LLM, multimodal RAG over real",
        "publications, the security documentation package, and a contingent real-data pilot.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--max-test", type=int, default=60)
    args = parser.parse_args()

    categories = args.categories or [
        c for c in available_categories() if (CHECKPOINTS_DIR / c).exists()
    ] or CATEGORIES
    extractor = DinoFeatureExtractor(device=DEVICE)
    results = []
    for cat in categories:
        print(f"Evaluating {cat}...")
        results.append(eval_category(cat, extractor, args.max_test))
        print(results[-1])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(results, REPORTS_DIR / "metrics.md")
    print(f"Wrote {REPORTS_DIR / 'metrics.md'}")


if __name__ == "__main__":
    main()
