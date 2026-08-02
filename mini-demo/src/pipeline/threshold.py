"""Tune a category's decision threshold from operator-collected labels only."""

from __future__ import annotations

import numpy as np

from src.config import (
    SCORE_THRESHOLD_PERCENTILE,
    THRESHOLD_TUNE_MAX_FP,
    THRESHOLD_TUNE_MIN_DEFECTS,
    THRESHOLD_TUNE_MIN_NORMALS,
)
from src.pipeline.collect import LABEL_DEFECT, LABEL_GOOD, list_collected
from src.pipeline.data import load_image


def best_f1_threshold(
    y_true: np.ndarray, y_score: np.ndarray, max_fp_rate: float
) -> tuple[float | None, float, float]:
    """Maximise F1 subject to a false-alarm cap on normals. Returns (thr, f1, fp)."""
    scores = np.sort(y_score)
    candidates = np.unique(
        np.concatenate(
            [[scores[0] - 1e-6], (scores[:-1] + scores[1:]) / 2.0, [scores[-1] + 1e-6]]
        )
    )
    normals, defects = y_true == 0, y_true == 1
    n_defect = int(defects.sum())

    feasible: list[tuple[float, float, float]] = []
    for thr in candidates:
        pred = y_score >= thr
        fp_rate = float(pred[normals].mean()) if normals.any() else 0.0
        if fp_rate > max_fp_rate:
            continue
        tp = int((pred & defects).sum())
        if tp == 0:
            continue
        precision = tp / int(pred.sum())
        recall = tp / n_defect
        feasible.append((2 * precision * recall / (precision + recall), float(thr), fp_rate))

    if not feasible:
        return None, -1.0, 1.0
    best_f1 = max(f1 for f1, _, _ in feasible)
    plateau = [(thr, fp) for f1, thr, fp in feasible if f1 >= best_f1 - 1e-9]
    mid = plateau[len(plateau) // 2]
    return mid[0], best_f1, mid[1]


def _collected_tune_set(cat: str, max_per_class: int) -> tuple[list, list]:
    """Operator-confirmed defects and good images only — never public proxy labels."""
    defects = list_collected(cat, LABEL_DEFECT)[:max_per_class]
    goods = list_collected(cat, LABEL_GOOD)[:max_per_class]
    return defects, goods


def _restore_percentile(det, cat: str, reason: str) -> dict:
    fallback = det.calibration.get("percentile_threshold")
    if fallback is not None and det.threshold != fallback:
        det.set_threshold(
            float(fallback),
            {
                "source": "percentile (restored)",
                "objective": f"p{SCORE_THRESHOLD_PERCENTILE:.0f}",
            },
        )
        det.save()
    return {
        "category": cat,
        "tuned": False,
        "reason": reason,
        "threshold": det.threshold,
    }


def tune_category(cat: str, det, *, max_per_class: int | None = 40) -> dict:
    """Update `det`'s threshold from collected defects/goods only."""
    limit = max_per_class or 40
    defect_paths, normal_paths = _collected_tune_set(cat, limit)
    n_defect, n_normal = len(defect_paths), len(normal_paths)

    if n_defect < THRESHOLD_TUNE_MIN_DEFECTS or n_normal < THRESHOLD_TUNE_MIN_NORMALS:
        return _restore_percentile(
            det,
            cat,
            f"Need at least {THRESHOLD_TUNE_MIN_DEFECTS} collected defects and "
            f"{THRESHOLD_TUNE_MIN_NORMALS} collected defect-free images "
            f"(have {n_defect} defects, {n_normal} good).",
        )

    k = min(n_defect, n_normal)
    paths = normal_paths[:k] + defect_paths[:k]
    y_true = np.array([0] * k + [1] * k)
    y_score = np.array([det.predict(load_image(p)).anomaly_score for p in paths])
    thr, f1, fp = best_f1_threshold(y_true, y_score, THRESHOLD_TUNE_MAX_FP)

    if thr is None:
        return _restore_percentile(
            det,
            cat,
            f"No threshold keeps false alarms ≤ {THRESHOLD_TUNE_MAX_FP:.0%}. "
            "Keeping the percentile threshold.",
        )

    previous = det.threshold
    det.set_threshold(
        thr,
        {
            "source": "tuned on collected labels",
            "objective": "max_f1",
            "n_tuning_defects": k,
            "n_tuning_normals": k,
            "tuning_f1": float(f1),
            "tuning_fp_rate": float(fp),
        },
    )
    det.save()
    return {
        "category": cat,
        "tuned": True,
        "threshold": det.threshold,
        "previous_threshold": previous,
        "tuning_f1": float(f1),
        "tuning_fp_rate": float(fp),
        "n_tuning_defects": k,
        "n_tuning_normals": k,
    }


def reset_category(det) -> dict:
    """Restore the percentile threshold saved at calibration time."""
    cat = det.category
    fallback = det.calibration.get("percentile_threshold")
    if fallback is None:
        return {
            "category": cat,
            "reset": False,
            "reason": "No saved percentile threshold.",
            "threshold": det.threshold,
        }
    det.set_threshold(
        float(fallback),
        {
            "source": "percentile (restored)",
            "objective": f"p{SCORE_THRESHOLD_PERCENTILE:.0f}",
        },
    )
    det.save()
    return {"category": cat, "reset": True, "threshold": det.threshold}


def tuning_readiness(category: str, det, max_per_class: int | None = 40) -> tuple[bool, str]:
    """Whether collected labels are enough to update the decision threshold."""
    del det  # readiness is label-count based; bank existence checked by caller
    defects, goods = _collected_tune_set(category, max_per_class or 40)
    n_defect, n_normal = len(defects), len(goods)
    if n_defect < THRESHOLD_TUNE_MIN_DEFECTS or n_normal < THRESHOLD_TUNE_MIN_NORMALS:
        return False, (
            f"Need ≥{THRESHOLD_TUNE_MIN_DEFECTS} collected defects and "
            f"≥{THRESHOLD_TUNE_MIN_NORMALS} collected defect-free "
            f"(have {n_defect} / {n_normal})."
        )
    return True, f"Ready — {n_defect} collected defects, {n_normal} collected good."
