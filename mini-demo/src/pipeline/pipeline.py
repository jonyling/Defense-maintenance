"""End-to-end inspection pipeline: route → detect → describe → retrieve."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from PIL import Image

from src.config import (
    CALIBRATION_MAX_IMAGES,
    CHECKPOINTS_DIR,
    DEVICE,
    MODEL_PROVENANCE,
    PROTOTYPE_MIN_SIMILARITY,
    RAG_INDEX_DIR,
    ROUTE_MIN_MARGIN,
)
from src.analysis.grok import GrokAnalyst, GrokDiagnosis
from src.pipeline.data import all_categories, load_image, split_train_calibration
from src.pipeline.describe import DefectDescriber, DefectDescription
from src.pipeline.detector import DetectionResult, PatchCoreDetector
from src.pipeline.features import DinoFeatureExtractor
from src.pipeline.threshold import reset_category, tune_category, tuning_readiness
from src.rag.retriever import ManualHit, ManualRAG, category_family

AUTO = "auto"


def discover_checkpoints() -> list[str]:
    """Categories with a saved bank (includes operator-added parts)."""
    if not CHECKPOINTS_DIR.is_dir():
        return []
    found = {
        p.name for p in CHECKPOINTS_DIR.iterdir() if (p / "memory_bank.npy").exists()
    }
    ordered = [c for c in all_categories() if c in found]
    return ordered + sorted(found - set(ordered))


@dataclass
class PipelineResult:
    detection: DetectionResult
    description: DefectDescription
    manual_hits: list[ManualHit]
    provenance: dict
    total_latency_ms: float
    out_of_scope: bool = False
    routed_category: Optional[str] = None
    route_scores: Optional[dict[str, float]] = None  # part-match similarity per category
    grok: Optional[GrokDiagnosis] = None

    def summary(self) -> dict:
        return {
            "out_of_scope": self.out_of_scope,
            "routed_category": self.routed_category,
            "route_scores": self.route_scores,
            "grok": self.grok.to_dict() if self.grok else None,
            "category": self.detection.category,
            "anomaly_score": self.detection.anomaly_score,
            "is_anomaly": self.detection.is_anomaly,
            "threshold": self.detection.threshold,
            "detection_latency_ms": self.detection.latency_ms,
            "total_latency_ms": self.total_latency_ms,
            "description": self.description.to_dict(),
            "manual_hits": [h.to_dict() for h in self.manual_hits],
            "provenance": self.provenance,
        }


class InspectionPipeline:
    def __init__(
        self,
        categories: Optional[list[str]] = None,
        load_vlm: bool = True,
        device: str = DEVICE,
    ):
        self.device = device
        self.categories = categories or discover_checkpoints()
        self.extractor = DinoFeatureExtractor(device=device)
        self.detectors: dict[str, PatchCoreDetector] = {}
        for cat in self.categories:
            ckpt = CHECKPOINTS_DIR / cat
            if (ckpt / "memory_bank.npy").exists():
                det = PatchCoreDetector(cat, extractor=self.extractor, device=device)
                det.load(ckpt)
                self.detectors[cat] = det
        self.describer = DefectDescriber(use_vlm=load_vlm, device=device)
        self.rag = ManualRAG()
        if (RAG_INDEX_DIR / "embeddings.npy").exists():
            self.rag.load(RAG_INDEX_DIR)
        self.grok = GrokAnalyst()
        self.last_similarities: dict[str, float] = {}

    def available_categories(self) -> list[str]:
        return sorted(self.detectors.keys())

    def train_category(
        self,
        category: str,
        max_train: int = 80,
        max_calib: int = CALIBRATION_MAX_IMAGES,
    ) -> dict:
        """Build or rebuild one category's bank in-process, then swap it in live."""
        bank_paths, calib_paths = split_train_calibration(category, max_train, max_calib)
        if not bank_paths:
            raise ValueError(f"No defect-free training images for '{category}'.")

        det = PatchCoreDetector(category, extractor=self.extractor, device=self.device)
        det.fit(
            [load_image(p) for p in bank_paths],
            calibration_images=[load_image(p) for p in calib_paths],
            show_progress=False,
        )
        det.save()
        self.detectors[category] = det
        if category not in self.categories:
            self.categories.append(category)
        return {
            "category": category,
            "n_bank": len(bank_paths),
            "n_calibration": len(calib_paths),
            "threshold": det.threshold,
            "bank_vectors": int(det.memory_bank.shape[0]),
            "calibration": det.calibration,
        }

    def tune_threshold(self, category: str, max_per_class: int = 40) -> dict:
        """Set the live decision threshold from confirmed defects for one category."""
        if category not in self.detectors:
            raise ValueError(
                f"No trained bank for '{category}'. Train the category first."
            )
        return tune_category(category, self.detectors[category], max_per_class=max_per_class)

    def reset_threshold(self, category: str) -> dict:
        """Restore the percentile threshold from calibration."""
        if category not in self.detectors:
            raise ValueError(f"No trained bank for '{category}'.")
        return reset_category(self.detectors[category])

    def threshold_readiness(self, category: str) -> tuple[bool, str]:
        if category not in self.detectors:
            return False, f"No trained bank for '{category}' yet — train first."
        return tuning_readiness(category, self.detectors[category])

    def deep_analysis(
        self,
        image: Image.Image,
        result: "PipelineResult",
        overlay: Optional[Image.Image] = None,
    ) -> GrokDiagnosis:
        """On-demand deep diagnosis via Grok, grounded on detector + manual evidence."""
        if not self.grok.enabled:
            return GrokDiagnosis(error="XAI_API_KEY not configured (.env)")
        category = result.routed_category or result.detection.category
        return self.grok.diagnose(
            image=image,
            category=category,
            anomaly_score=result.detection.anomaly_score,
            threshold=result.detection.threshold,
            is_anomaly=result.detection.is_anomaly,
            manual_excerpts=[h.to_dict() for h in result.manual_hits],
            crop=result.detection.crop,
            overlay=overlay,
        )

    def route(
        self, image: Image.Image
    ) -> tuple[Optional[str], dict[str, float], dict[str, DetectionResult]]:
        """
        Score the image against every trained bank; lowest score wins.

        DINOv2 features are extracted once and reused across all banks, so adding
        categories costs only a matmul each rather than a full forward pass.
        Returns (chosen_category or None if out-of-scope, scores, detections).
        """
        if not self.detectors:
            raise ValueError("No detectors loaded. Run scripts/train_patchcore.py first.")

        t0 = time.perf_counter()
        feats, grid, cls = self.extractor.extract_full(image)

        similarities: dict[str, float] = {}
        for cat, det in self.detectors.items():
            det.grid = grid
            similarities[cat] = det.prototype_similarity(cls)

        ranked = sorted(similarities.items(), key=lambda kv: -kv[1])
        best_cat, best_sim = ranked[0]
        second_sim = ranked[1][1] if len(ranked) > 1 else 0.0

        best_det = self.detectors[best_cat]
        best_det.grid = grid
        detections = {best_cat: best_det.predict_from_features(image, feats, t0)}
        self.last_similarities = similarities

        # Out of scope only when the image doesn't resemble any known part family,
        # or two families are indistinguishable. Anomaly score is deliberately not
        # used here so that a severely damaged part still routes to its own category.
        if best_sim < PROTOTYPE_MIN_SIMILARITY or (best_sim - second_sim) < ROUTE_MIN_MARGIN:
            return None, similarities, detections
        return best_cat, similarities, detections

    def run(self, image: Image.Image, category: str = AUTO) -> PipelineResult:
        t0 = time.perf_counter()
        route_scores: Optional[dict[str, float]] = None
        out_of_scope = False
        routed: Optional[str] = None

        if category in (AUTO, "", None):
            routed, route_scores, detections = self.route(image)
            if routed is None:
                out_of_scope = True
                # Use the least-bad bank only for a diagnostic heatmap
                detection = next(iter(detections.values()))
                detection = DetectionResult(
                    category="out_of_scope",
                    anomaly_score=detection.anomaly_score,
                    is_anomaly=True,
                    threshold=detection.threshold,
                    heatmap=detection.heatmap,
                    overlay=detection.overlay,
                    mask=detection.mask,
                    crop=detection.crop,
                    latency_ms=detection.latency_ms,
                )
                description = self.describer.describe(
                    image=image,
                    category="out_of_scope",
                    is_anomaly=True,
                    anomaly_score=detection.anomaly_score,
                    crop=detection.crop,
                    out_of_scope=True,
                    route_scores=route_scores,
                )
                total_ms = (time.perf_counter() - t0) * 1000
                return PipelineResult(
                    detection=detection,
                    description=description,
                    manual_hits=[],
                    provenance={
                        **MODEL_PROVENANCE,
                        "device": self.device,
                        "category": "out_of_scope",
                        "routing": "auto",
                        "route_scores": route_scores,
                    },
                    total_latency_ms=total_ms,
                    out_of_scope=True,
                    routed_category=None,
                    route_scores=route_scores,
                )
            category = routed
            detection = detections[category]
        else:
            if category not in self.detectors:
                raise ValueError(
                    f"No checkpoint for '{category}'. Available: {self.available_categories()}. "
                    "Run scripts/train_patchcore.py first."
                )
            detection = self.detectors[category].predict(image)
            routed = category

        description = self.describer.describe(
            image=image,
            category=category,
            is_anomaly=detection.is_anomaly,
            anomaly_score=detection.anomaly_score,
            crop=detection.crop,
            route_scores=route_scores,
        )
        hits: list[ManualHit] = []
        if self.rag.embeddings is not None:
            hits = self.rag.query_for_part(
                description.to_query(), category_family(category)
            )
        total_ms = (time.perf_counter() - t0) * 1000
        return PipelineResult(
            detection=detection,
            description=description,
            manual_hits=hits,
            provenance={
                **MODEL_PROVENANCE,
                "device": self.device,
                "category": category,
                "routing": "auto" if route_scores is not None else "manual",
                "route_scores": route_scores,
                "threshold_basis": self.detectors[category].calibration,
            },
            total_latency_ms=total_ms,
            out_of_scope=out_of_scope,
            routed_category=routed,
            route_scores=route_scores,
        )
