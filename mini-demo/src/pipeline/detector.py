"""PatchCore-style anomaly detection on DINOv2 patch features."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.random_projection import SparseRandomProjection
from tqdm import tqdm

from src.config import (
    CALIBRATION_HOLDOUT_FRACTION,
    CALIBRATION_MIN_IMAGES,
    CHECKPOINTS_DIR,
    CORESSET_RATIO,
    DEVICE,
    DINO_MODEL_ID,
    IMAGE_SIZE,
    NUM_NEIGHBORS,
    SCORE_THRESHOLD_PERCENTILE,
)
from src.pipeline.features import DinoFeatureExtractor


@dataclass
class DetectionResult:
    category: str
    anomaly_score: float
    is_anomaly: bool
    threshold: float
    # HxW float in [0, 1] at original image size. Absolute scale: 0.5 is exactly
    # the decision threshold, so colour is comparable across images.
    heatmap: np.ndarray
    overlay: np.ndarray  # HxW RGB uint8
    mask: np.ndarray  # HxW bool — all False when the verdict is NORMAL
    crop: Optional[Image.Image]  # None when the verdict is NORMAL
    latency_ms: float


def _greedy_coreset(features: np.ndarray, ratio: float, seed: int = 42) -> np.ndarray:
    """Approximate greedy coreset selection (PatchCore-style)."""
    n = features.shape[0]
    target = max(1, int(n * ratio))
    if target >= n:
        return features

    rng = np.random.default_rng(seed)
    if features.shape[1] > 128:
        projector = SparseRandomProjection(n_components=128, random_state=seed)
        projected = projector.fit_transform(features).astype(np.float32)
    else:
        projected = features.astype(np.float32)

    selected = np.zeros(target, dtype=np.int64)
    selected[0] = int(rng.integers(0, n))
    dists = np.linalg.norm(projected - projected[selected[0]], axis=1)
    for i in range(1, target):
        idx = int(np.argmax(dists))
        selected[i] = idx
        dists = np.minimum(dists, np.linalg.norm(projected - projected[idx], axis=1))
    return features[selected]


class PatchCoreDetector:
    """One-class PatchCore memory bank per category (GPU-accelerated scoring)."""

    def __init__(
        self,
        category: str,
        extractor: Optional[DinoFeatureExtractor] = None,
        device: str = DEVICE,
    ):
        self.category = category
        self.device = device
        self.extractor = extractor or DinoFeatureExtractor(device=device)
        self.memory_bank: Optional[np.ndarray] = None
        self._bank_t: Optional[torch.Tensor] = None
        self.prototype: Optional[np.ndarray] = None
        self.threshold: float = 0.5
        # Median calibration score. Sets the heatmap colour span together with the
        # threshold; None means a legacy checkpoint without calibration stats.
        self.calib_median: Optional[float] = None
        self.calib_spread: Optional[float] = None
        # Held-out normal scores kept so the operating point can be re-swept
        # without re-running the backbone.
        self.calib_scores: Optional[np.ndarray] = None
        self.calibration: dict = {}
        self.grid: tuple[int, int] = (IMAGE_SIZE // 14, IMAGE_SIZE // 14)
        self.backbone_id = DINO_MODEL_ID

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        normal_images: list[Image.Image],
        calibration_images: Optional[list[Image.Image]] = None,
        show_progress: bool = True,
    ) -> None:
        """
        Build the memory bank, then fit the threshold on normals held out of it.

        Scoring the bank images against their own patches puts every score near
        zero and collapses the spread, so a percentile of those scores lands far
        below where unseen defect-free parts actually sit — the threshold ends up
        far too low and clean parts get flagged. Calibration images must therefore
        never be in the bank.
        """
        bank_images = list(normal_images)
        calib_images = list(calibration_images or [])

        if len(calib_images) >= CALIBRATION_MIN_IMAGES:
            source = "disjoint-train-split"
        elif len(bank_images) > CALIBRATION_MIN_IMAGES + 1:
            # Too few spare normals for this category: give up some bank size
            # rather than fall back to in-sample calibration.
            n_hold = max(
                CALIBRATION_MIN_IMAGES,
                int(len(bank_images) * CALIBRATION_HOLDOUT_FRACTION),
            )
            n_hold = min(n_hold, len(bank_images) - 1)
            calib_images = bank_images[-n_hold:] + calib_images
            bank_images = bank_images[:-n_hold]
            source = "holdout-from-bank"
        else:
            source = "in-sample (UNCALIBRATED — too few normal images)"

        iterator = (
            tqdm(bank_images, desc=f"fit/{self.category}") if show_progress else bank_images
        )
        feats_list = []
        cls_list = []
        for img in iterator:
            feats, self.grid, cls = self.extractor.extract_full(img)
            feats_list.append(feats)
            cls_list.append(cls)
        self.memory_bank = _greedy_coreset(np.concatenate(feats_list, axis=0), CORESSET_RATIO)
        self._bank_t = None

        if calib_images:
            calib_scores = []
            for img in calib_images:
                feats, self.grid, cls = self.extractor.extract_full(img)
                cls_list.append(cls)
                calib_scores.append(self.score_features(feats)[0])
            scores = np.asarray(calib_scores, dtype=np.float64)
        else:
            scores = np.asarray([self.score_features(f)[0] for f in feats_list])

        # The prototype only drives part routing, so every normal image can feed it.
        proto = np.mean(np.stack(cls_list), axis=0)
        self.prototype = proto / (np.linalg.norm(proto) + 1e-8)

        self.threshold = float(np.percentile(scores, SCORE_THRESHOLD_PERCENTILE))
        self.calib_median = float(np.median(scores))
        # Colour contrast is pinned to the spread of normal scores, not to the
        # operating threshold, so tuning the threshold later cannot wash the
        # heatmap out or saturate it.
        self.calib_spread = float(
            max(np.percentile(scores, 90) - np.median(scores), 1e-3)
        )
        self.calib_scores = scores
        self.calibration = {
            "source": source,
            "percentile": SCORE_THRESHOLD_PERCENTILE,
            "n_bank_images": len(bank_images),
            "n_calibration_images": len(calib_images),
            "calib_median": self.calib_median,
            "calib_max": float(scores.max()),
        }

    def prototype_similarity(self, global_embedding: np.ndarray) -> float:
        if self.prototype is None:
            return 1.0
        return float(np.dot(self.prototype, global_embedding))

    # ---------------------------------------------------------------- score
    def _bank_tensor(self) -> torch.Tensor:
        if self._bank_t is None:
            assert self.memory_bank is not None
            self._bank_t = torch.from_numpy(self.memory_bank).to(self.device).float()
        return self._bank_t

    def score_features(self, feats: np.ndarray) -> tuple[float, np.ndarray]:
        """
        kNN patch distance against the memory bank.

        Features are L2-normalized, so squared euclidean distance reduces to
        2 - 2*(f . b), which lets us use a single matmul instead of an
        O(N*M*C) broadcast — essential when routing across many banks.
        """
        bank = self._bank_tensor()
        f = torch.from_numpy(feats).to(self.device).float()
        sim = f @ bank.T  # (N, M) cosine similarity
        k = min(NUM_NEIGHBORS, bank.shape[0])
        top_sim, _ = torch.topk(sim, k, dim=1)
        dist = torch.sqrt(torch.clamp(2.0 - 2.0 * top_sim, min=0.0))
        patch_scores = dist.mean(dim=1)
        h, w = self.grid
        n = patch_scores.numel()
        if n != h * w:
            side = int(n**0.5)
            h = w = side
            patch_scores = patch_scores[: side * side]
            self.grid = (h, w)
        heat = patch_scores.reshape(h, w).detach().cpu().numpy()
        return float(heat.max()), heat

    # -------------------------------------------------------------- predict
    def predict(self, image: Image.Image) -> DetectionResult:
        t0 = time.perf_counter()
        feats, self.grid = self.extractor.extract(image)
        return self.predict_from_features(image, feats, t0)

    def predict_from_features(
        self,
        image: Image.Image,
        feats: np.ndarray,
        t0: Optional[float] = None,
    ) -> DetectionResult:
        """Score a pre-extracted feature map (lets the router reuse one extraction)."""
        t0 = t0 if t0 is not None else time.perf_counter()
        orig_w, orig_h = image.size
        score, heat = self.score_features(feats)
        is_anomaly = score >= self.threshold
        heat_up = np.clip(
            cv2.resize(
                self._scale_heat(heat).astype(np.float32),
                (orig_w, orig_h),
                interpolation=cv2.INTER_CUBIC,
            ),
            0,
            1,
        )
        # A normal verdict has no region of interest. Reporting one anyway produced
        # a crop of arbitrary background and shipped it to the deep-analysis step.
        if is_anomaly:
            mask = heat_up >= 0.5  # 0.5 == the decision threshold
            if not mask.any():  # resampling can shave the peak
                mask = heat_up >= float(np.percentile(heat_up, 98))
        else:
            mask = np.zeros(heat_up.shape, dtype=bool)
        return DetectionResult(
            category=self.category,
            anomaly_score=score,
            is_anomaly=is_anomaly,
            threshold=self.threshold,
            heatmap=heat_up,
            overlay=self._make_overlay(image, heat_up),
            mask=mask,
            crop=self._crop_anomaly(image, mask) if is_anomaly else None,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def _scale_heat(self, heat: np.ndarray) -> np.ndarray:
        """
        Map raw patch distances onto [0, 1] with the threshold pinned at 0.5.

        The previous per-image min-max stretch forced every map to span the full
        range, so a defect-free part always rendered one saturated red hotspot.
        Anchoring on the threshold instead makes colour absolute: below 0.5 is
        inside normal spread, above 0.5 is over the decision boundary. The span is
        one calibration spread either side, which keeps contrast usable given how
        narrow the score range is.
        """
        if self.calib_median is None:  # legacy checkpoint, no calibration stats
            lo, hi = float(heat.min()), float(heat.max())
            return (heat - lo) / (hi - lo + 1e-8)
        span = self.calib_spread or max(self.threshold - self.calib_median, 1e-6)
        return np.clip(0.5 + 0.5 * (heat - self.threshold) / span, 0.0, 1.0)

    @staticmethod
    def _make_overlay(image: Image.Image, heatmap: np.ndarray) -> np.ndarray:
        rgb = np.array(image.convert("RGB")).astype(np.float32)
        colored = cv2.cvtColor(
            cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32)
        # Opacity tracks heat, so cool regions stay legible instead of being washed
        # in flat blue and a clean part reads as clean.
        alpha = (0.70 * heatmap).astype(np.float32)[..., None]
        return (rgb * (1.0 - alpha) + colored * alpha).astype(np.uint8)

    @staticmethod
    def _crop_anomaly(image: Image.Image, mask: np.ndarray) -> Optional[Image.Image]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        pad = 8
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(image.width - 1, int(xs.max()) + pad)
        y1 = min(image.height - 1, int(ys.max()) + pad)
        if x1 <= x0 or y1 <= y0:
            return None
        return image.crop((x0, y0, x1 + 1, y1 + 1))

    def set_threshold(self, value: float, provenance: dict) -> None:
        """
        Replace the operating threshold, recording where the new one came from.

        Used when confirmed defects let the threshold be chosen by maximising F1
        instead of by a percentile of normals. The calibration statistics are kept
        so the heatmap scale and the percentile fallback survive re-tuning.
        """
        previous = self.threshold
        self.threshold = float(value)
        self.calibration = {
            **self.calibration,
            # Remembered once, so re-tuning never loses the original fallback.
            "percentile_threshold": self.calibration.get("percentile_threshold", previous),
            **provenance,
        }

    # ------------------------------------------------------------ persistence
    def save(self, path: Optional[Path] = None) -> Path:
        path = path or (CHECKPOINTS_DIR / self.category)
        path.mkdir(parents=True, exist_ok=True)
        assert self.memory_bank is not None
        np.save(path / "memory_bank.npy", self.memory_bank)
        if self.prototype is not None:
            np.save(path / "prototype.npy", self.prototype)
        if self.calib_scores is not None:
            np.save(path / "calib_scores.npy", self.calib_scores)
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "category": self.category,
                    "threshold": self.threshold,
                    "calib_median": self.calib_median,
                    "calib_spread": self.calib_spread,
                    "calibration": self.calibration,
                    "grid": list(self.grid),
                    "backbone": self.backbone_id,
                    "coreset_ratio": CORESSET_RATIO,
                    "num_neighbors": NUM_NEIGHBORS,
                    "image_size": IMAGE_SIZE,
                },
                indent=2,
            )
        )
        return path

    def load(self, path: Optional[Path] = None) -> None:
        path = path or (CHECKPOINTS_DIR / self.category)
        self.memory_bank = np.load(path / "memory_bank.npy")
        self._bank_t = None
        proto_path = path / "prototype.npy"
        self.prototype = np.load(proto_path) if proto_path.exists() else None
        calib_path = path / "calib_scores.npy"
        self.calib_scores = np.load(calib_path) if calib_path.exists() else None
        meta = json.loads((path / "meta.json").read_text())
        self.threshold = float(meta["threshold"])
        calib_median = meta.get("calib_median")
        self.calib_median = None if calib_median is None else float(calib_median)
        calib_spread = meta.get("calib_spread")
        self.calib_spread = None if calib_spread is None else float(calib_spread)
        self.calibration = meta.get("calibration", {})
        self.grid = tuple(meta["grid"])
        self.backbone_id = meta.get("backbone", DINO_MODEL_ID)
        self.category = meta.get("category", self.category)
