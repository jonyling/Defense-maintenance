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
    heatmap: np.ndarray  # HxW float in [0, 1], original image size
    overlay: np.ndarray  # HxW RGB uint8
    mask: np.ndarray  # HxW bool
    crop: Optional[Image.Image]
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
        self.grid: tuple[int, int] = (IMAGE_SIZE // 14, IMAGE_SIZE // 14)
        self.backbone_id = DINO_MODEL_ID

    # ------------------------------------------------------------------ fit
    def fit(self, normal_images: list[Image.Image], show_progress: bool = True) -> None:
        feats_list = []
        cls_list = []
        iterator = (
            tqdm(normal_images, desc=f"fit/{self.category}") if show_progress else normal_images
        )
        for img in iterator:
            feats, self.grid, cls = self.extractor.extract_full(img)
            feats_list.append(feats)
            cls_list.append(cls)
        self.memory_bank = _greedy_coreset(np.concatenate(feats_list, axis=0), CORESSET_RATIO)
        self._bank_t = None
        proto = np.mean(np.stack(cls_list), axis=0)
        self.prototype = proto / (np.linalg.norm(proto) + 1e-8)
        scores = [self.score_features(f)[0] for f in feats_list]
        self.threshold = float(np.percentile(scores, SCORE_THRESHOLD_PERCENTILE))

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
        heat_norm = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        heat_up = np.clip(
            cv2.resize(heat_norm.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_CUBIC),
            0,
            1,
        )
        mask = heat_up >= max(0.55, float(np.percentile(heat_up, 85)))
        return DetectionResult(
            category=self.category,
            anomaly_score=score,
            is_anomaly=score >= self.threshold,
            threshold=self.threshold,
            heatmap=heat_up,
            overlay=self._make_overlay(image, heat_up),
            mask=mask,
            crop=self._crop_anomaly(image, mask),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    @staticmethod
    def _make_overlay(image: Image.Image, heatmap: np.ndarray) -> np.ndarray:
        rgb = np.array(image.convert("RGB"))
        colored = cv2.cvtColor(
            cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET),
            cv2.COLOR_BGR2RGB,
        )
        return (0.55 * rgb + 0.45 * colored).astype(np.uint8)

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

    # ------------------------------------------------------------ persistence
    def save(self, path: Optional[Path] = None) -> Path:
        path = path or (CHECKPOINTS_DIR / self.category)
        path.mkdir(parents=True, exist_ok=True)
        assert self.memory_bank is not None
        np.save(path / "memory_bank.npy", self.memory_bank)
        if self.prototype is not None:
            np.save(path / "prototype.npy", self.prototype)
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "category": self.category,
                    "threshold": self.threshold,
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
        meta = json.loads((path / "meta.json").read_text())
        self.threshold = float(meta["threshold"])
        self.grid = tuple(meta["grid"])
        self.backbone_id = meta.get("backbone", DINO_MODEL_ID)
        self.category = meta.get("category", self.category)
