"""DINOv2 feature extraction for PatchCore-style anomaly detection."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from src.config import DEVICE, DINO_MODEL_ID, FEATURE_LAYERS, HF_CACHE, IMAGE_SIZE, NEIGHBOURHOOD


class DinoFeatureExtractor:
    """
    Extract spatial patch features from DINOv2.

    Follows the PatchCore recipe rather than using the final layer directly:
    mid-level hidden states carry local texture/structure detail, while the last
    layer is dominated by global semantics and washes out small defects. Features
    from several layers are concatenated and locally averaged over a patch
    neighbourhood to give each token some spatial context.
    """

    def __init__(self, model_id: str = DINO_MODEL_ID, device: str = DEVICE):
        HF_CACHE.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(
            model_id, cache_dir=str(HF_CACHE)
        )
        self.model = AutoModel.from_pretrained(
            model_id, cache_dir=str(HF_CACHE), output_hidden_states=True
        )
        self.model.to(device)
        self.model.eval()
        self.model_id = model_id

    @torch.inference_mode()
    def extract_full(
        self, image: Image.Image
    ) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray]:
        """
        Returns:
            features: (H*W, C) L2-normalized aggregated patch tokens
            grid: (H, W) spatial grid size
            global_embedding: (C,) L2-normalized CLS token, used for part routing
                and out-of-scope rejection at the whole-image level
        """
        image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)

        hidden_states = outputs.hidden_states
        cls = hidden_states[-1][:, 0, :].squeeze(0).float()
        cls = (cls / (cls.norm() + 1e-8)).cpu().numpy()

        selected = []
        for layer in FEATURE_LAYERS:
            idx = layer if layer >= 0 else len(hidden_states) + layer
            idx = max(0, min(idx, len(hidden_states) - 1))
            selected.append(hidden_states[idx][:, 1:, :])

        tokens = torch.cat(selected, dim=-1)  # (1, N, C_total)
        n = tokens.shape[1]
        side = int(n**0.5)
        if side * side != n:
            tokens = tokens[:, : side * side, :]

        # Local neighbourhood aggregation (PatchCore): average each token with its
        # spatial neighbours so a defect that spans patch borders stays detectable.
        c = tokens.shape[-1]
        grid = tokens.reshape(1, side, side, c).permute(0, 3, 1, 2)  # (1, C, H, W)
        if NEIGHBOURHOOD > 1:
            grid = F.avg_pool2d(
                grid, kernel_size=NEIGHBOURHOOD, stride=1, padding=NEIGHBOURHOOD // 2
            )
        feats = grid.permute(0, 2, 3, 1).reshape(-1, c).float()
        feats = feats / (feats.norm(dim=1, keepdim=True) + 1e-8)
        return feats.cpu().numpy(), (side, side), cls

    def extract(self, image: Image.Image) -> Tuple[np.ndarray, Tuple[int, int]]:
        feats, grid, _ = self.extract_full(image)
        return feats, grid

    def extract_batch(
        self, images: list[Image.Image]
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        all_feats = []
        grid = None
        for img in images:
            feats, grid = self.extract(img)
            all_feats.append(feats)
        return np.concatenate(all_feats, axis=0), grid
