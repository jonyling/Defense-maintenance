"""Shared configuration for the SAF defect inspection demo (halfway stack)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MVTEC_DIR = DATA_DIR / "mvtec"
VISA_DIR = DATA_DIR / "visa"
MPDD_DIR = DATA_DIR / "mpdd"
MANUALS_DIR = ROOT / "manuals"
MODELS_DIR = ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
RAG_INDEX_DIR = MODELS_DIR / "rag_index"
EXAMPLES_DIR = ROOT / "examples" / "gallery"
REPORTS_DIR = ROOT / "reports"
HF_CACHE = MODELS_DIR / "hf_cache"

# ---------------------------------------------------------------- categories
# SAF-flavoured proxy stack: metal / fasteners / wiring / electronics only.
# Texture / consumable MVTec categories (carpet, hazelnut, …) are intentionally
# excluded — they weaken the CS story.
MVTEC_CATEGORIES = [
    "screw",
    "metal_nut",
    "cable",
    "transistor",
]
# VisA PCB set; pcb4 includes burnt / melt style defects.
VISA_CATEGORIES = ["pcb1", "pcb2", "pcb3", "pcb4"]
# MPDD painted metal parts (filled after download discovery if empty).
MPDD_CATEGORIES = [
    "bracket_black",
    "bracket_brown",
    "bracket_white",
    "connector",
    "metal_plate",
    "tubes",
]
CATEGORIES = MVTEC_CATEGORIES + VISA_CATEGORIES + MPDD_CATEGORIES

# Operator-collected images (separate from public proxies; MVTec-style layout).
COLLECTED_DIR = DATA_DIR / "collected"
COLLECTED_MANIFEST = COLLECTED_DIR / "manifest.jsonl"
COLLECTED_MIN_TRAIN_IMAGES = 20
COLLECTED_MIN_EVAL_IMAGES = 30
COLLECTED_TEST_FRACTION = 0.2

# Live threshold tuning uses operator-collected labels only.
THRESHOLD_TUNE_MIN_DEFECTS = 5
THRESHOLD_TUNE_MIN_NORMALS = 5
THRESHOLD_TUNE_MAX_FP = 0.25

CATEGORY_SOURCE = {
    **{c: "mvtec" for c in MVTEC_CATEGORIES},
    **{c: "visa" for c in VISA_CATEGORIES},
    **{c: "mpdd" for c in MPDD_CATEGORIES},
}

# ------------------------------------------------------------------ backbone
DINO_MODEL_ID = os.environ.get("SAF_DINO_MODEL", "facebook/dinov2-base")
IMAGE_SIZE = 280
PATCH_SIZE = 14
FEATURE_LAYERS = [5, 9]
NEIGHBOURHOOD = 3

# PatchCore memory bank
CORESSET_RATIO = 0.1
NUM_NEIGHBORS = 9

# Threshold = percentile of held-out normals (not memory-bank images).
SCORE_THRESHOLD_PERCENTILE = 90.0
CALIBRATION_MAX_IMAGES = 40
CALIBRATION_MIN_IMAGES = 8
CALIBRATION_HOLDOUT_FRACTION = 0.2

PROTOTYPE_MIN_SIMILARITY = 0.38
ROUTE_MIN_MARGIN = 0.0

MANUAL_FAMILIES = ("fastener", "electrical", "electronics", "metal", "general")
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
RAG_TOP_K = 4
RAG_CHUNK_SIZE = 500
RAG_CHUNK_OVERLAP = 80

# ------------------------------------------------------- local VLM (optional)
VLM_MODEL_ID = "microsoft/Florence-2-base"
USE_VLM = False

# ----------------------------------------------------------- Grok (xAI) LLM
def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

XAI_API_KEY = os.environ.get("XAI_API_KEY", "")
XAI_BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
XAI_MODEL = os.environ.get("XAI_MODEL", "grok-4.5")
XAI_VISION_MODEL = os.environ.get("XAI_VISION_MODEL", XAI_MODEL)
XAI_TIMEOUT_S = float(os.environ.get("XAI_TIMEOUT_S", "90"))
GROK_ENABLED = bool(XAI_API_KEY)

# --------------------------------------------------------------------- device
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------------------------------- provenance
PIPELINE_VERSION = "0.3.0-metal-electronics"
MODEL_PROVENANCE = {
    "backbone": DINO_MODEL_ID,
    "anomaly": "PatchCore (DINOv2 patch features, coreset subsampled)",
    "router": "CLS-prototype part matching + out-of-scope guard",
    "vlm": VLM_MODEL_ID,
    "llm": XAI_MODEL,
    "embeddings": EMBEDDING_MODEL_ID,
    "pipeline_version": PIPELINE_VERSION,
    "note": (
        "PROXY DEMO — metal/electronics subset of MVTec AD, VisA PCB, and MPDD; "
        "not SAF imagery or manuals"
    ),
    "security_note": (
        "Grok analysis calls an EXTERNAL API (api.x.ai) — preview only. "
        "The SAF production path must run fully offline / air-gapped."
    ),
}
