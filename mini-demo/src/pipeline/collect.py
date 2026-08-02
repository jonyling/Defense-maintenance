"""Operator-confirmed image collection for study training.

good   → memory bank + threshold calibration
defect → decision-threshold tuning (never enters the bank)
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PIL import Image

from src.config import (
    CATEGORIES,
    COLLECTED_DIR,
    COLLECTED_MANIFEST,
    COLLECTED_MIN_EVAL_IMAGES,
    COLLECTED_MIN_TRAIN_IMAGES,
    COLLECTED_TEST_FRACTION,
    MANUAL_FAMILIES,
    PIPELINE_VERSION,
)

LABEL_GOOD = "good"
LABEL_DEFECT = "defect"
LABELS = (LABEL_GOOD, LABEL_DEFECT)

_SUBDIR = {LABEL_GOOD: Path("train") / "good", LABEL_DEFECT: Path("test") / "defect"}
_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_PROFILE_FILE = "part.json"
_PROFILE_FIELDS = ("part", "family")


class CollectError(ValueError):
    """Rejected contribution — message is safe to show the operator."""


def normalise_category(name: str) -> str:
    slug = _SLUG_RE.sub("_", (name or "").strip().lower()).strip("_")
    if not slug:
        raise CollectError("Give the part category a name (letters, digits, underscores).")
    if len(slug) > 48:
        raise CollectError("Category name is too long (48 characters max).")
    return slug


def profile_path(category: str) -> Path:
    return COLLECTED_DIR / category / _PROFILE_FILE


def stored_part_profile(category: str) -> dict:
    path = profile_path(category)
    if not path.is_file():
        return {}
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(stored, dict):
        return {}
    profile = {
        k: v.strip()
        for k, v in stored.items()
        if k in _PROFILE_FIELDS and isinstance(v, str) and v.strip()
    }
    if profile.get("family") not in MANUAL_FAMILIES:
        profile.pop("family", None)
    return profile


def save_part_profile(category: str, part: str = "", family: str = "") -> dict:
    category = normalise_category(category)
    if family and family not in MANUAL_FAMILIES:
        raise CollectError(f"Manual family must be one of {', '.join(MANUAL_FAMILIES)}.")
    profile = stored_part_profile(category)
    if part and part.strip():
        profile["part"] = part.strip()
    if family and family.strip():
        profile["family"] = family.strip()
    path = profile_path(category)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, sort_keys=True), encoding="utf-8")
    return profile


def has_part_profile(category: str) -> bool:
    return profile_path(category).is_file()


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def image_hash(image: Image.Image) -> str:
    return hashlib.sha256(_png_bytes(image)).hexdigest()


def label_dir(category: str, label: str) -> Path:
    return COLLECTED_DIR / category / _SUBDIR[label]


def _known_hashes() -> set[str]:
    if not COLLECTED_MANIFEST.exists():
        return set()
    seen = set()
    for line in COLLECTED_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            seen.add(json.loads(line)["sha256"])
        except (json.JSONDecodeError, KeyError):
            continue
    return seen


def _append_manifest(entry: dict) -> None:
    COLLECTED_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with COLLECTED_MANIFEST.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


@dataclass
class CollectResult:
    category: str
    label: str
    path: Path
    sha256: str
    duplicate: bool
    detector_disagreed: bool
    counts: dict[str, int]

    def message(self) -> str:
        if self.duplicate:
            return f"Already collected — `{self.sha256[:12]}` is in `{self.category}`."
        what = (
            "defect-free (training)"
            if self.label == LABEL_GOOD
            else "defective (threshold tuning)"
        )
        note = ""
        if self.detector_disagreed:
            note = "\n\nOperator overruled the detector — recorded in the manifest."
        return (
            f"Added to `{self.category}` as **{what}**.\n\n"
            f"Pool: **{self.counts['good']} defect-free**, "
            f"{self.counts['defect']} defective.{note}"
        )


def counts(category: str) -> dict[str, int]:
    return {label: len(list_collected(category, label)) for label in LABELS}


def list_collected(category: str, label: str = LABEL_GOOD) -> list[Path]:
    directory = label_dir(category, label)
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )


def hash_bucket(path: Path, buckets: int) -> int:
    """Stable bucket from path identity (does not reshuffle as images arrive)."""
    key = f"{path.parent.name}/{path.stem}"
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % buckets


def collected_normal_split(category: str) -> tuple[list[Path], list[Path]]:
    """Split collected good images into (train pool, held-out test normals)."""
    good = list_collected(category, LABEL_GOOD)
    if len(good) < COLLECTED_MIN_EVAL_IMAGES:
        return good, []
    buckets = max(2, round(1 / COLLECTED_TEST_FRACTION))
    held = [p for p in good if hash_bucket(p, buckets) == 0]
    pool = [p for p in good if hash_bucket(p, buckets) != 0]
    if not held or len(pool) < COLLECTED_MIN_TRAIN_IMAGES:
        return good, []
    return pool, held


def collected_categories() -> list[str]:
    if not COLLECTED_DIR.is_dir():
        return []
    return sorted(
        p.name
        for p in COLLECTED_DIR.iterdir()
        if p.is_dir() and any(counts(p.name).values())
    )


def add_image(
    image: Image.Image,
    category: str,
    label: str,
    detector_verdict: Optional[dict] = None,
) -> CollectResult:
    if label not in LABELS:
        raise CollectError(f"Unknown label '{label}'.")
    if image is None:
        raise CollectError("No image to add — run an inspection first.")
    category = normalise_category(category)

    digest = image_hash(image)
    if digest in _known_hashes():
        return CollectResult(
            category=category,
            label=label,
            path=label_dir(category, label),
            sha256=digest,
            duplicate=True,
            detector_disagreed=False,
            counts=counts(category),
        )

    out_dir = label_dir(category, label)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{digest[:16]}.png"
    image.convert("RGB").save(path, format="PNG")

    verdict = detector_verdict or {}
    flagged = bool(verdict.get("is_anomaly"))
    disagreed = label == LABEL_GOOD and flagged

    _append_manifest(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": digest,
            "category": category,
            "label": label,
            "path": str(path.relative_to(COLLECTED_DIR)),
            "width": image.width,
            "height": image.height,
            "pipeline_version": PIPELINE_VERSION,
            "is_new_category": category not in CATEGORIES,
            "detector": {
                "routed_category": verdict.get("routed_category"),
                "anomaly_score": verdict.get("anomaly_score"),
                "threshold": verdict.get("threshold"),
                "is_anomaly": verdict.get("is_anomaly"),
                "out_of_scope": verdict.get("out_of_scope"),
            },
            "operator_overruled_detector": disagreed,
        }
    )
    return CollectResult(
        category=category,
        label=label,
        path=path,
        sha256=digest,
        duplicate=False,
        detector_disagreed=disagreed,
        counts=counts(category),
    )


def readiness(category: str, public_normals: int = 0) -> tuple[bool, str]:
    collected = counts(category)
    total = public_normals + collected["good"]
    if total >= COLLECTED_MIN_TRAIN_IMAGES:
        return True, f"Ready to train — {total} defect-free images."
    need = COLLECTED_MIN_TRAIN_IMAGES - total
    return False, (
        f"Need {need} more defect-free — have {total} of {COLLECTED_MIN_TRAIN_IMAGES}."
    )
