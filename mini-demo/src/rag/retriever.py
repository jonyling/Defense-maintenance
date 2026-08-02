"""Offline RAG over mock maintenance manuals."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.config import (
    EMBEDDING_MODEL_ID,
    HF_CACHE,
    MANUALS_DIR,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_INDEX_DIR,
    RAG_TOP_K,
)


# Maps manual documents and part categories onto a shared family label so
# retrieval can prefer the procedure written for the routed part.
DOC_FAMILY = {
    "01_fastener_screw_inspection": "fastener",
    "02_metal_nut_wear": "fastener",
    "03_cable_insulation_damage": "electrical",
    "04_transistor_solder_defect": "electronics",
    "05_general_defect_triage": "general",
    "06_vehicular_reassembly": "fastener",
    "07_pcb_assembly_inspection": "electronics",
    "08_surface_material_defects": "metal",
    "09_container_closure_consumables": "general",
    "10_metal_part_surface_defects": "metal",
}

CATEGORY_FAMILY = {
    "screw": "fastener",
    "metal_nut": "fastener",
    "cable": "electrical",
    "transistor": "electronics",
    "pcb1": "electronics",
    "pcb2": "electronics",
    "pcb3": "electronics",
    "pcb4": "electronics",
    "bracket_black": "metal",
    "bracket_brown": "metal",
    "bracket_white": "metal",
    "connector": "metal",
    "metal_plate": "metal",
    "tubes": "metal",
}


def _doc_family(doc_id: str) -> str:
    return DOC_FAMILY.get(doc_id, "general")


def category_family(category: str) -> str:
    """
    Manual family for a part, so retrieval prefers the right procedure.

    Public proxy categories are mapped above. Operator-added categories carry their
    family in their own part profile, which is how a new part gets pointed at the
    right manual without a code change.
    """
    from src.pipeline.collect import stored_part_profile  # local: avoids import cycle

    # An operator's saved choice overrides the built-in mapping, for any category.
    saved = stored_part_profile(category).get("family")
    return saved or CATEGORY_FAMILY.get(category, "general")


@dataclass
class ManualHit:
    doc_id: str
    title: str
    section: str
    text: str
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _chunk_markdown(text: str, chunk_size: int, overlap: int) -> list[tuple[str, str]]:
    """Return list of (section_heading, chunk_text)."""
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            if buf:
                sections.append((current_heading, "\n".join(buf).strip()))
                buf = []
            current_heading = line.lstrip("#").strip() or current_heading
        else:
            buf.append(line)
    if buf:
        sections.append((current_heading, "\n".join(buf).strip()))

    chunks: list[tuple[str, str]] = []
    for heading, body in sections:
        if not body:
            continue
        if len(body) <= chunk_size:
            chunks.append((heading, body))
            continue
        start = 0
        while start < len(body):
            end = start + chunk_size
            chunks.append((heading, body[start:end].strip()))
            if end >= len(body):
                break
            start = max(0, end - overlap)
    return chunks


class ManualRAG:
    def __init__(self, model_id: str = EMBEDDING_MODEL_ID):
        self.model_id = model_id
        self.model = None
        self.doc_ids: list[str] = []
        self.titles: list[str] = []
        self.sections: list[str] = []
        self.texts: list[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def _ensure_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            HF_CACHE.mkdir(parents=True, exist_ok=True)
            self.model = SentenceTransformer(self.model_id, cache_folder=str(HF_CACHE))

    def build_from_manuals(self, manuals_dir: Path = MANUALS_DIR) -> int:
        self._ensure_model()
        self.doc_ids, self.titles, self.sections, self.texts = [], [], [], []
        paths = sorted(manuals_dir.glob("*.md"))
        if not paths:
            raise FileNotFoundError(f"No manuals in {manuals_dir}")
        for path in paths:
            raw = path.read_text(encoding="utf-8")
            title_match = re.search(r"^#\s+(.+)$", raw, re.M)
            title = title_match.group(1).strip() if title_match else path.stem
            for section, chunk in _chunk_markdown(raw, RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP):
                if len(chunk) < 40:
                    continue
                self.doc_ids.append(path.stem)
                self.titles.append(title)
                self.sections.append(section)
                self.texts.append(chunk)
        self.embeddings = self.model.encode(
            self.texts, normalize_embeddings=True, show_progress_bar=True
        )
        return len(self.texts)

    def save(self, path: Path = RAG_INDEX_DIR) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        assert self.embeddings is not None
        np.save(path / "embeddings.npy", self.embeddings)
        meta = {
            "model_id": self.model_id,
            "doc_ids": self.doc_ids,
            "titles": self.titles,
            "sections": self.sections,
            "texts": self.texts,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    def load(self, path: Path = RAG_INDEX_DIR) -> None:
        self.embeddings = np.load(path / "embeddings.npy")
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        self.model_id = meta["model_id"]
        self.doc_ids = meta["doc_ids"]
        self.titles = meta["titles"]
        self.sections = meta["sections"]
        self.texts = meta["texts"]
        self._ensure_model()

    def query_for_part(
        self, text: str, part_family: str, top_k: int = RAG_TOP_K
    ) -> list[ManualHit]:
        """
        Retrieve with a part-family prior.

        Defect wording alone is generic ("crack", "replace"), so a PCB query can
        rank a fastener manual first. Boosting chunks whose family matches the
        routed part keeps the retrieved procedure relevant.
        """
        self._ensure_model()
        assert self.embeddings is not None
        q = self.model.encode([f"{part_family} {text}"], normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        if part_family:
            boost = np.array(
                [
                    0.12 if _doc_family(self.doc_ids[i]) == part_family else 0.0
                    for i in range(len(self.doc_ids))
                ]
            )
            scores = scores + boost
        idx = np.argsort(-scores)[:top_k]
        return [
            ManualHit(
                doc_id=self.doc_ids[i],
                title=self.titles[i],
                section=self.sections[i],
                text=self.texts[i],
                score=float(scores[i]),
            )
            for i in idx
        ]

    def query(self, text: str, top_k: int = RAG_TOP_K) -> list[ManualHit]:
        self._ensure_model()
        assert self.embeddings is not None
        q = self.model.encode([text], normalize_embeddings=True)[0]
        scores = self.embeddings @ q
        idx = np.argsort(-scores)[:top_k]
        hits = []
        for i in idx:
            hits.append(
                ManualHit(
                    doc_id=self.doc_ids[i],
                    title=self.titles[i],
                    section=self.sections[i],
                    text=self.texts[i],
                    score=float(scores[i]),
                )
            )
        return hits
