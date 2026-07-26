"""Grok (xAI) client for deep defect diagnosis, grounded on local evidence.

SECURITY NOTE: this module makes an EXTERNAL network call to api.x.ai.
It exists for the CS preview only. The SAF production path must stay offline.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import asdict, dataclass, field
from typing import Optional

from PIL import Image

from src.config import (
    XAI_API_KEY,
    XAI_BASE_URL,
    XAI_TIMEOUT_S,
    XAI_VISION_MODEL,
)

SYSTEM_PROMPT = """You are a senior maintenance engineer performing defect diagnosis on \
mechanical, electronic and material components. You receive:
  - an inspection image (and a cropped region of interest when available)
  - an unsupervised anomaly detector's verdict, score and threshold
  - retrieved excerpts from maintenance manuals (PROXY documents, non-authoritative)

Produce a rigorous engineering diagnosis. Be specific and physical: name plausible defect \
mechanisms, describe visual evidence you actually observe, and give actionable maintenance steps.
If the image does not support the detector's verdict, say so explicitly and lower your confidence.
Never invent manual clauses that were not provided. Stay concise but technically dense.

Respond with STRICT JSON only, matching this schema:
{
  "part_identification": "what the component appears to be",
  "defect_present": true|false,
  "defect_type": "primary defect classification",
  "secondary_findings": ["other observations"],
  "severity": "none|low|medium|high|critical",
  "confidence": 0.0-1.0,
  "visual_evidence": "what in the image supports this",
  "root_cause_hypotheses": [
    {"cause": "...", "likelihood": "low|medium|high", "reasoning": "..."}
  ],
  "failure_mode_if_unaddressed": "consequence of leaving it in service",
  "immediate_actions": ["..."],
  "corrective_maintenance": ["..."],
  "preventive_measures": ["..."],
  "inspection_notes": "what a human inspector should verify next",
  "manual_alignment": "how the retrieved manual excerpts support or contradict this",
  "agreement_with_detector": "agree|partially agree|disagree — and why"
}"""


@dataclass
class GrokDiagnosis:
    part_identification: str = ""
    defect_present: bool = False
    defect_type: str = ""
    secondary_findings: list[str] = field(default_factory=list)
    severity: str = ""
    confidence: float = 0.0
    visual_evidence: str = ""
    root_cause_hypotheses: list[dict] = field(default_factory=list)
    failure_mode_if_unaddressed: str = ""
    immediate_actions: list[str] = field(default_factory=list)
    corrective_maintenance: list[str] = field(default_factory=list)
    preventive_measures: list[str] = field(default_factory=list)
    inspection_notes: str = ""
    manual_alignment: str = ""
    agreement_with_detector: str = ""
    model: str = ""
    latency_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _encode_image(image: Image.Image, max_side: int = 768) -> str:
    img = image.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def _image_part(image: Image.Image) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{_encode_image(image)}"},
    }


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip("` \n")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object in response: {text[:200]}")
    return json.loads(text[start : end + 1])


class GrokAnalyst:
    """Deep diagnosis via xAI Grok, grounded on detector output + manual excerpts."""

    def __init__(
        self,
        api_key: str = XAI_API_KEY,
        base_url: str = XAI_BASE_URL,
        model: str = XAI_VISION_MODEL,
        timeout: float = XAI_TIMEOUT_S,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def diagnose(
        self,
        image: Image.Image,
        category: str,
        anomaly_score: float,
        threshold: float,
        is_anomaly: bool,
        manual_excerpts: Optional[list[dict]] = None,
        crop: Optional[Image.Image] = None,
        overlay: Optional[Image.Image] = None,
    ) -> GrokDiagnosis:
        import time

        if not self.enabled:
            return GrokDiagnosis(error="XAI_API_KEY not configured (.env)")

        import requests

        manual_text = "No manual excerpts retrieved."
        if manual_excerpts:
            manual_text = "\n\n".join(
                f"[{m.get('doc_id')} · {m.get('section')}] {m.get('text')}"
                for m in manual_excerpts
            )

        # Prefer ROI crop when available (smaller, focused); else full image.
        # Send at most one heatmap overlay — three images was slow/flaky.
        primary = crop if crop is not None else image
        user_text = (
            f"PART CATEGORY (auto-routed): {category}\n"
            f"ANOMALY DETECTOR: score={anomaly_score:.4f}, threshold={threshold:.4f}, "
            f"verdict={'ANOMALY' if is_anomaly else 'NORMAL'}\n"
            f"(Higher score = further from defect-free memory bank.)\n\n"
            f"RETRIEVED MAINTENANCE EXCERPTS (PROXY):\n{manual_text}\n\n"
            f"Images: {'ROI crop' if crop is not None else 'full part'}"
            f"{' + heatmap overlay' if overlay is not None else ''}.\n"
            f"Diagnose now. JSON only."
        )

        content: list[dict] = [{"type": "text", "text": user_text}, _image_part(primary)]
        if overlay is not None:
            content.append(_image_part(overlay))

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": 0.2,
            "stream": False,
        }

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            latency = (time.perf_counter() - t0) * 1000
            if resp.status_code != 200:
                return GrokDiagnosis(
                    model=self.model,
                    latency_ms=latency,
                    error=f"HTTP {resp.status_code}: {resp.text[:300]}",
                )
            text = resp.json()["choices"][0]["message"]["content"]
            data = _extract_json(text)
            known = {f for f in GrokDiagnosis.__dataclass_fields__}
            filtered = {k: v for k, v in data.items() if k in known}
            return GrokDiagnosis(**filtered, model=self.model, latency_ms=latency)
        except Exception as exc:  # noqa: BLE001
            return GrokDiagnosis(
                model=self.model,
                latency_ms=(time.perf_counter() - t0) * 1000,
                error=f"{type(exc).__name__}: {exc}",
            )
