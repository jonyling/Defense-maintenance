"""Structured defect description: local templates (fast) with optional local VLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from PIL import Image

from src.config import DEVICE, HF_CACHE, USE_VLM, VLM_MODEL_ID


@dataclass
class DefectDescription:
    part: str
    defect_type: str
    severity: str  # low | medium | high | none | n/a
    location: str
    evidence: str
    recommended_action_hint: str
    source: str  # "vlm" | "template"
    raw_text: str = ""

    def to_query(self) -> str:
        return (
            f"{self.part} defect {self.defect_type} severity {self.severity} "
            f"location {self.location} action {self.recommended_action_hint} "
            f"inspection maintenance procedure tolerances replace repair"
        )

    def to_dict(self) -> dict:
        return asdict(self)


_OUT_OF_SCOPE = DefectDescription(
    part="Out of Scope",
    defect_type="not in trained part set",
    severity="n/a",
    location="n/a",
    evidence="Image does not match any trained part category",
    recommended_action_hint=(
        "Supply a close-up image of a trained part family "
        "(fasteners, wiring, PCBs / electronics, or fabricated metal parts)."
    ),
    source="template",
)


def _entry(part: str, defect: str, location: str, action: str) -> dict[bool, DefectDescription]:
    return {
        True: DefectDescription(
            part=part,
            defect_type=defect,
            severity="medium",
            location=location,
            evidence="Local patch features deviate from normal memory bank",
            recommended_action_hint=action,
            source="template",
        ),
        False: DefectDescription(
            part=part,
            defect_type="none detected",
            severity="none",
            location="n/a",
            evidence="Anomaly score below category threshold",
            recommended_action_hint="Continue scheduled inspection interval",
            source="template",
        ),
    }


# Templates for the SAF-flavoured metal / electronics proxy stack only.
_PCB = _entry(
    "printed circuit board assembly (PCB)",
    "component placement / solder / burn / track anomaly",
    "populated component or track area (see heatmap)",
    "Inspect joints and placement under magnification; rework or replace per electronics procedure",
)
_METAL = _entry(
    "fabricated metal part (bracket / plate / connector)",
    "coating, dent, contamination, or geometry anomaly",
    "highlighted surface or feature (see heatmap)",
    "Assess coating breach and geometry vs drawing; recoat, repair, or replace",
)

_TEMPLATES: dict[str, dict[bool, DefectDescription]] = {
    "screw": _entry(
        "mechanical fastener (screw)",
        "surface / geometry anomaly",
        "thread or head region (see heatmap)",
        "Inspect thread integrity; replace if damaged or out of tolerance",
    ),
    "metal_nut": _entry(
        "metal nut / fastener",
        "wear, crack, or deformation anomaly",
        "flats, threads, or bearing face (see heatmap)",
        "Check seating and thread engagement; replace if cracked or rounded",
    ),
    "cable": _entry(
        "cable / wiring harness segment",
        "insulation cut, bend, or conductor defect",
        "insulation / conductor region (see heatmap)",
        "Isolate circuit; repair insulation or replace segment per procedure",
    ),
    "transistor": _entry(
        "electronic component (transistor / package)",
        "solder, lead, or package surface anomaly",
        "leads / package body (see heatmap)",
        "Verify solder joints and polarity; rework or replace component",
    ),
    "pcb1": _PCB,
    "pcb2": _PCB,
    "pcb3": _PCB,
    "pcb4": _PCB,
    "bracket_black": _METAL,
    "bracket_brown": _METAL,
    "bracket_white": _METAL,
    "connector": _METAL,
    "metal_plate": _METAL,
    "tubes": _METAL,
}

_FALLBACK = _entry(
    "component under inspection",
    "surface / geometry anomaly",
    "highlighted region (see heatmap)",
    "Inspect the flagged region against applicable acceptance criteria",
)


def _templates_for(category: str) -> dict[bool, DefectDescription]:
    """Built-in screening wording; operator profile may override the part name only."""
    from src.pipeline.collect import stored_part_profile  # local: avoids import cycle

    if category in _TEMPLATES:
        default = _TEMPLATES[category][True]
        part = default.part
        defect, location, action = (
            default.defect_type,
            default.location,
            default.recommended_action_hint,
        )
    else:
        generic = _FALLBACK[True]
        part = category.replace("_", " ")
        defect, location, action = (
            generic.defect_type,
            generic.location,
            generic.recommended_action_hint,
        )

    stored_part = stored_part_profile(category).get("part")
    if stored_part:
        part = stored_part
    return _entry(part, defect, location, action)


def effective_part_label(category: str) -> str:
    return _templates_for(category)[False].part


class DefectDescriber:
    """Fast local description. Grok supplies the deep diagnosis separately."""

    def __init__(self, use_vlm: bool = USE_VLM, device: str = DEVICE):
        self.use_vlm = use_vlm
        self.device = device
        self.model = None
        self.processor = None
        self.model_id = VLM_MODEL_ID
        if use_vlm:
            self._try_load_vlm()

    def _try_load_vlm(self) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor

            HF_CACHE.mkdir(parents=True, exist_ok=True)
            self.processor = AutoProcessor.from_pretrained(
                VLM_MODEL_ID, trust_remote_code=True, cache_dir=str(HF_CACHE)
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                VLM_MODEL_ID,
                trust_remote_code=True,
                cache_dir=str(HF_CACHE),
                torch_dtype="auto",
            ).to(self.device)
            self.model.eval()
            print(f"Loaded VLM: {VLM_MODEL_ID}")
        except Exception as exc:  # noqa: BLE001
            print(f"VLM unavailable ({exc}); using template descriptions.")
            self.model = None
            self.processor = None
            self.use_vlm = False

    def describe(
        self,
        image: Image.Image,
        category: str,
        is_anomaly: bool,
        anomaly_score: float,
        crop: Optional[Image.Image] = None,
        out_of_scope: bool = False,
        route_scores: Optional[dict[str, float]] = None,
    ) -> DefectDescription:
        if out_of_scope:
            evidence = _OUT_OF_SCOPE.evidence
            if route_scores:
                top = sorted(route_scores.items(), key=lambda x: -x[1])[:4]
                evidence += " (closest part match: " + ", ".join(
                    f"{k}={v:.3f}" for k, v in top
                ) + ")"
            return DefectDescription(**{**_OUT_OF_SCOPE.to_dict(), "evidence": evidence})

        base = _templates_for(category)[is_anomaly]
        if not self.use_vlm or self.model is None:
            out = DefectDescription(**base.to_dict())
            out.evidence = f"{out.evidence} (score={anomaly_score:.4f})"
            return out

        try:
            target = crop if crop is not None else image
            inputs = self.processor(
                text="<MORE_DETAILED_CAPTION>", images=target, return_tensors="pt"
            )
            inputs = {
                k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()
            }
            generated = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=128,
                num_beams=3,
                do_sample=False,
            )
            raw = self.processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = self.processor.post_process_generation(
                raw, task="<MORE_DETAILED_CAPTION>", image_size=target.size
            )
            caption = parsed.get("<MORE_DETAILED_CAPTION>", str(parsed))
            return DefectDescription(
                part=base.part,
                defect_type=base.defect_type,
                severity=base.severity,
                location=base.location,
                evidence=f"VLM caption: {caption} | anomaly_score={anomaly_score:.4f}",
                recommended_action_hint=base.recommended_action_hint,
                source="vlm",
                raw_text=caption,
            )
        except Exception as exc:  # noqa: BLE001
            out = DefectDescription(**base.to_dict())
            out.evidence = f"{out.evidence} (score={anomaly_score:.4f}; VLM error: {exc})"
            return out
