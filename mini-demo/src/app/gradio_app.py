"""Gradio demo: auto-route → detect → RAG → on-demand Grok diagnosis."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import EXAMPLES_DIR, GROK_ENABLED, MODEL_PROVENANCE, PIPELINE_VERSION, XAI_MODEL
from src.pipeline.data import available_categories
from src.pipeline.pipeline import AUTO, InspectionPipeline

_PIPE: InspectionPipeline | None = None
_LATEST_SESSION: str | None = None

_CLEAR_GROK = (
    "_No deep analysis yet._  \n"
    "Run inspection, then click **Deep analysis (Grok)** once."
)
_WORKING_GROK = """### ⏳ Asking Grok…
Contacting the external AI now (**typically 20–45 seconds**).

Please wait — one click is enough. The button is locked until this finishes.
"""


def get_pipeline() -> InspectionPipeline:
    global _PIPE
    if _PIPE is None:
        import os

        _PIPE = InspectionPipeline(load_vlm=os.environ.get("SAF_DEMO_VLM", "0") == "1")
    return _PIPE


def _as_pil(image) -> Image.Image | None:
    if image is None:
        return None
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype(np.uint8)).convert("RGB")
    return image.convert("RGB")


def _fmt_hits(hits) -> str:
    if not hits:
        return "_No maintenance retrieval._"
    return "\n\n---\n\n".join(
        f"**{i}. {h.title} — _{h.section}_**  \n`{h.doc_id}` · {h.score:.3f}\n\n{h.text}"
        for i, h in enumerate(hits, 1)
    )


def _fmt_desc(desc) -> str:
    return (
        "#### Local screening\n| Field | Value |\n|---|---|\n"
        f"| Part | {desc.part} |\n"
        f"| Defect type | {desc.defect_type} |\n"
        f"| Severity | **{desc.severity}** |\n"
        f"| Location | {desc.location} |\n"
        f"| Evidence | {desc.evidence} |\n"
        f"| Action hint | {desc.recommended_action_hint} |\n"
        f"| Source | `{desc.source}` |\n"
    )


def _fmt_routes(scores: dict | None, n: int = 5) -> str:
    if not scores:
        return "—"
    return ", ".join(f"{k}={v:.3f}" for k, v in sorted(scores.items(), key=lambda kv: -kv[1])[:n])


def _fmt_audit(result) -> str:
    d, p = result.detection, result.provenance
    decision = (
        "OUT OF SCOPE"
        if result.out_of_scope
        else ("ANOMALY" if d.is_anomaly else "NORMAL")
    )
    return (
        "#### Audit\n| Key | Value |\n|---|---|\n"
        f"| Pipeline | `{PIPELINE_VERSION}` |\n"
        f"| Routing | `{p.get('routing', 'manual')}` |\n"
        f"| Category | `{result.routed_category or 'out_of_scope'}` |\n"
        f"| Part match | `{_fmt_routes(result.route_scores)}` |\n"
        f"| Score / thr | `{d.anomaly_score:.4f}` / `{d.threshold:.4f}` |\n"
        f"| Decision | `{decision}` |\n"
        f"| Latency | detect `{d.latency_ms:.0f}` ms · total `{result.total_latency_ms:.0f}` ms |\n"
        f"| Backbone | `{p.get('backbone')}` |\n"
        f"| Device | `{p.get('device')}` |\n"
        f"| Note | {p.get('note')} |\n"
        f"| Security | {p.get('security_note')} |\n"
    )


def _fmt_grok(diag) -> str:
    if diag is None:
        return _CLEAR_GROK
    if diag.error:
        return (
            f"### Deep analysis failed\n```\n{diag.error}\n```\n\n"
            "Click **Deep analysis (Grok)** once more to retry."
        )

    def bullets(xs):
        return "\n".join(f"- {x}" for x in xs) if xs else "_none_"

    causes = "\n".join(
        f"- **{c.get('cause', '?')}** (`{c.get('likelihood', '?')}`) — {c.get('reasoning', '')}"
        for c in (diag.root_cause_hypotheses or [])
    ) or "_none_"

    return f"""### Deep diagnosis — `{diag.model}`

| Field | Value |
|---|---|
| Part | {diag.part_identification} |
| Defect present | **{diag.defect_present}** |
| Defect type | **{diag.defect_type}** |
| Severity | **{diag.severity}** |
| Confidence | `{diag.confidence}` |
| vs detector | {diag.agreement_with_detector} |
| Latency | `{diag.latency_ms:.0f}` ms |

**Evidence** — {diag.visual_evidence}

**Secondary**  
{bullets(diag.secondary_findings)}

**Root causes**  
{causes}

**If unaddressed** — {diag.failure_mode_if_unaddressed}

**Immediate**  
{bullets(diag.immediate_actions)}

**Corrective**  
{bullets(diag.corrective_maintenance)}

**Preventive**  
{bullets(diag.preventive_measures)}

**Next check** — {diag.inspection_notes}

**Manual alignment** — {diag.manual_alignment}
"""


def _idle_buttons():
    return (
        gr.update(interactive=True, value="Run inspection"),
        gr.update(
            interactive=GROK_ENABLED,
            value="Deep analysis (Grok)",
        ),
    )


def _busy_grok_buttons():
    return (
        gr.update(interactive=False),
        gr.update(interactive=False, value="⏳ Asking Grok…"),
    )


def reset_for_new_image(_image=None):
    """
    New upload / clear → wipe prior results and force category back to auto.

    This is the usability contract: changing the image always starts a clean slate.
    After the next Run, the dropdown updates to the routed part for feedback.
    """
    global _LATEST_SESSION
    _LATEST_SESSION = None
    run_u, grok_u = _idle_buttons()
    return (
        AUTO,  # category refreshed
        None,  # overlay
        "### New image loaded\nCategory reset to **`auto`**. Click **Run inspection**.",
        "",  # desc
        "",  # manuals
        "",  # audit
        _CLEAR_GROK,
        "_Ready — click **Run inspection**._",
        None,  # state
        run_u,
        grok_u,
    )


def load_example(name: str | None):
    if not name:
        return (None, *reset_for_new_image())
    path = Path(name)
    if not path.is_file():
        path = EXAMPLES_DIR / Path(name).name
    if not path.is_file():
        return (None, *reset_for_new_image())
    img = Image.open(path).convert("RGB")
    return (img, *reset_for_new_image(img))


def run_inspect(image, category: str):
    global _LATEST_SESSION

    pil = _as_pil(image)
    if pil is None:
        raise gr.Error("Upload or select an image first.")

    pipe = get_pipeline()
    # Treat leftover dropdown from a previous route as auto unless user intentionally
    # wants a manual override — if they just changed image, reset already set AUTO.
    mode = (
        category
        if category and category != AUTO and category in pipe.available_categories()
        else AUTO
    )
    result = pipe.run(pil, mode)

    if result.out_of_scope:
        status = (
            "## OUT OF SCOPE\n"
            f"Closest match: `{_fmt_routes(result.route_scores)}`\n\n"
            "Dropdown left on **`auto`** — try another close-up part photo."
        )
        shown_cat = AUTO
    else:
        label = "DEFECT SUSPECTED" if result.detection.is_anomaly else "NO ANOMALY"
        shown_cat = result.routed_category or mode
        status = (
            f"## {label}\n"
            f"Detected part **`{shown_cat}`** "
            f"(dropdown updated — will reset to `auto` when you change the image)\n\n"
            f"Score **{result.detection.anomaly_score:.4f}** "
            f"(thr {result.detection.threshold:.4f}) · "
            f"Part match: `{_fmt_routes(result.route_scores)}`"
        )

    sid = uuid.uuid4().hex
    _LATEST_SESSION = sid
    state = {"id": sid, "image": pil.copy(), "result": result}
    hint = (
        "### Inspection done\nClick **Deep analysis (Grok)** once — expect a short wait."
        if GROK_ENABLED
        else "_Grok disabled: set `XAI_API_KEY` in `.env`._"
    )
    run_u, grok_u = _idle_buttons()
    return (
        shown_cat,  # refresh dropdown to what was detected
        result.detection.overlay,
        status,
        _fmt_desc(result.description),
        _fmt_hits(result.manual_hits),
        _fmt_audit(result),
        _CLEAR_GROK,  # clear old Grok text for this new part
        hint,
        state,
        run_u,
        grok_u,
    )


def run_deep_analysis(state):
    """Show a loud waiting state, lock buttons, then fill in the diagnosis."""
    if not state or "result" not in state:
        raise gr.Error("Run inspection on the current image first.")

    sid = state["id"]
    if _LATEST_SESSION and sid != _LATEST_SESSION:
        yield (
            "_Stale session — run inspection again on the current image._",
            "_Run inspection first._",
            *_idle_buttons(),
        )
        return

    # Immediate human-visible feedback
    yield (
        _WORKING_GROK,
        "### ⏳ Enquiring Grok…\nUsually 20–45 s. Buttons locked.",
        *_busy_grok_buttons(),
    )

    pipe = get_pipeline()
    result = state["result"]
    image = state["image"]
    overlay = Image.fromarray(np.asarray(result.detection.overlay))
    diag = pipe.deep_analysis(image, result, overlay=overlay)

    if sid != _LATEST_SESSION:
        yield (
            "_Superseded by a newer inspection — ignored._",
            "_Load/run the current image again._",
            *_idle_buttons(),
        )
        return

    hint = (
        "### Deep analysis complete\n"
        "Change the image (or pick another gallery item) to inspect the next part — "
        "category will reset to **`auto`** automatically."
    )
    yield (_fmt_grok(diag), hint, *_idle_buttons())


def build_app() -> gr.Blocks:
    cats = available_categories()
    cat_choices = [AUTO, *cats]
    examples = sorted(p.name for p in EXAMPLES_DIR.glob("*.*")) if EXAMPLES_DIR.exists() else []
    cat_md = ", ".join(f"`{c}`" for c in cats)

    with gr.Blocks(title="SAF Defect Inspection") as demo:
        gr.Markdown(
            f"""
# SAF Defect Inspection — Metal / Electronics
PROXY demo (MVTec + VisA PCB + MPDD). Not SAF imagery.

**How to use (fast)**
1. Leave category on **`auto`** (or let the app manage it).
2. Pick a gallery image / upload → category resets to `auto`, old results clear.
3. **Run inspection** → dropdown updates to the detected part.
4. **Deep analysis (Grok)** once → wait for the ⏳ banner (20–45 s).

**Banks ({len(cats)}):** {cat_md}

> Grok is an **external** API (preview only). Detection / RAG stay local.
"""
        )

        state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=1):
                category = gr.Dropdown(
                    cat_choices,
                    value=AUTO,
                    label="Part category (auto on new image; updates after Run)",
                )
                image = gr.Image(type="pil", label="Part image")
                example = gr.Dropdown(examples, label="Gallery", value=None)
                with gr.Row():
                    run_btn = gr.Button("Run inspection", variant="primary")
                    grok_btn = gr.Button(
                        "Deep analysis (Grok)",
                        variant="secondary",
                        interactive=GROK_ENABLED,
                    )
                grok_hint = gr.Markdown("_Load an image, then Run inspection._")
            with gr.Column(scale=1):
                overlay = gr.Image(label="Heatmap overlay")
                status = gr.Markdown(
                    "### Ready\nLoad a part image. Category starts on **`auto`**."
                )

        with gr.Row():
            desc = gr.Markdown()
            manuals = gr.Markdown()

        grok_out = gr.Markdown(_CLEAR_GROK)
        audit = gr.Markdown()

        # category + results + buttons
        after_image = [
            category,
            overlay,
            status,
            desc,
            manuals,
            audit,
            grok_out,
            grok_hint,
            state,
            run_btn,
            grok_btn,
        ]

        image.change(reset_for_new_image, inputs=[image], outputs=after_image)
        example.change(
            load_example,
            inputs=[example],
            outputs=[image, *after_image],
        )

        run_btn.click(
            run_inspect,
            inputs=[image, category],
            outputs=after_image,
            show_progress="full",
        )
        grok_btn.click(
            run_deep_analysis,
            inputs=[state],
            outputs=[grok_out, grok_hint, run_btn, grok_btn],
            concurrency_limit=1,
            show_progress="full",
        )

        gr.Markdown(
            f"""
---
| Layer | This build | Full feasibility |
|-------|------------|------------------|
| Backbone | DINOv2-base PatchCore | DINOv2-L / EfficientAD |
| Categories | {len(cats)} metal/electronics | SAF taxonomy |
| Diagnosis | Grok on-demand (external) | On-prem VLM |

`{MODEL_PROVENANCE['backbone']}` · `{MODEL_PROVENANCE['router']}`
"""
        )
    return demo


def main():
    demo = build_app()
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        max_threads=2,
    )


if __name__ == "__main__":
    main()
