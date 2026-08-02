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

from src.config import (
    COLLECTED_MIN_TRAIN_IMAGES,
    EXAMPLES_DIR,
    GROK_ENABLED,
    MANUAL_FAMILIES,
    MODEL_PROVENANCE,
    PIPELINE_VERSION,
    XAI_MODEL,
)
from src.pipeline.collect import (
    LABEL_DEFECT,
    LABEL_GOOD,
    CollectError,
    add_image,
    counts,
    normalise_category,
    readiness,
    save_part_profile,
)
from src.pipeline.data import available_categories, train_normal_paths
from src.pipeline.describe import effective_part_label
from src.pipeline.pipeline import AUTO, InspectionPipeline
from src.rag.retriever import category_family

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


def _fmt_threshold_basis(p: dict) -> str:
    cal = p.get("threshold_basis") or {}
    if not cal:
        return "—"
    source = cal.get("source", "?")
    if "tuned" in str(source).lower() or cal.get("objective") == "max_f1":
        return f"tuned on collected labels · `{source}`"
    return f"percentile of held-out normals · `{source}`"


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
        f"| Threshold basis | {_fmt_threshold_basis(p)} |\n"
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


def _collect_status(category: str) -> str:
    try:
        cat = normalise_category(category)
    except CollectError as exc:
        return f"_{exc}_"
    public, _ = train_normal_paths(cat)
    have = counts(cat)
    trained = cat in get_pipeline().detectors
    _, train_msg = readiness(cat, public_normals=len(public))
    lines = [
        f"**`{cat}`** — {have[LABEL_GOOD]} good, {have[LABEL_DEFECT]} defect"
        + (f", {len(public)} proxy normals" if public else ""),
        f"Bank: **{'trained' if trained else 'not trained'}**. {train_msg}",
    ]
    if trained:
        pipe = get_pipeline()
        _, thr_msg = pipe.threshold_readiness(cat)
        thr = pipe.detectors[cat].threshold
        lines.append(f"Threshold **{thr:.4f}**. {thr_msg}")
    return "\n\n".join(lines)


def _study_buttons(
    category: str,
    *,
    train_value="Train / retrain",
    tune_value="Update decision threshold",
):
    train_ok = tune_ok = reset_ok = False
    try:
        cat = normalise_category(category)
        public, _ = train_normal_paths(cat)
        train_ok, _ = readiness(cat, public_normals=len(public))
        pipe = get_pipeline()
        reset_ok = cat in pipe.detectors
        if reset_ok:
            tune_ok, _ = pipe.threshold_readiness(cat)
    except CollectError:
        pass
    return (
        gr.update(interactive=train_ok, value=train_value),
        gr.update(interactive=tune_ok, value=tune_value),
        gr.update(interactive=reset_ok),
    )


def _sync_category(category: str):
    try:
        cat = normalise_category(category)
    except CollectError:
        train_u, tune_u, reset_u = _study_buttons(category)
        return _collect_status(category), gr.update(), gr.update(), train_u, tune_u, reset_u
    train_u, tune_u, reset_u = _study_buttons(cat)
    return (
        _collect_status(cat),
        gr.update(value=effective_part_label(cat)),
        gr.update(value=category_family(cat)),
        train_u,
        tune_u,
        reset_u,
    )


def _verdict_of(state) -> dict:
    if not state or "result" not in state:
        return {}
    r = state["result"]
    return {
        "routed_category": r.routed_category,
        "anomaly_score": r.detection.anomaly_score,
        "threshold": r.detection.threshold,
        "is_anomaly": r.detection.is_anomaly,
        "out_of_scope": r.out_of_scope,
    }


def _add_to_dataset(image, category: str, state, label: str, part: str, family: str):
    pil = _as_pil(image)
    if pil is None:
        raise gr.Error("Load an image first.")
    try:
        cat = normalise_category(category)
        save_part_profile(cat, part=part, family=family)
        result = add_image(pil, cat, label, detector_verdict=_verdict_of(state))
    except CollectError as exc:
        raise gr.Error(str(exc)) from exc
    status = f"{result.message()}\n\n---\n\n{_collect_status(result.category)}"
    return (status, *_study_buttons(result.category))


def add_good(image, category, state, part, family):
    return _add_to_dataset(image, category, state, LABEL_GOOD, part, family)


def add_defect(image, category, state, part, family):
    return _add_to_dataset(image, category, state, LABEL_DEFECT, part, family)


def retrain_category(category: str):
    try:
        cat = normalise_category(category)
    except CollectError as exc:
        raise gr.Error(str(exc)) from exc

    public, _ = train_normal_paths(cat)
    ready, message = readiness(cat, public_normals=len(public))
    if not ready:
        raise gr.Error(message)

    yield (
        f"### Training `{cat}`…\nPlease wait.",
        gr.update(interactive=False, value="Training…"),
        gr.update(),
        gr.update(interactive=False),
        gr.update(interactive=False),
    )

    pipe = get_pipeline()
    try:
        info = pipe.train_category(cat)
    except Exception as exc:  # noqa: BLE001
        train_u, tune_u, reset_u = _study_buttons(cat)
        yield (
            f"### Training failed\n`{type(exc).__name__}: {exc}`\n\n"
            f"---\n\n{_collect_status(cat)}",
            train_u,
            gr.update(),
            tune_u,
            reset_u,
        )
        return

    cats = pipe.available_categories()
    train_u, tune_u, reset_u = _study_buttons(cat)
    yield (
        f"### Trained `{cat}`\n"
        f"{info['n_bank']} images → {info['bank_vectors']} vectors. "
        f"Threshold **{info['threshold']:.4f}**.\n\n"
        f"---\n\n{_collect_status(cat)}",
        train_u,
        gr.update(choices=[AUTO, *cats]),
        tune_u,
        reset_u,
    )


def update_threshold(category: str):
    try:
        cat = normalise_category(category)
    except CollectError as exc:
        raise gr.Error(str(exc)) from exc

    pipe = get_pipeline()
    ready, message = pipe.threshold_readiness(cat)
    if not ready:
        raise gr.Error(message)

    yield (
        f"### Updating decision for `{cat}`…",
        gr.update(interactive=False, value="Updating…"),
        gr.update(interactive=False),
        gr.update(interactive=False),
    )

    try:
        info = pipe.tune_threshold(cat)
    except Exception as exc:  # noqa: BLE001
        train_u, tune_u, reset_u = _study_buttons(cat)
        yield (
            f"### Update failed\n`{type(exc).__name__}: {exc}`\n\n"
            f"---\n\n{_collect_status(cat)}",
            tune_u,
            train_u,
            reset_u,
        )
        return

    if info.get("tuned"):
        body = (
            f"### Decision updated for `{cat}`\n"
            f"Threshold **{info['previous_threshold']:.4f} → {info['threshold']:.4f}** "
            f"(collected labels)."
        )
    else:
        body = (
            f"### Kept existing threshold for `{cat}`\n"
            f"{info.get('reason', '')}\n\n"
            f"Threshold remains **{info['threshold']:.4f}**."
        )
    train_u, tune_u, reset_u = _study_buttons(cat)
    yield (
        f"{body}\n\n---\n\n{_collect_status(cat)}",
        tune_u,
        train_u,
        reset_u,
    )


def reset_threshold(category: str):
    try:
        cat = normalise_category(category)
    except CollectError as exc:
        raise gr.Error(str(exc)) from exc

    pipe = get_pipeline()
    if cat not in pipe.detectors:
        raise gr.Error(f"No trained bank for '{cat}' yet — train first.")
    try:
        info = pipe.reset_threshold(cat)
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(f"{type(exc).__name__}: {exc}") from exc

    if info.get("reset"):
        msg = f"### Reset `{cat}`\nThreshold **{info['threshold']:.4f}** (percentile)."
    else:
        msg = f"### No change for `{cat}`\n{info.get('reason', '')}"
    train_u, tune_u, reset_u = _study_buttons(cat)
    return (
        f"{msg}\n\n---\n\n{_collect_status(cat)}",
        train_u,
        tune_u,
        reset_u,
    )


def build_app() -> gr.Blocks:
    cats = available_categories()
    cat_choices = [AUTO, *cats]
    examples = sorted(p.name for p in EXAMPLES_DIR.glob("*.*")) if EXAMPLES_DIR.exists() else []
    cat_md = ", ".join(f"`{c}`" for c in cats)

    with gr.Blocks(title="SAF Defect Inspection") as demo:
        gr.Markdown(
            f"""
# SAF Defect Inspection — Metal / Electronics
Proxy demo (MVTec + VisA PCB + MPDD). Not SAF imagery.

1. Leave category on **`auto`**, pick or upload an image, **Run inspection**.
2. Optional: **Deep analysis (Grok)** once (external API, ~20–45 s).
3. Bottom panel: confirm good/defect photos, train new parts, update the decision threshold.

**Banks ({len(cats)}):** {cat_md}

> Grok is external (preview only). Detection and manuals stay local.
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
                gr.Markdown(
                    "_Cool / untinted ≈ normal. Green ≈ decision threshold. Red ≈ clearly above._"
                )
                status = gr.Markdown(
                    "### Ready\nLoad a part image. Category starts on **`auto`**."
                )

        with gr.Row():
            desc = gr.Markdown()
            manuals = gr.Markdown()

        grok_out = gr.Markdown(_CLEAR_GROK)
        audit = gr.Markdown()

        with gr.Accordion("Study data — collect, train, update decision", open=True):
            gr.Markdown(
                f"""
Confirm photos yourself. **Good** builds the bank; **defect** tunes the pass/fail line
(defects never enter the bank). New part: type a name → ≥**{COLLECTED_MIN_TRAIN_IMAGES}**
good → **Train** → confirm defects → **Update decision threshold**.
"""
            )
            with gr.Row():
                collect_cat = gr.Textbox(
                    label="Part category (existing or new name)",
                    placeholder="e.g. hydraulic_fitting",
                    scale=2,
                )
                add_good_btn = gr.Button("Confirm defect-free", variant="primary")
                add_defect_btn = gr.Button("Confirm defective")
            with gr.Row():
                part_desc = gr.Textbox(
                    label="What is this part?",
                    placeholder="e.g. hydraulic quick-release fitting",
                    scale=2,
                )
                part_family = gr.Dropdown(
                    list(MANUAL_FAMILIES),
                    value="general",
                    label="Manual family",
                )
            with gr.Row():
                retrain_btn = gr.Button(
                    "Train / retrain", variant="primary", interactive=False
                )
                tune_btn = gr.Button(
                    "Update decision threshold", variant="primary", interactive=False
                )
                reset_thr_btn = gr.Button("Reset threshold", interactive=False)
            collect_status = gr.Markdown("_Type a category name to see status._")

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
        ).then(
            lambda routed: (
                (routed, *_sync_category(routed))
                if routed and routed != AUTO
                else (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            ),
            inputs=[category],
            outputs=[
                collect_cat,
                collect_status,
                part_desc,
                part_family,
                retrain_btn,
                tune_btn,
                reset_thr_btn,
            ],
        )

        collect_cat.change(
            _sync_category,
            inputs=[collect_cat],
            outputs=[
                collect_status,
                part_desc,
                part_family,
                retrain_btn,
                tune_btn,
                reset_thr_btn,
            ],
        )
        add_good_btn.click(
            add_good,
            inputs=[image, collect_cat, state, part_desc, part_family],
            outputs=[collect_status, retrain_btn, tune_btn, reset_thr_btn],
        )
        add_defect_btn.click(
            add_defect,
            inputs=[image, collect_cat, state, part_desc, part_family],
            outputs=[collect_status, retrain_btn, tune_btn, reset_thr_btn],
        )
        retrain_btn.click(
            retrain_category,
            inputs=[collect_cat],
            outputs=[collect_status, retrain_btn, category, tune_btn, reset_thr_btn],
            concurrency_limit=1,
            show_progress="full",
        )
        tune_btn.click(
            update_threshold,
            inputs=[collect_cat],
            outputs=[collect_status, tune_btn, retrain_btn, reset_thr_btn],
            concurrency_limit=1,
            show_progress="full",
        )
        reset_thr_btn.click(
            reset_threshold,
            inputs=[collect_cat],
            outputs=[collect_status, retrain_btn, tune_btn, reset_thr_btn],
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
`{MODEL_PROVENANCE['backbone']}` · `{MODEL_PROVENANCE['router']}` · pipeline `{PIPELINE_VERSION}`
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
