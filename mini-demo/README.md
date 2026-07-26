# SAF Defect Inspection — Metal / Electronics Proxy Stack

Local halfway preview of an AI-enabled **mechanical / electronics** defect inspection
system for discussion with CS Wong and partner.

**Status:** PROXY demo on a focused manufacturing subset:
- **MVTec AD:** `screw`, `metal_nut`, `cable`, `transistor`
- **VisA:** `pcb1`–`pcb4` (pcb4 includes burnt / melt-style defects)
- **MPDD:** painted metal parts (`bracket_*`, `connector`, `metal_plate`, `tubes`)

Texture / consumable MVTec categories (carpet, hazelnut, …) are **not** used.
**Not** SAF imagery, manuals, or a production system.

## What it demonstrates

1. **Auto-route** — CLS-prototype match across metal / electronics banks; **Out of Scope** if none fit
2. **Detect** — DINOv2-base mid-layer features + PatchCore → anomaly score + heatmap
3. **Analyse (local)** — structured screening + offline maintenance RAG
4. **Deep diagnosis (on demand)** — Grok vision LLM, grounded on detector + manuals
5. **Audit** — model versions, part-match scores, thresholds, retrieved doc IDs, security banner

## Mapping to the full SAF proposal

| This build | Full feasibility stack ([context](../SAF_Defect_Inspection_Project_Context.md)) |
|------------|----------------------------------------------------------------------------------|
| DINOv2-base + PatchCore (mid layers) | DINOv2-L / SigLIP, PatchCore / EfficientAD |
| CLS-prototype routing + OOS | Calibrated open-set recognition |
| Heatmap + crop | Grounding DINO + SAM 2 |
| Local template + Grok (external preview) | On-prem VLM (e.g. Nemotron Nano VL) |
| Mock manuals + MiniLM | Multimodal RAG over real publications |
| MVTec / VisA / MPDD metal-electronics proxies | Contingent real-data pilot under SAF constraints |

## Setup

```bash
conda activate saf-demo
cd Defense-maintenance/mini-demo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Grok API key

```bash
cp .env.example .env
# edit .env → set XAI_API_KEY=...
chmod 600 .env
```

> **Security:** deep analysis calls `api.x.ai`. Detection / RAG stay local. SAF production must be air-gapped.

## One-time data & model prep

```bash
# Metal / electronics proxy stack only
python scripts/download_data.py

python scripts/train_patchcore.py --max-train 60
python scripts/build_rag_index.py
python scripts/prepare_gallery.py
python scripts/eval_baseline.py
```

## Launch

```bash
./run_demo.sh
# http://127.0.0.1:7860
```

**Demo flow**
1. Pick a gallery image (or upload) — category resets to **`auto`**, prior results clear
2. **Run inspection** — dropdown updates to the detected part; review heatmap + manuals
3. **Deep analysis (Grok)** once — wait for the ⏳ banner (20–45 s)
4. Change image for the next part (auto reset) or upload a desk object → **Out of Scope**

## CLI

```bash
python scripts/run_one.py path/to/image.png --no-vlm --overlay-out /tmp/overlay.png
python scripts/run_one.py path/to/image.png --category pcb4 --deep --no-vlm
```

## Metrics

See [`reports/metrics.md`](reports/metrics.md). Domain gap still applies — these numbers do **not** equal SAF operational performance.

## CS meeting script

Use [deck/CS_Preview_Outline.md](deck/CS_Preview_Outline.md). Emphasise **fasteners + wiring + PCB + metal parts**; do not demo carpet/hazelnut.

## Layout

```
mini-demo/
  manuals/           # PROXY maintenance docs (fastener / cable / PCB / metal)
  src/pipeline/      # features, detector, describe, pipeline
  src/analysis/      # Grok client
  src/rag/           # part-family-aware retrieval
  src/app/           # Gradio UI
  scripts/           # download, train, eval, gallery
  reports/           # metrics
  deck/              # CS outline
  .env               # XAI_API_KEY (gitignored)
```

## Explicit non-goals

- No real SAF data
- No claim that manufacturing AUROC equals vehicle maintenance performance
- No production dependence on an external LLM

## License / data notice

MVTec AD, VisA, and MPDD are subject to their own research licenses. Mock manuals are synthetic demonstration text.
