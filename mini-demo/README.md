# SAF Defect Inspection — Metal / Electronics Proxy Stack

Local preview of mechanical / electronics defect inspection for CS discussions.

**Data:** MVTec (`screw`, `metal_nut`, `cable`, `transistor`) · VisA PCB · MPDD metal parts.  
**Not** SAF imagery or a production system.

## What it does

1. Auto-route to a part bank (or Out of Scope)
2. PatchCore anomaly score + heatmap
3. Local screening + offline maintenance RAG
4. Optional Grok deep diagnosis (external API)
5. Study panel: confirm photos → train new parts → update the live decision threshold

## Setup

```bash
cd Defense-maintenance/mini-demo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# GPU torch (if needed):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
cp .env.example .env      # set XAI_API_KEY for Grok
```

## Prep (once)

```bash
python scripts/download_data.py
python scripts/train_patchcore.py --max-train 60
python scripts/build_rag_index.py
python scripts/prepare_gallery.py
python scripts/eval_baseline.py   # optional → reports/metrics.md
```

## Launch

```bash
./run_demo.sh
# http://127.0.0.1:7860
```

**Study flow (in the UI)**  
1. Run inspection on a photo  
2. Confirm **defect-free** or **defective** (type a new category name if needed)  
3. **Train / retrain** once you have enough defect-free images (≥20)  
4. **Update decision threshold** once you have enough collected defects  
5. Optional: **Reset threshold** back to the percentile default  

Collected images live under `data/collected/` (gitignored) with `manifest.jsonl`.  
Live threshold updates use **operator-collected labels only**, not public proxy test sets.

## CLI (optional)

```bash
python scripts/run_one.py path/to/image.png --no-vlm
python scripts/eval_baseline.py
```

## Metrics

See [`reports/metrics.md`](reports/metrics.md). Proxy numbers ≠ SAF performance.

## Layout

```
mini-demo/
  manuals/        mock maintenance docs
  src/pipeline/   detect, describe, collect, threshold
  src/analysis/   Grok client
  src/rag/        retrieval
  src/app/        Gradio UI
  scripts/        download, train, eval
  reports/        metrics
  deck/           CS outline
```

## Non-goals

- No real SAF data
- No claim that manufacturing AUROC equals field maintenance performance
- No production dependence on an external LLM
