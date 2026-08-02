# Defense-maintenance — SAF Defect Inspection Preview

Proxy demonstration and proposal context for an AI-enabled **mechanical / electronics** defect inspection system (detect → analyse → maintain), intended as a preview for SAF feasibility discussions.

**Not** SAF imagery, manuals, or a production system.

## Contents

| Path | Description |
|------|-------------|
| [`mini-demo/`](mini-demo/) | Runnable Gradio halfway stack (DINOv2 + PatchCore + offline RAG + optional Grok) |
| [`SAF_Defect_Inspection_Project_Context.md`](SAF_Defect_Inspection_Project_Context.md) | Project context / technical framing |
| `SAF_Defect_Inspection_Feasibility_Draft_Sections.docx` | Draft feasibility sections |

## Quick start (demo)

```bash
cd mini-demo
python3 -m venv .venv && source .venv/bin/activate   # or: conda activate saf-demo
pip install -r requirements.txt

# Optional: deep diagnosis via xAI Grok
cp .env.example .env   # then set XAI_API_KEY

python scripts/download_data.py
python scripts/train_patchcore.py --max-train 60
python scripts/build_rag_index.py
python scripts/prepare_gallery.py

./run_demo.sh
# http://127.0.0.1:7860
```

Full instructions, proxy datasets (MVTec / VisA PCB / MPDD), and CS meeting notes: **[`mini-demo/README.md`](mini-demo/README.md)**.

## Security notes

- Put API keys only in `mini-demo/.env` (gitignored). Never commit secrets.
- Operator-collected images land in `mini-demo/data/collected/` (gitignored) with a
  provenance manifest. Treat them as sensitive until the customer says otherwise.
- Grok deep analysis calls an **external** API — preview only. Detection and RAG are local.
- SAF production path is intended to be fully offline / air-gapped.

## License / data

Public datasets (MVTec AD, VisA, MPDD) remain under their own research licenses. Mock manuals in `mini-demo/manuals/` are synthetic demonstration text.
