# Metal / electronics proxy metrics

> **Caveat:** Results are on public **MVTec AD**, **VisA PCB**, and **MPDD** metal parts.
> Texture categories excluded. Not SAF operational performance.

Device: `cuda` · categories evaluated: **14**

**Mean AUROC 0.877** · mean F1 0.801 · mean latency 73 ms

| Category | N test | AUROC | Precision | Recall | F1 | Mean latency (ms) |
|----------|--------|-------|-----------|--------|----|-------------------|
| screw | 40 | 0.850 | 0.692 | 0.900 | 0.783 | 87 |
| metal_nut | 40 | 1.000 | 1.000 | 1.000 | 1.000 | 41 |
| cable | 40 | 0.925 | 0.850 | 0.850 | 0.850 | 69 |
| transistor | 40 | 0.968 | 0.690 | 1.000 | 0.816 | 87 |
| pcb1 | 40 | 0.950 | 0.800 | 1.000 | 0.889 | 87 |
| pcb2 | 40 | 0.792 | 0.800 | 0.800 | 0.800 | 78 |
| pcb3 | 40 | 0.922 | 0.842 | 0.800 | 0.821 | 77 |
| pcb4 | 40 | 0.755 | 0.857 | 0.600 | 0.706 | 81 |
| bracket_black | 40 | 0.812 | 0.588 | 1.000 | 0.741 | 85 |
| bracket_brown | 40 | 0.670 | 1.000 | 0.450 | 0.621 | 63 |
| bracket_white | 40 | 0.913 | 0.905 | 0.950 | 0.927 | 66 |
| connector | 34 | 0.900 | 0.765 | 0.929 | 0.839 | 69 |
| metal_plate | 40 | 1.000 | 0.588 | 1.000 | 0.741 | 63 |
| tubes | 40 | 0.823 | 0.800 | 0.600 | 0.686 | 66 |

## Method
- Backbone: `facebook/dinov2-base`, input 280px
- Features: hidden layers [5, 9] concatenated, 3x3 local neighbourhood aggregation (PatchCore recipe)
- Anomaly: coreset memory bank + kNN patch distance (GPU matmul on L2-normalized features)
- Threshold: 97th percentile of training-normal scores
- Routing: nearest-normal across all banks + CLS-prototype out-of-scope gate
- Deep diagnosis: `grok-4.5` (external API, preview only)

## Interpretation
Image-level AUROC is threshold-free and is the fair headline number. Precision/recall
depend on the automatically fitted threshold, which is deliberately recall-leaning:
borderline calls are escalated to the deep-analysis step rather than silently passed.

## Mapping to full SAF stack
This build covers auto part routing, anomaly scoring + heatmap, local screening,
manual retrieval, and LLM root-cause analysis. Full feasibility adds Grounded-SAM
localisation, an on-premise VLM replacing the external LLM, multimodal RAG over real
publications, the security documentation package, and a contingent real-data pilot.
