# CS Preview Deck Outline — SAF Defect Inspection (Metal / Electronics Proxies)

**Audience:** CS Wong and partner  
**Length:** 10–12 slides · ~10 min talk + 5 min live demo  

---

## Slide 1 — Title
**AI-Enabled Defect Inspection Preview**  
Detect → analyse → deep diagnosis → maintain  
*Proxy stack: fasteners, wiring, PCBs, fabricated metal parts*  

---

## Slide 2 — Why this matters
- Maintenance burden: early defect finding + correct procedure retrieval  
- Defence context: scarce labelled data, strict security, air-gapped ops  
- Ask today: validate direction before full high-level proposal  

---

## Slide 3 — What you will see
**Will see**
- Auto part ID across **metal / electronics** families (not carpet/food textures)  
- Heatmap localisation + structured screening + maintenance excerpts  
- On-demand deep root-cause diagnosis (Grok preview → on-prem VLM in production)  
- **Out of Scope** rejection for non-parts  

**Will not see**
- Real SAF imagery or manuals  
- Air-gapped LLM (external API called out explicitly)  

---

## Slide 4 — Proxy data choice (honest)
| Included | Why |
|----------|-----|
| MVTec screw / metal_nut / cable / transistor | Fasteners + wiring + electronics |
| VisA pcb1–pcb4 | PCB defects; **pcb4 has burnt / melt** |
| MPDD metal parts | Painted brackets / plates / connectors |

Excluded on purpose: carpet, hazelnut, leather, pill, … — weak SAF story.

Public data ≈ **manufacturing good vs damaged**, not field vehicular maintenance. That gap is called out.

---

## Slide 5 — Architecture
DINOv2-base → CLS part routing + PatchCore heatmap → local screening + offline RAG → deep diagnosis (LLM) → audit  

Production replaces external Grok with **Nemotron Nano VL** (or equivalent Western-provenance VLM) via NIM / air-gap.

---

## Slide 6 — Live demo path
1. `auto` category  
2. Bent metal_nut → anomaly + manuals  
3. PCB (esp. burnt pcb4) → **Deep analysis (Grok)**  
4. Desk object → Out of Scope  
5. Audit / security banner  

---

## Slide 7 — Proxy results
Insert `reports/metrics.md`. Caveat: domain gap ≠ SAF performance.

---

## Slide 8 — Security
- Detect / route / RAG: on-premise  
- Deep diagnosis in preview: external API (contrast, not production path)  
- Full programme: threat model + provenance inventory as deliverables  

---

## Slide 9 — Path to feasibility
| Now | Feasibility |
|-----|-------------|
| Manufacturing metal/electronics proxies | Contigent real / synthetic vehicular pack |
| PatchCore + templates + Grok | EfficientAD + on-prem VLM + multimodal RAG |
| Gradio preview | Architecture + security documentation package |

---

## Slide 10 — Ask
1. Confirm technical direction  
2. Align success criteria / access assumptions  
3. Proceed to high-level proposal + feasibility kickoff  

---

## Speaker notes
- Always say **PROXY / NON-SAF**  
- Explicitly call out external Grok as preview-only  
- Prefer metal_nut / cable / pcb4 over any leftover texture examples  
- End on the ask  
