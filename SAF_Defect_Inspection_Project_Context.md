# SAF Defect Inspection Project – Conversation Context & Working Notes

**Date compiled:** 25 July 2026  
**Purpose:** Project knowledge base for use in Cursor with Grok 4.5  
**Status:** Early feasibility / high-level proposal stage  
**Budget benchmark (6-month feasibility):** SGD 150,000 – 200,000

---

## 1. Project Overview

**Working title:** AI-Enabled Defect Inspection System with Multimodal RAG for Maintenance Support

**Customer context:** Singapore Armed Forces (SAF) related opportunity (via SNAIC teammate CS Wong). Defence-related defects inspection project.

**Core technical needs:**
- Computer Vision for defects inspection
- Machine Learning / Anomaly Detection
- RAG (Retrieval-Augmented Generation) for maintenance manuals

**Key challenges:**
- No existing labelled dataset available → must build / generate data
- Extremely high security constraints (SAF is very strict)
- Difficult to bring cameras, laptops, and equipment into facilities
- Required to build pretrained model capability in the initial phase
- Potential 5-year contract → serious, long-term engagement
- Customer will almost certainly run a formal security assessment on both the feasibility study and any proposed solution

**Current stage:** Theoretical / high-level proposal + feasibility study design. Need to produce a high-level proposal for alignment, followed by a POC / feasibility study.

---

## 2. Technical Approach Recommendations

### 2.1 Assessment of Suggested Baseline (DINO + SAM)

CS Wong suggested Meta’s **DINOv2** and **SAM** as basic models.

**Evaluation:**
- DINOv2 is an excellent self-supervised backbone for industrial textures and low-data regimes.
- SAM / SAM 2 is strong for precise segmentation once prompts or rough localisation exist.
- However, pure DINOv2 + SAM is **incomplete** as a standalone solution for this use case. It lacks:
  - Anomaly scoring / decision layer
  - Open-vocabulary or multi-class defect understanding
  - Robustness to domain shift
  - Native integration with text/manuals (RAG)
  - Strong explainability and auditability required in defence contexts

**Verdict:** Good foundational *components*, not a complete solution. Treat them as the feature extractor + segmentation engine inside a larger specialised stack.

### 2.2 Recommended Model Stack (Layered)

| Layer | Recommended Components | Purpose |
|-------|------------------------|---------|
| **Backbone** | DINOv2 (ViT-L/14 or larger); SigLIP as complement | Strong self-supervised features for few-shot / anomaly settings |
| **Anomaly Detection** | PatchCore (or variants) on DINOv2 features; EfficientAD; Anomalib library | Core defect detection under extreme data scarcity (normal-only training) |
| **Detection + Segmentation** | Grounding DINO + SAM 2 (Grounded SAM 2); industrial adaptations (e.g. SAID) if needed | Open-vocabulary detection + precise masks |
| **Vision-Language** | Qwen2-VL, InternVL2/3, or Florence-2 | Structured defect descriptions that feed RAG |
| **Multimodal RAG** | ColPali / ColQwen-style or LayoutLM-family + VLM re-ranking | Retrieve relevant maintenance manual sections, procedures, tolerances |
| **Synthetic Data** | Diffusion (ControlNet / IP-Adapter style) + domain randomisation; optional 3D/Omniverse | Essential given no real labelled data |

### 2.3 High-Level Modular Pipeline (“Vision Loop”)

```
Camera Abstraction Layer (supports different sensors)
        ↓
Preprocessing + Calibration + Multi-view (if available)
        ↓
DINOv2 Feature Extraction
        ↓
┌─────────────────────────────────────────────┐
│ Parallel Heads                              │
│ • Anomaly score + heatmap (PatchCore etc.)  │
│ • Open-vocab detection (Grounding DINO)     │
│ • Fine segmentation (SAM 2 / adapted)       │
└─────────────────────────────────────────────┘
        ↓
VLM → Structured defect description + attributes
        ↓
Multimodal RAG → Relevant manual sections + procedures
        ↓
Explainability UI + Human-in-the-loop + Active Learning feedback
```

**Design goals:** Hardware flexibility, progressive improvement over 5 years, clean security boundary (everything can run locally / air-gapped).

---

## 3. Dataset Strategy for Feasibility / POC

Because real SAF data is unavailable, use public industrial proxies + synthetic data.

### Recommended Public Datasets (weekend-feasible)

| Priority | Dataset | Why useful | Size / Notes |
|----------|---------|------------|--------------|
| 1 | **MVTec AD** | Industry standard anomaly detection benchmark. Categories (screw, metal nut, cable, transistor, etc.) map narratively to mechanical/electronic components. Native Anomalib support. | ~5,354 images. Excellent for few-shot / one-class experiments. |
| 2 | **VisA** | More complex objects, higher resolution, includes PCB categories (good proxy for electronic/scientific equipment). | ~10,821 images. Well supported in literature and Anomalib. |
| 3 | **KolektorSDD2** | Real production surface defects. Compact and focused. Strong real-world manufacturing flavour. | ~3,335 images (mostly normal). Fastest to iterate on. |

**POC Strategy:**
- Use public benchmarks + synthetic defects for early months.
- Demonstrate full chain: anomaly detection → segmentation → structured description → mock RAG retrieval.
- Quantify AUROC/PRO, IoU, retrieval precision, latency.
- Frame these as valid proxies for industrial component inspection in maintenance contexts.

---

## 4. Non-Technical Aspects Critical for the Proposal

### 4.1 Security & Compliance (Highest Priority)

SAF will run a formal security assessment. Must be treated as a first-class workstream.

Key principles:
- On-premise / air-gappable by design (no external calls at inference)
- Data minimisation (public + synthetic first)
- Auditability and explainability (logs, heatmaps, confidence)
- Clear data classification, handling, retention, and destruction protocols
- Personnel clearance / camp access lead times
- Device and media control (only approved hardware)
- Software supply-chain and model provenance (versioned, scannable, offline-capable)
- Security documentation package as an explicit feasibility deliverable

### 4.2 Operational Constraints of Working in SAF Camps

- Significant friction: security checks, escorted access, isolation from external internet/tools
- Recommended model: **Hybrid** — majority of development off-site on public/synthetic data; limited scheduled on-site time for real-data collection, validation, and demos only
- Pre-stage all models, libraries, and tools on approved media
- Build schedule buffer for clearance and access delays

### 4.3 Scope Discipline for 6-Month Feasibility (SGD 150–200k)

**In scope:**
- Architecture design + security documentation
- Public dataset + synthetic experiments
- Prototype pipeline (vision + basic RAG)
- Limited real-data pilot (if access granted)
- Performance baselines + go/no-go recommendation

**Out of scope:**
- Production system
- Large-scale real data collection
- Full integration with existing SAF systems
- Long-term sustainment or multi-site deployment

### 4.4 Budget Framing

SGD 150–200k for 6 months is a reasonable benchmark for:
- Small specialist team (CV / anomaly detection / multimodal + security-aware engineering)
- Security overhead and coordination
- Limited compute
- Contingency for access delays

Justify clearly against effort composition and non-technical overhead.

---

## 5. High-Level Proposal Outline (Agreed Structure)

1. Executive Summary  
2. Understanding of Requirements & Constraints  
3. Proposed Technical Approach  
4. Data Strategy  
5. Security & Compliance Approach  
6. 6-Month Feasibility Study Plan (objectives, workstreams, deliverables, success criteria, out-of-scope)  
7. Team, Effort & Commercial Proposal  
8. Key Risks & Mitigations  
9. Path Beyond Feasibility (indicative 5-year view)  
10. Next Steps  

**Priority sections drafted first:**  
A. Security & Compliance Approach  
B. 6-Month Scope, Deliverables & Success Criteria  
C. Risk Register + Effort Justification  

(These were produced as a Word document for discussion with CS Wong.)

---

## 6. Draft Content – Section A: Security & Compliance Approach

### Design Principles
- On-premise / air-gappable by design
- Data minimisation
- Auditability and explainability
- Security as a first-class workstream

### Data Classification, Handling & Residency
- Real imagery, annotations, and models trained on real data treated according to customer-assigned classification
- Storage only on approved systems
- Controlled transfer processes
- Agreed retention and secure destruction protocol
- Public/synthetic development preferred outside restricted environment

### Personnel, Access & Device Control
- Hybrid work model (majority off-site)
- Early identification of personnel needing clearance
- Only approved devices brought into facilities
- Assume limited/no external internet while on-site; pre-stage everything

### Software Supply Chain & Model Provenance
- Official sources + version hashes
- Scannable before introduction into controlled environments
- Prefer offline-capable models and libraries

### Security Documentation Package (Feasibility Deliverable)
- Architecture and data-flow diagrams
- Data classification & handling statement
- Threat model / residual risk summary
- List of external components with provenance
- Operational security procedures for on-site work

---

## 7. Draft Content – Section B: 6-Month Scope, Deliverables & Success Criteria

### Objectives
1. Working end-to-end prototype on public + synthetic data
2. Performance baselines and domain-gap analysis
3. Security-ready architecture and documentation
4. Limited real-data pilot (contingent on access)
5. Clear go/no-go recommendation with residual risks and roadmap options

### In-Scope Workstreams
1. Architecture & Security Documentation
2. Public Dataset & Synthetic Data Experiments
3. Prototype Pipeline Development
4. Limited Real-Data Pilot (Contingent)
5. Evaluation, Risk Assessment & Recommendation

### Key Deliverables
- System architecture + data-flow diagrams
- Working prototype on agreed public/synthetic datasets
- Performance baseline report
- Security documentation package
- Limited real-data pilot results (or documented deferral)
- Final Feasibility Report with go/no-go recommendation

### Draft Success Criteria (to refine with customer)
- Demonstrable end-to-end pipeline with performance consistent with published baselines on proxy data
- Successful structured descriptions + retrieval from sample manuals
- Security documentation accepted as usable input to formal assessment
- Transparent residual-risk statement
- Decision-ready recommendation

---

## 8. Draft Content – Section C: Risk Register & Effort Justification

### Key Risks

| Risk Category | Description | Mitigation Direction |
|---------------|-------------|----------------------|
| Security / Access | Clearance delays, restricted tools, isolation | Hybrid work model, early personnel ID, pre-staging, schedule buffer |
| Data Scarcity | No real labelled data; domain gap | Public proxies + synthetic first; few-shot/anomaly methods; conservative metrics |
| Operational Friction | Checks, escorted access, low productivity on-site | Minimise on-site time; clear advance lists; single security POC |
| Scope Uncertainty | Limited info on components, defects, cameras | Tight scope; modular architecture; regular alignment |
| Technical Performance | Degradation on real conditions | Strong backbones + anomaly methods; domain randomisation; explicit residual risk |
| Security Assessment | Assessment may block progression | Security docs as explicit deliverable; offline-first design; early engagement |

### Effort Justification (SGD 150–200k)
Covers technical leadership, implementation/experimentation, security documentation, coordination/access management, and contingency for security-driven delays. Upper end allows headroom for real-data pilot or extra assessment iterations.

### Key Assumptions
- Hybrid (majority off-site) model is acceptable
- Public + synthetic data accepted as valid for feasibility demonstration
- Real-data pilot is contingent; study remains valuable even if delayed
- Success criteria refined jointly early in the study

---

## 9. Immediate Next Steps (as of late July 2026)

1. Review and refine the three drafted sections with CS Wong.
2. Align on success criteria, access model, and any additional constraints.
3. Draft remaining proposal sections (Executive Summary, full Technical Approach, Data Strategy, Commercial Terms, Path Beyond Feasibility).
4. Prepare for formal high-level proposal submission.
5. Plan weekend-scale experiments on MVTec AD / VisA / KolektorSDD2 using Anomalib + DINOv2 features as a concrete technical proof point.

---

## 10. Useful References from Discussion

- **Anomaly detection library:** Anomalib (supports PatchCore, EfficientAD, etc.)
- **Key public datasets:** MVTec AD, VisA, KolektorSDD2
- **Foundation models:** DINOv2, SAM 2, Grounding DINO, modern VLMs (Qwen2-VL / InternVL family)
- **Security posture:** Offline-first, auditable, hybrid work, explicit security documentation deliverable

---

*This document consolidates the technical recommendations, constraints analysis, and proposal drafting work from the conversation. It is intended as living project context for continued development in Cursor.*
