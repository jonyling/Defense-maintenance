# PROXY / NON-SAF — General Mechanical Part Defect Triage

> **Disclaimer:** Synthetic demonstration content for the SAF Defect Inspection mini-demo. Not an official military or OEM procedure.

## Purpose
Triage workflow when an AI anomaly score exceeds the category threshold on a mechanical or vehicular proxy part.

## Triage steps
1. **Confirm sensing** — lighting, focus, and part pose are acceptable; reject poor captures.
2. **Localise** — use heatmap / mask to find the physical region of interest.
3. **Classify severity** — none / low / medium / high based on safety and function impact.
4. **Retrieve procedure** — pull the matching maintenance section (fastener, nut, cable, electronics).
5. **Act** — monitor, repair, replace, or escalate.
6. **Close loop** — log model version, score, images, and human decision (active learning).

## Severity guide
| Severity | Meaning | Typical action |
|----------|---------|----------------|
| none | Below threshold | Continue schedule |
| low | Cosmetic / monitor | Reinspect next interval |
| medium | Function may degrade | Repair/replace at next maintenance window |
| high | Safety / mission risk | Immediate quarantine and corrective action |

## Explainability & audit
Retain: input image, overlay, score, threshold, model IDs, retrieved document IDs, and operator override reason.

## Domain-gap reminder
Public industrial datasets (e.g. MVTec AD) are **proxies**. Real SAF components require controlled data collection, calibration, and security assessment before operational use.
