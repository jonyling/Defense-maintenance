# PROXY / NON-SAF — Printed Circuit Board Assembly Inspection

> **Disclaimer:** Synthetic demonstration content for the SAF Defect Inspection demo. Not an official military or OEM procedure.

## Scope
Populated printed circuit board assemblies (proxy: VisA `pcb1`/`pcb2`/`pcb3`) used in vehicle electronics, control units, and communications equipment.

## Defect modes
- Missing, misplaced, or rotated components.
- Insufficient, excess, or bridged solder joints.
- Lifted pads, damaged tracks, or scratched solder mask.
- Bent or misinserted through-hole leads.
- Contamination: flux residue, conductive debris, moisture ingress.

## Inspection procedure
1. Observe ESD controls; ground wrist strap before handling.
2. Compare board against the reference assembly drawing / golden sample.
3. Inspect each solder joint under magnification for wetting and fillet shape.
4. Trace suspect nets for track damage or bridging.
5. Correlate the AI heatmap region with the specific reference designator.
6. Record designator, defect class, and photo ID in the maintenance log.

## Acceptance criteria (proxy)
- All components present, correctly oriented, within placement tolerance.
- Solder fillets show good wetting; no bridges between adjacent pads.
- No exposed copper from track damage on signal or power nets.

## Recommended actions
| Finding | Action |
|---------|--------|
| Solder bridge | Rework with wick/iron; retest continuity |
| Missing / misplaced component | Place correct part per BOM; reflow and inspect |
| Damaged track | Repair with approved jumper method or replace board |
| Flux residue only | Clean per approved solvent procedure; accept |
| Moisture / corrosion | Dry, clean, and perform insulation resistance test |

## Post-repair verification
Functional test and, where specified, in-circuit test before return to service. Retain before/after imagery for the maintenance record.
