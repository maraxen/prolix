---
title: 'NVE drain #4071: static code scout and outcome-to-fix map'
description: Which drift suspects the queued arm D/E job can test, a missed lead in the water constraint, and what to change for each outcome. Static trace, nothing run.
status: draft
task_id: 261222_nve_4071_scout
date: '261222'
confidence: ''
sources: ''
---
# NVE drain #4071: static code scout and outcome-to-fix map


Status: static trace by a read-only reviewer agent; nothing was run. Keep jobs 34105036 and
34105048 queued. The line numbers are as of `e8093be`.

## Read the results in this order

1. Slurm log: any `RuntimeWarning` about FFI load or fallback (flags are recorded, not asserted).
2. Sign of each drift, before using r (r takes absolute values).
3. r = |drift(0.5 fs)| / |drift(1.0 fs)|, then arm E.

| Result | What it means | Next step | Where |
|---|---|---|---|
| r <= 0.35 at both cutoffs | Scheme error; shrinking dt is not the fix (OpenMM at 1 fs is +0.00016) | Test the water-constraint hypothesis, then solute RATTLE convergence | `settle.py:1346`, `:403`, `:7395`, `:7682`, `:7755` |
| r >= 0.70, arm E > 1e-3 | Force mismatch at t=0 | Per-term isolation against float64; first rule out a reference mismatch (energy guard is loose) | `ensemble_plan.py:2103-2260`; arm script `:567-581` |
| r >= 0.70, arm E <= 1e-3 | Only the t=0 forces agree | Dynamic effects: float64 positions into forces, pair-count saturation, energy/force consistency along the run. Accumulators are already float64 here | arm script `:255`, `:299-349`; `pallas_tile_pairs.py:2014` |
| Inconclusive (0.35-0.70, or cutoffs disagree) | r near 0.5 suggests error proportional to dt | Run the water-constraint spike before longer seeds | `settle.py:1346` |

## Main lead (hypothesis)

The water constraint fits a rigid template to the unconstrained new positions (Horn quaternion).
Old positions are used only for periodic unwrapping. Checked by reading `_settle_water_batch`
(`settle.py:403-512`). Miyamoto-Kollman SETTLE and SHAKE correct along the old bond directions;
the solute RATTLE here does. A projection based on the new geometry is not guaranteed symplectic
or time-reversible. That this causes the drain is NOT shown.

Discriminator (not run): small float64 rigid-water NVE at dt 1.0 and 0.5 fs, comparing the
current fit, the fit plus rigid velocity projection before each drift, and reference-direction
SETTLE.

## Spec suspects against the queued job

- Hybrid float32 SETTLE/RATTLE: off. The job command exports `PROLIX_BAOAB_F64_INTERNAL=1`.
- Float32 position and force casts: live. Arm E compares at the same rounded positions, so it
  cannot see position rounding or anything dynamic.
- Centre-of-mass removal once per chunk: not reached by this NVE loop, so it did not cause the
  measured drift.
- Tile-pair count clamps silently at capacity and the script does not report saturation.

## Limits of the queued diagnostic

One static configuration for arm E; one seed and 5 ps per arm D point; initial momenta are not
constraint-projected, so compare r across jobs, not absolute drift.
