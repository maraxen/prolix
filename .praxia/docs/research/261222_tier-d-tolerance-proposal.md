---
title: Tier D tolerance proposal for checks the spec leaves without a limit
description: Proposed limits, derivations and gaps for the 20 Tier D OOD harness checks that have no tolerance. Awaiting owner approval; not in the harness or sidecar.
status: draft
task_id: 261222_trustworthy_gates
date: '261222'
---

# Tier D tolerance proposal (backlog 7245, decision D-08)

**Status: proposal. None of these values is active.** None is written into the harness or the
sidecar. No Tier D output was used, CPU-smoke output included.

## Sources and tags

- Spec = `.praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md`. Tier D is
  section 3.4. The master backlog spec (`261211_prolix-master-backlog-dag-...`) adds no Tier D number.
- Base-tier limits used: Tier A0 `force_rel_l2 <= 5e-4` (spec 3.1, a **force** gate only); Tier C
  TIP3P density within 0.005 g/cm3 (3.3); controls C+2 (VJP `< 1e-5`) and C-6 (+353 bar virial bias).
- **[V]** read in this repository. **[S]** quoted from the spec, not re-measured. **[R]** recalled
  literature or convention, unverified. **[E]** my order-of-magnitude estimate, unverified.
  **[J]** judgement.

## Facts that affect every step-0 value

- The 4.41e-4 base-tier force error (DHFR, `9a_ewald_60`) is [S]; its source JSON is not in this
  worktree. It leaves a 12% margin under 5e-4.
- Prolix defaults to `pme_order = 4` [V, `openmm/config.py`]; OpenMM uses order 5 [R]. The harness
  pins alpha and grid on both engines but not the order, so the force floor is probably PME
  discretization, not float32 rounding [E].
- These regimes evaluate at a **minimized** geometry. A different force norm may change the relative L2
  error (size unknown), so the Tier A0 number may not transfer. This also applies to the D-08 5e-4 limit.
- A 5e-4 **energy** limit has no base-tier derivation. Proposing it only keeps energy consistent with
  D-08 [J]. Total energy is insensitive: 5e-4 is about 20 kJ/mol for a 3 nm water box and about
  190 kJ/mol for DHFR [E]. The force check carries most of the sensitivity.
- Numeric floor: float32 unit roundoff is 6e-8; a summed energy or force is good to about 1e-6
  relative [E]. Every 5e-4 limit is far above this rounding floor, but the force limit may be close to the
  discretization floor above.

## Step-0 energy and force (14 checks)

All compare with OpenMM CUDA double, `<`. "F" is `force_rel_l2`, "E" is `energy_rel_err`.

| Regime / check | Proposed | Derivation | Smallest defect caught [E] | Tag |
|---|---|---|---|---|
| NPT F | 5e-4 | Tier A0, same system class (DHFR) | one atom wrong by ~8% of RMS force (N = 23,558) | limit [V], transfer [J] |
| NPT E | 5e-4 | by analogy with D-08 | ~190 kJ/mol | [J] |
| TIP4P-Ew F | 5e-4 | Tier A0; massive atoms only | one atom wrong by ~3% of RMS force | [J] transfer to 4-site water |
| TIP4P-Ew E | 5e-4 | by analogy with D-08 | ~20 kJ/mol | [J] |
| CMAP total F | 5e-4 | Tier A0 | missing CMAP forces should fail | [E] |
| CMAP total E | 5e-4 | by analogy with D-08 | ~12 kJ/mol; **a wrong or missing CMAP energy can pass** | [J] |
| Restraints total F | 5e-4 | Tier A0 | see below; caught | [E] |
| Restraints total E | 5e-4 | by analogy with D-08 | **missing flat-bottom restraints can pass** | [J] |
| Softcore F, 3 lambdas | 5e-4 | Tier A0 | wrong lambda scaling on one water should fail | [E] |
| Softcore E, 3 lambdas | 5e-4 | by analogy with D-08 | ~20 kJ/mol; a wrong lambda scaling is marginal | [J] |

Count: E and F for NPT, TIP4P-Ew, CMAP and restraints (8), and for softcore at three lambdas (6).
With the virial, VJP, 1000-step and three resume checks this makes all 20.

**Restraint estimate** [E], with k = 4184 kJ/(mol nm2) and a 0.05 nm offset [V]:

- Harmonic, 10 atoms: about 52 kJ/mol; force norm about 660 kJ/(mol nm). A dropped term fails both
  E and F.
- Flat-bottom, 10 atoms, r0 = 0.02 nm: about 19 kJ/mol; force norm about 400. Against a total near
  4e4 kJ/mol, 19 kJ is about 5e-4, so dropping it **can pass the energy limit**. The force limit
  allows an error norm of only a few to a few tens of kJ/(mol nm), so it catches the loss.
- The `1e-6` per-group checks do not close this gap on an activated row: they run on the host path.
- If the owner wants total energy to catch it, 1e-4 (about 4 kJ/mol) would, but whether Prolix and
  OpenMM agree that closely with different PME orders is unknown.

**CMAP** [E]: chignolin has only a few CMAP terms, worth perhaps 5 to 30 kJ/mol, comparable with the
energy limit. The `1e-4 kcal/mol` group query covers the CMAP energy, but only on the host path.

## NPT virial pressure (`virial_pressure_abs_diff_bar`, 1 check)

**Proposed: `< 88 bar`.** [J] on the choice of budget; κ is [R].

- Tier A0 gives no usable bound on a pressure. The Tier C density limit does: a pressure bias ΔP
  shifts density by Δρ/ρ = κ_T ΔP, so ΔP = (0.005 / ρ) / κ_T. With ρ ≈ 1 g/cm3 and TIP3P
  κ_T ≈ 5.7e-5 /bar [R], ΔP ≈ 88 bar (111 bar with the experimental water value, 4.5e-5 /bar [R]).
- It uses the whole density budget on a water compressibility, applied to a protein box. A stricter
  choice such as half (44 bar) is equally defensible.
- It trips C-6 (+353 bar) by a factor of four.
- Numeric floor: the harness takes a central difference with ΔV = 2e-3 V, so the pressure noise is
  16.6 δE / (2e-3 V) bar. For DHFR (V ≈ 240 nm3) that is about 34 bar per kJ/mol of energy noise.
  With δE near 1e-6 |E| (0.4 kJ/mol) and two energies, the floor is about 20 bar; if δE were 1e-5
  |E| the noise would exceed the limit [E]. Truncation error of the difference cancels, since both
  engines use the same stencil. **Measure δE before tightening below 88 bar.**
- The spec's ±0.5% NPT figure belongs to the #4019 kernel gate, not to a base tier.

## `custom_vjp` gradient (`custom_vjp_grad_rel_err`, TIP4P-Ew, 1 check)

**Proposed: `< 1e-5` relative L2 against a float64 central difference.** This is the C+2 anchor [S].
Panel 4 states a tighter `< 1e-6` (float32) and `< 1e-9` (float64) without naming the comparator [S].
The floor for a float32 gradient is about 1e-6 [E]. **The harness does not measure this quantity
(value is always null), so a limit alone cannot make the check pass.**

## TIP4P-Ew 1000 steps (`final_pe_rel_diff_vs_openmm`, 1 check)

**No value proposed: there is no defensible derivation.**

- The check compares one final frame from each of two different stochastic trajectories, 2 ps after
  minimization.
- For a 3 nm box the thermal spread of one frame's potential energy is about 180 kJ/mol, so the
  relative difference of two correct runs has a standard deviation near 0.0065 [E]. A 5e-4 limit would
  usually fail a correct engine.
- Tier B's NVE drift limit does not apply to a thermostatted run.
- Recommended design change for the owner: a multi-seed comparison of mean potential energy and
  temperature, judged against OpenMM-vs-OpenMM spread (the C+1 pattern). Spec 3.4 asks for "NVE/NVT
  parity", which one final energy does not test.

## Post-resume continuity (3 checks)

The harness compares a resumed run with the uninterrupted one after `loadCheckpoint`.

What the checkpoint restores [V, `openmm/context.py` `createCheckpoint` / `loadCheckpoint`]:
positions, velocities, box, time, step count, parameters and the PRNG key. It does **not** save the
Morton tile-pair state (permutation, reference positions); it marks it dirty and rebuilds. A rebuild
changes float32 summation order, so bit-identical trajectories are not expected [E].

Thermostat noise is tied to atom or water identity, not to the Morton slot, so a rebuild does not
give an atom different noise [V, `physics/settle.py`: solute draws keyed on `safe_local` (~line 7204),
water draws on `offs_w` or `sO/sH1/sH2` (~lines 7403 and 7444); seeds are
`fold_in(key, step)` in `openmm/context.py`, with key and step count both restored]. This was read
statically; no resume was executed.

| Check | Proposed | Derivation | Floor | Tag |
|---|---|---|---|---|
| Volume, nm3 | `== 0` | no barostat, box restored verbatim | exact | [V] by construction; the check cannot fail in this NVT setup unless the box is corrupted |
| Energy, kJ/mol | `< 1` | **none from base tiers** | float32 step at 4e4 is 0.004 | [J] |
| Temperature, K | `< 0.05` | **none from base tiers** (1 kJ/mol of kinetic energy is 0.045 K at 5,400 DOF) | about 1e-5 | [J] |

The argument for the energy and temperature values is discrimination only: a resume with a lost PRNG
key or wrong state should differ by tens of kJ/mol and kelvins after 100 steps, and rounding
differences should stay far smaller [E]. How fast rounding differences grow over 100 steps has not
been measured. `== 0` would be right only if all state were restored and execution were
deterministic.

## Issues tolerances cannot fix

- `build_row` nulls a passing **host-path** check on an activated row [V]. The CMAP group query, the
  four restraint group queries and the softcore `dU/dlambda` checks are host-path, so if those rows
  activate, `tier_d_pass` stays false even with every limit set.
- `custom_vjp` is unmeasured (above).
- Spec 3.4 lines for triclinic and large box still read `< 1e-4`; D-08 replaces them for this harness.
  The spec is marked final and was not edited.

## Owner decisions needed

1. Step-0 E/F at 5e-4, accepting that total energy can miss small terms (or tighten restraints/CMAP).
2. Virial pressure: 88 bar or a stricter fraction.
3. VJP at 1e-5, and whether to implement the measurement.
4. Replace the TIP4P-Ew single-frame comparison.
5. Post-resume values as judgement calls, or derive them from a repeat-run measurement.
6. How host-path checks should count on activated rows.
