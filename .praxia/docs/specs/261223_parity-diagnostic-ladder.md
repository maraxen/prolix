---
title: Parity metrics and diagnostic ladder for engine comparisons (1vii PME)
description: The metrics checked at the outset of an engine comparison, the ordered steps that locate the cause of a failure, and the 1vii 64^3 case.
status: draft
task_id: 261222_trustworthy_gates
date: '261223'
sources: '.praxia/docs/research/261222_1vii-term-decomposition.md; .praxia/docs/decisions/2026-12-22_tier-c-gates-decisions.md (D-09, D-12); .praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md; .praxia/docs/specs/261222_tier-c-statistics-tooling.md; .praxia/docs/research/261210_acemd-engine-audit.md'
---

# Spec: Parity metrics and diagnostic ladder

## Goal

A person comparing Prolix with OpenMM gets, from the start, a wide set of static and distributional measures, and a fixed procedure that turns a failed measure into a named cause, a verdict on which engine is wrong, and a fix. The first use is the solvated 1vii PME energy gap, compared again on a 64^3 grid against thermal noise (decision D-12).

## Non-goals

- Restating the Tier A to D gates of the 261211 spec or the estimators of the 261222 statistics spec.
- Running a Tier B or Tier C campaign, or setting margins for observables that have none.
- Implementing order-5 splines in Prolix (listed as a possible fix only).
- Judging Pallas, GPU, CUDA FFI or triclinic paths. The first case runs the CPU neighbor-list path.
- Changing `REGRESSION_EXPLICIT_PME` or overwriting the 32^3 gold.

## Functional requirements

- FR-1: The ladder measures energy and force error for each physics term and for each class of atom.
  It reports every row of "Static metrics" below. The solute mask and atom classes come from connected components of the gold exception graph (a three-atom component with water charges is water, a single atom is an ion, anything else is solute). A row that was not measured is reported as `not_measured` and never counts as a pass.
- FR-2: The ladder compares the volume derivative of the energy, as a pressure, between engines.
  Neither engine is asked for a virial. Both use a central difference in volume with molecules moved rigidly by their centre of mass (dV = 2e-3 V), in float64, with the neighbor list rebuilt. `energy_fn_from_bundle` cannot do this, because it takes only a point count and the bundle stores float32 arrays. The Prolix side therefore sums the term kernels in float64, with the reciprocal term from `make_spme_energy_fn(grid_dims=...)`, as `nl_1vii_term_decomp.py` does with `pin=True`. The float64 precision and finite-difference steps use the same path. This pressure tests the kernels, not the float32 production path.
- FR-3: The ladder measures how much the energy difference changes from one configuration to another.
  It evaluates both engines on the same K frames and reports the mean and standard deviation of dE(x) = E_prolix(x) - E_openmm(x), in kcal/mol and in kT. The frame set is its own artifact: one full 1vii system with bonds, its exported nonbonded arrays, and K = 20 fixed-box frames from an equilibrated OpenMM run spaced at least 10 ps (K and spacing are judgement values). It need not equal the gold system. Both engines evaluate the nonbonded energy of the exported arrays on those positions. The limit applies to the point estimate of the SD. The one-sided 95% upper bound is reported beside it, since the relative uncertainty of an SD from 20 independent frames is about 16%.
- FR-4: The ladder records the ensemble and distributional results that the existing tiers produce, next to the static rows.
  It computes none of them itself. Each row of "Ensemble and distributional metrics" is either filled from a run of the named tool or shown as `not_measured`.
- FR-5: The ladder judges both engines against an independent reference that imports neither engine.
  The reference is NumPy only: exact Ewald reciprocal energy and forces (factorised k-sum), real-space erfc, switched LJ, exclusion and 1-4 terms by brute-force minimum image, and smooth PME energy and forces at orders 4 and 5 on any grid. It carries convergence controls (k cutoff ladder, alpha invariance, finite-difference force check, rocksalt Madelung constant).
- FR-6: The ladder judges implementation correctness and discretisation accuracy as two separate gates.
  The implementation gate compares each engine with the reference at the same order, grid and alpha. The accuracy gate compares each engine with exact Ewald. Engine-to-engine agreement is reported as a third number and cannot by itself name a wrong engine, because both can be wrong, or both acceptable and still apart.
- FR-7: The ladder follows fixed localisation steps after any failed row and names a diagnosis and a fix.
  The steps and the two tables are under "Localisation". The output is one of: protocol mismatch, discretisation, Prolix defect, reference defect, precision, kernel path, or unresolved.
- FR-8: A new 64^3 OpenMM gold is built from the arrays of the existing gold.
  Positions, box, charges, LJ parameters and exceptions are copied unchanged, the OpenMM system is rebuilt from them (as `openmm_terms` in `scripts/experiments/nl_1vii_term_decomp.py` does), and only the grid changes. The Modeller path is not re-run, because it could change the coordinates, and exceptions are not read back from OpenMM. The file is `data/oracles/openmm_8.3.1/nl_1vii_g64.json`; the 32^3 file stays.
- FR-9: The 1vii regression test compares Prolix with the 64^3 gold at thermal noise and at the Tier A0 force limits.
  Total energy `|dE| <= 0.596` kcal/mol, relative force L2 `<= 5e-4`, solute relative force RMS `<= 5e-4`, solute maximum component error `<= 0.15` kcal/(mol A). The test asserts that the realised Prolix grid is (64, 64, 64), recomputed with `compute_pme_grid_dims` from the same spacing expression and box dtype that `batched_energy.py` uses. If the derived grid differs, the test pins it with `PROLIX_PME_GRID_POINTS=64` through `monkeypatch` and records that the default derivation overshoots. The strict xfail is removed in the same change that makes the energy test pass. A force limit that fails gets its own strict xfail with the measured value; no limit is widened.

### Static metrics

`X` is the exact reference: Coulomb direct and reciprocal sums both converged (direct summed to half the box, not stopped at 9 A), with the LJ cutoff and switch kept because they are part of the Hamiltonian. `M` is the NumPy reference at matched settings, including the 9 A direct cutoff. `O` OpenMM Reference (double), `P` Prolix. Energies are kcal/mol, forces kcal/(mol A). kT at 300 K is 0.596 kcal/mol.

| Metric | Unit | Compared | Limit | Why this limit |
|---|---|---|---|---|
| Total energy | kcal/mol | P - O, 64^3 | <= 0.596 | D-12. A scale choice, not a sampling criterion (D2) |
| Total energy accuracy | kcal/mol | P - X and O - X | <= 0.596 each | Same scale, per engine |
| Reciprocal energy, implementation | kcal/mol | P - M(order 4); O - M(order 5) | float32 <= 0.2; double <= 0.02 | Registered in `nl_1vii_recip_discriminate.bth.toml`; 32^3 gave 0.0016 and 2e-7 |
| LJ direct, Coulomb direct | kcal/mol | P - O and P - M, each term alone | float32 <= 0.1; float64 <= 1e-4 | 0.1 is the existing 1vii band; float64 value is judgement (observed 2e-11) |
| 1-4 exceptions | kcal/mol | P - O and P - M | <= 0.01 | Existing decomposition control |
| Force relative L2, RMS(diff)/RMS(ref) | none | P - O, P - X, O - X | <= 5e-4 | Tier A0 |
| Force relative L2, implementation | none | P - M(4), O - M(5) | float32 <= 1e-4; double <= 1e-6 | Judgement; unmeasured |
| Solute force relative RMS | none | P - O, P - X | <= 5e-4 | Tier A0; bulk water dilutes solute errors |
| Solute maximum component error | kcal/(mol A) | P - O, P - X | <= 0.15 | Tier A0 |
| All-atom maximum component error | kcal/(mol A) | P - O, P - X | <= 0.30 | Judgement, borrowed from the Tier A1 solute bound |
| Per-atom error norm at p50, p90, p99, p99.9, max, by class | kcal/(mol A) | P - X, O - X, P - O | report only | No defensible per-quantile limit yet; see OQ3 |
| Per-term force relative L2 | none | P - O and P - M per term | report only | Locates a failure; the total is gated |
| Net force, norm of the sum | kcal/(mol A) | each against zero | report only | Mesh methods do not conserve momentum exactly |
| Net force and torque per rigid water | kcal/(mol A), kcal/mol | P - X, O - X | report only | These are what survive constraints |
| dV pressure | bar | P - O | <= 88 | D-09 value for NPT DHFR, transferred to 1vii (judgement) |
| dV pressure, implementation | bar | P - M | <= 1 | Judgement; float64 noise is far below it |
| SD of dE(x) over K frames | kcal/mol | P - O | <= 0.298 (0.5 kT) | Reweighting efficiency is about exp(-0.25) = 0.78 for Gaussian dE (judgement) |
| Mean of dE(x) | kcal/mol | P - O | report only | A constant does not change NVT sampling |

A constant energy offset is harmless for NVT dynamics, minimisation and reweighting of one topology at one box, because it gives no force and cancels in normalised weights. It is not harmless when it depends on volume (NPT: background and dispersion tail scale with 1/V), on lambda or charge state (alchemy), when totals from different systems or boxes are subtracted, or when it is the sum of two per-term errors that cancel. Forces matter in every dynamical use, so a passing energy never excuses a force row.

### Ensemble and distributional metrics

| Metric | Unit | Compared | Limit | Why this limit, and source |
|---|---|---|---|---|
| NVE total-energy drift | kcal/(mol ns dof) | absolute value | <= 0.001 | Tier B: about 0.5 K/ns |
| sd(E_total)/sd(U) | none | absolute value | <= 0.02 | Tier B: fluctuation of the conserved energy stays small |
| Solute minus water temperature | K | within one engine | <= 1.5 | control C-5: catches the known solute-cooling defect |
| Density, NPT | g/cm3 | O | 0.005, by the 90% interval of `compare_means` | Tier C margin; D-04 replaced the older test form |
| g_OO curve RMSE | none | O | <= 1.5 x O-A against O-B | Tier C: scaled to seed-to-seed noise; judgement |
| D, kappa_T | cm2/s, 1/bar | O | margin registered per campaign; none set | statistics spec OQ4 |
| eps_0 | none | O, ratio | [1/1.1, 1.1] | D-02: judgement, sized to the affordable sampling |
| Ala2 (phi, psi) | JS; kcal/mol | O | <= 0.02; <= 0.3 | Tier C; 0.3 is about 0.5 kT |
| Protein RMSD KS D (decorrelated frames); RMSF r; Rama L1 | none | O | <= 0.12; >= 0.95; <= 0.03 | Tier C values, inherited; KS on the thinned statistic (statistics spec D5) |
| Potential energy mean and spread per build | kcal/mol | O | margin registered per campaign; none set | `compare_means` (OQ5) |

Static rows run first. An ensemble run starts only after the static implementation gate passes, or with a written waiver.

### Localisation

Run the steps in order and stop at the first that explains the failed value to within its limit.

1. Compare protocols with `diff_baseline_parity`: cutoff, switch, alpha, realised grid dimensions, spline order, dispersion correction, exclusions, constraints, constants, precision, platform. Read the OpenMM alpha and grid from the context (`getPMEParametersInContext`). That call does not return the spline order, which comes from the source and the NumPy order-5 match (A9).
2. Check the measurement: rebuild the OpenMM system from the gold arrays (reproduces the gold within 0.01), terms sum to the production total, neighbor list equals brute force, and each engine's force equals its own finite difference on sampled atoms.
3. Split by term, energy and force, with `nl_1vii_term_decomp.py` extended to forces. A term is dominant when it holds at least 0.8 of the summed absolute differences.
4. Compare the dominant term in each engine with the reference at matched settings, then with exact.
5. Sweep the settings of that term. Grid {32, 48, 64, 96, 128} and order {4, 5}: a discretisation error shrinks toward exact as the grid grows, a defect does not. Alpha {0.30, 0.34, 0.40}: compare each engine with M at the same alpha, cutoff and grid. Total Coulomb moves with alpha at a fixed 9 A cutoff and fixed grid even in correct code, through truncation; only the converged reference must be invariant. Rigid translations by fractions of a grid cell: the spread is the mesh noise. Precision float32 and float64.
6. Break the error down by atom class, distance to the box face, excluded-pair membership and pair distance near the switch and cutoff.

Scoring at step 4 (P and O scored separately, so "both" and "neither" are possible):

| Engine against M (matched) | Engine against X (exact) | Verdict for that engine |
|---|---|---|
| pass | pass | correct and accurate |
| pass | fail | correct code, settings too coarse |
| fail | pass | unexplained: the reference or the declared settings differ from what ran |
| fail | fail | defect in that engine or wrong inputs to it |

If both engines miss M in the same way, suspect the reference or the shared inputs before either engine.

| Diagnosis (signature) | Fix |
|---|---|
| Protocol mismatch (step 1) | Align the protocol, re-emit, rerun from step 1 |
| Discretisation (matches M, misses X, shrinks with grid) | Finer grid; or implement order 5 in Prolix (cost unmeasured); or register a tolerance before the next run |
| Spread or deconvolution defect (misses M, grid sweep does not converge) | Fix `pme.py`; add the failing array as a regression test |
| Constants, self or background (constant in x, zero force error, or departs from M as alpha or V changes) | Use the shared constant; fix the term; test volume dependence |
| Exclusions or 1-4 (error on excluded atoms, departs from M as alpha changes) | Fix the index or scale table or the erf correction |
| Cutoff, switch or tail (error in direct terms near the switch) | Match switch and tail declaration; fix the kernel |
| Precision (vanishes in float64) | Widen the accumulator or state the float32 floor as the limit |
| Kernel path (one Prolix path misses M, another matches) | Fix that kernel; add a path-to-path test |
| Neighbor list (brute force disagrees) | Fix list construction or capacity |
| Reference defect (O misses M(5)) | Fix the gold emitter; OpenMM is not patched |
| Unresolved (no step explains it) | Keep the xfail, file debt with the step outputs, do not widen a limit |

The reference reads the same parameter arrays as both engines, so it cannot see a wrong charge or sigma made upstream by the converter. Step 2's rebuild and a parameter diff against the OpenMM `System` cover that.

### Worked case: 1vii

The system has 7507 atoms in a 43.31 A cube, alpha 0.34 per A, cutoff 9 A with a switch from 8 A, no dispersion tail, nonbonded only. The following numbers are from the research note (runs `29d1497c` and `27bdb3eb`).

| Step | Observation | Reading |
|---|---|---|
| Start, 32^3 | total P - O = -8.649 kcal/mol | fails |
| 3 | reciprocal -8.599 (99.4%), LJ -0.052, Coulomb +0.002, 1-4 +0.00004 | reciprocal dominates |
| 4 | P - NumPy order 4 differs by 0.0016; O - NumPy order 5 by 2e-7 | both implement their order correctly |
| 4 | against exact -155783.175: order 4 is -5.67, order 5 is +2.93 | both settings are inaccurate, with opposite signs |
| 5, grid | at 64^3 the errors are -0.27 (order 4) and +0.02 (order 5); P - O reciprocal -0.286 | discretisation |
| 5, precision | LJ -0.052 in float32, -2e-11 in float64 | precision |
| Diagnosis | 32^3 is too coarse for either engine at kT | fix: compare at 64^3 |

Neither engine was shown defective in the reciprocal energy. At 32^3 both miss kT against exact, so the gap was two discretisation errors adding.

Still open at 64^3: the total has not been measured. Adding the direct terms to the reciprocal -0.286 suggests about -0.34 (inferred). The direct-space truncation error at 9 A against X is also unmeasured, so the total accuracy row has no predicted outcome. Force error, virial and dE spread have never been measured at any grid, so no force outcome is predicted. The energy limit was chosen after these numbers were seen, so a 64^3 energy pass is a regression check, not a confirmation; the force, pressure and frame rows are the parts still blind. The research note's caveats stand: the tree was dirty at run time, the campaign was created after the run, and the JSON was not hash-checked against the catalog.

The 0.1 kcal/mol band in `nl_omm_parity.bth.toml` also covers the water probe and is not edited. The 1vii limits are registered in the new sidecar `scripts/experiments/parity_ladder_1vii.bth.toml` before its run, with D-12 cited as the change from 0.1.

### What exists and what is missing

| Exists | Gap this spec fills |
|---|---|
| `nl_1vii_term_decomp.py`: energy by term | forces by term, atom classes |
| `nl_1vii_recip_discriminate.py`: exact and SPME energies, cubic box | forces, direct space, reusable module |
| `test_v36_pme_and_switched_tail.py`: exact reciprocal forces, `n_max=10`, dense (N, M) | converged factorised force sum for 7507 atoms |
| `profiling/parity.py`: RMS, relative, maximum per component, solute, per term, protocol diff | quantiles, per-atom norms, dE spread, gates with `not_measured` |
| `validate_tier_d_ood.py`: dV virial limit 88 bar | a static 1vii virial |
| `_md_statistics.py`: builds, verdicts, eps_0 | nothing; reused as is |
| Tiers A to D (261211) | a localisation procedure, and exact Ewald as a per-engine judge |

From the ACEMD audit, only these lessons apply: per-term limits so one term cannot spend another's margin, solute and maximum errors beside bulk RMS, a virial or pressure check, and a record of margin used (`observed / limit`, reported for every gated row). The 261211 spec already adopts them. The localisation procedure is not from the audit.

## Acceptance

Commands run on titanix, Engaging or CI, not on the local machine.

- [FR-1] `uv run pytest tests/validation/test_parity_ladder.py -k static_metrics -q`
- [FR-2] `uv run pytest tests/validation/test_parity_ladder.py -k virial -q`
- [FR-3] `uv run pytest tests/validation/test_parity_ladder.py -k frame_spread -q`
- [FR-4] `uv run pytest tests/validation/test_parity_ladder.py -k not_measured -q`
- [FR-5] `uv run pytest tests/validation/test_ewald_reference.py -q`
- [FR-6] `uv run pytest tests/validation/test_parity_ladder.py -k two_gates -q`
- [FR-7] `uv run pytest tests/validation/test_parity_ladder.py -k diagnosis -q`
- [FR-8] `uv run pytest tests/validation/test_parity_ladder.py -k gold_g64 -q`
- [FR-9] `uv run pytest tests/physics/test_1vii_nl_nonbonded_parity.py -q`

The diagnosis tests inject a known fault into toy inputs (order change, dropped self term, one scaled exclusion, a float32 cast, a constant offset) and require the matching diagnosis. The gold test requires that every array except `energy_kcal`, `forces_kcal_mol_A` and `pme_grid_points` equals the 32^3 file.

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | Prolix SPME supports spline orders 3 and 4 only, so order 5 cannot be matched today | yes | verified | read: src/prolix/physics/pme.py:429; read: src/prolix/physics/pme.py:605; read: src/prolix/openmm/config.py:288 |
| A2 | The 1vii test takes its grid from the gold file, so a new gold path changes the grid | yes | verified | read: tests/physics/test_1vii_nl_nonbonded_parity.py:112; read: tests/physics/test_1vii_nl_nonbonded_parity.py:156 |
| A3 | The production path turns grid points into a spacing and derives dimensions again, so the realised grid must be checked | yes | verified | read: src/prolix/api/bundle_md.py:1044; read: src/prolix/physics/pme.py:396-420 |
| A4 | Requesting 64 points gives exactly (64, 64, 64) for this box in float32 | yes | unverified | deferred: needs a run; FR-9 asserts it |
| A5 | `PROLIX_PME_GRID_POINTS` overrides the grid when no explicit dimensions are passed | yes | verified | read: src/prolix/physics/pme.py:1342-1344 |
| A6 | The 1vii gold bundle has no bonded topology, so it cannot drive an ensemble run | yes | verified | read: scripts/experiments/nl_omm_parity.py:108-116 |
| A7 | The existing force error helper has no quantiles and no per-atom norms | yes | verified | read: src/prolix/profiling/parity.py:258 |
| A8 | The 88 bar virial limit is in force in the Tier D harness | yes | verified | read: scripts/validation/validate_tier_d_ood.py:45 |
| A9 | OpenMM Reference used spline order 5 | yes | unverified | deferred: order read from source, not the binary; the NumPy order-5 match to 2e-7 is indirect support, recorded in the research note |
| A10 | OpenMM keeps a requested 64-point grid unchanged | yes | unverified | deferred: needs a run; step 1 reads the context values |
| A11 | Prolix force error at 64^3 with order 4 is within 5e-4 | yes | unverified | deferred: never measured; FR-9 states what happens if it fails |
| A12 | Exception-graph components separate water, ions and solute in this gold | yes | unverified | deferred: needs a run; the class counts are asserted against 7507 atoms in Task 1 |
| A13 | A factorised force k-sum at converged cutoff fits in memory and time for 7507 atoms | yes | unverified | deferred: energy sum took under 1 s per the discriminate sidecar; the force sum is not written |
| A14 | Brute-force minimum image is valid for direct space because the cutoff is below half the box | no | unverified | |
| A15 | The exported nonbonded arrays of a rebuilt 1vii system can be evaluated by the Prolix bundle builder the gold uses | yes | unverified | deferred: needs a run; if it fails the frame row is `not_measured` |
| A16 | Direct-space truncation at 9 A and alpha 0.34 is small beside kT for this box | yes | unverified | deferred: needs the converged direct sum of Task 2; the total accuracy row measures it |

## Prior art

- `scripts/experiments/nl_1vii_term_decomp.py`: per-term energies for 1vii with rebuild and closure controls.
- `scripts/experiments/nl_1vii_recip_discriminate.py`: NumPy exact Ewald and SPME orders 4 and 5.
- `src/prolix/profiling/parity.py`: subgroup force parity, protocol diff, margin burn.
- `scripts/validation/_md_statistics.py`: build-level equivalence and eps_0.
- `.praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md`: Tiers A to D.
- `.praxia/docs/specs/261222_tier-c-statistics-tooling.md`: the statistics behind Tier C verdicts.

Queries:
- ripgrep for `nl_1vii`, `virial`, `exact_ewald`, `pme_order` in `src`, `scripts`, `tests`, `.praxia/docs`
- reads of the two parent specs, the research notes and the decision register

## Risks

| Risk | Mitigation |
|------|-----------|
| The energy limit moved from 0.1 to kT after the values were known | Recorded as D-12; new sidecar; 32^3 gold kept; blind rows named above |
| A real defect of a few tenths of a kcal/mol hides under kT | The implementation gate is 0.2 (float32) and 0.02 (double) against matched settings |
| Order 4 forces miss 5e-4 at 64^3 and the test cannot go green | Strict xfail with the measured value, then localisation; limits unchanged |
| kT does not scale with system size | Limits are stated for 1vii only; OQ2 |
| The NumPy reference shares a convention error with one engine | Analytic controls (Madelung, alpha invariance, finite difference) |
| One configuration is taken as representative | FR-3 frames; single-frame rows are labelled as such |

## Design decisions

- **D1. Each engine is judged against an independent reference, not against the other.** The 32^3 gap of 8.6 was -5.67 and +2.93 against exact, which a two-engine comparison cannot show.
- **D2. kT is a scale for the total energy, and the spread of dE over frames is the sampling criterion.** A single-configuration difference says nothing about sampling if it is constant, and a small one can hide large variation.
- **D3. Quantiles are reported before they are gated.** No source gives a per-quantile limit, and inventing one after seeing the distribution would be a post-hoc criterion.
- **D4. The 64^3 gold is a new file built from the old arrays.** This keeps the 32^3 results reproducible and keeps one configuration across both grids.

## Open Design Questions

| ID | Question | Alternatives | Status | Decision |
|----|----------|--------------|--------|----------|
| OQ1 | Is 0.596 kcal/mol at 300 K the thermal noise meant? D-12 records it as the agent's reading | kT total (drafted); kT per some unit; dE spread only | Open | |
| OQ2 | How should the energy limit scale for systems larger than 1vii? | fixed kT; limit on dE spread only; per atom | Open | |
| OQ3 | Should quantile rows be gated, and against what? | report only (drafted); ratio to O - X at matched order; absolute values from a calibration system | Open | |
| OQ4 | If order-4 forces fail 5e-4 at 64^3, which fix is preferred? | finer grid; implement order 5; register a looser limit before a new run | Open | |
| OQ5 | Should 1vii get an ensemble comparison? It is not in the Tier C target list, and needs the full system with bonded terms | static and frame rows only (drafted); add 1vii to Tier C | Open | |
| OQ6 | Accept the judgement limits (dE spread 0.5 kT, all-atom max 0.30, implementation force 1e-4/1e-6, pressure 88 and 1 bar; gating the SD point estimate rather than its upper bound)? | accept; revise before the sidecar is committed | Open | |

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Order-5 splines in Prolix | a force or energy accuracy row fails at 64^3, or a finer grid is too costly |
| Quantile limits | OQ3 is answered, using a system other than 1vii |
| Ladder on Pallas, FFI, GPU and triclinic paths | the CPU ladder passes on 1vii |
| Ladder for other systems | a second system is compared |

## Fixer Tasks

### Task 1: Static metrics, gates and diagnosis (FR-1, FR-3, FR-4, FR-6, FR-7)

**Files**: `scripts/validation/_parity_ladder.py`, `tests/validation/test_parity_ladder.py`
**Gate**: `uv run pytest tests/validation/test_parity_ladder.py -k "static_metrics or frame_spread or not_measured or two_gates or diagnosis" -q`
**Scope estimate**: ~350

1. Write NumPy-only functions for atom classes, every static force row, and the dE spread.
2. Write gate evaluation that records value, limit, margin used and `pass`, `fail`, `report` or `not_measured`.
3. Write the step 4 scoring table and the diagnosis table as pure functions, with the injected-fault tests.

### Task 2: Independent reference (FR-5)

**Files**: `scripts/validation/_ewald_reference.py`, `tests/validation/test_ewald_reference.py`
**Gate**: `uv run pytest tests/validation/test_ewald_reference.py -q`
**Scope estimate**: ~350

1. Copy the energy code from `nl_1vii_recip_discriminate.py` without editing that registered script.
2. Add factorised exact forces, SPME forces at orders 4 and 5, and the direct, switch, exclusion and 1-4 terms, all batched in NumPy.
3. Test convergence, alpha invariance and finite differences on synthetic systems.

### Task 3: 64^3 gold from the existing arrays (FR-8)

**Files**: `scripts/experiments/emit_nl_1vii_grid.py`, `data/oracles/openmm_8.3.1/nl_1vii_g64.json`, `data/oracles/openmm_8.3.1/MANIFEST`, `data/oracles/openmm_8.3.1/README.md`, `tests/validation/test_parity_ladder.py`
**Gate**: `uv run pytest tests/validation/test_parity_ladder.py -k gold_g64 -q`
**Scope estimate**: ~120

1. Build the OpenMM Reference system from the 32^3 arrays; at grid 32 require the old energy within 0.01 and the old forces.
2. Emit grid 64 on the cluster, record the grid read from the context, add the sha256 to MANIFEST.
3. Correct the README line that still calls the 1vii comparison a stub.

### Task 4: Ladder run for 1vii (FR-2, FR-3, FR-6, FR-7)

**Files**: `scripts/experiments/parity_ladder_1vii.py`, `scripts/experiments/parity_ladder_1vii.bth.toml`, `scripts/slurm/parity_ladder_1vii.slurm`, `tests/validation/test_parity_ladder.py`
**Gate**: `uv run pytest tests/validation/test_parity_ladder.py -k virial -q`, then a `bth run` record with an evaluated outcome
**Scope estimate**: ~300

Depends on Tasks 1 to 3.

1. Commit the sidecar with the limits of "Static metrics" and the campaign created before the run.
2. Evaluate static rows and the dV pressure at 32^3 and 64^3; emit the K frames once with sha256 stamps and reuse them on resume.
3. Persist each engine, grid and frame unit as it finishes, and give each its own timeout.
4. Present the results as a private review page.

### Task 5: Update the 1vii regression test (FR-9)

**Files**: `tests/physics/test_1vii_nl_nonbonded_parity.py`
**Gate**: `uv run pytest tests/physics/test_1vii_nl_nonbonded_parity.py -q`
**Scope estimate**: ~60

Depends on Tasks 3 and 4, and on review of this spec (D-12).

1. Load `nl_1vii_g64.json`; assert the realised grid dimensions.
2. Set the energy limit to 0.596 and remove the strict xfail.
3. Replace `force_rmse < 3.0` with the three Tier A0 limits.

## Diagram

```mermaid
flowchart TD
  G[64 cubed gold from old arrays, FR-8] --> S[Static metrics, FR-1 and FR-2]
  R[Independent NumPy reference, FR-5] --> T[Two gates, FR-6]
  S --> T
  F[Energy difference over frames, FR-3] --> T
  T -->|fail| L[Localisation steps and fix, FR-7]
  T -->|pass| E[Ensemble results recorded, FR-4]
  T --> U[1vii regression test, FR-9]
```

## Revision log

- r0: Initial draft. Nothing was run; no spikes were made.
- r1: Alpha sweep compares each engine with the matched reference; X defined; D and kappa_T margins left to campaigns; float64 path for pressure; frame set made its own artifact; grid check for FR-9 specified.
