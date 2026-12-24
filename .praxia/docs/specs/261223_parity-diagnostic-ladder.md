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

A person comparing Prolix with OpenMM gets, from the start, static and distributional measures of the difference, and a fixed procedure that turns a failed measure into a named cause, a verdict on each engine, and a fix. The first use is the solvated 1vii PME energy gap, compared again on a 64^3 grid against thermal noise (decision D-12).

## Non-goals

- Restating the Tier A to D limits of the 261211 spec or the estimators of the 261222 statistics spec.
- Trajectory observables for 1vii, which wait (see "Metrics that wait").
- Pressure or virial measurement, which waits for phase 2.
- Implementing order-5 Coulomb splines in Prolix (a possible fix only).
- Judging Pallas, GPU, CUDA FFI or triclinic paths. The first case runs the CPU neighbor-list path.
- Changing `REGRESSION_EXPLICIT_PME` or overwriting the 32^3 gold.

## Functional requirements

- FR-1: The ladder measures energy and force error on the gold configuration, for each physics term and each class of atom.
  It reports every row of "Static metrics". Atom classes come from connected components of the gold exception graph (three atoms with water charges are water, one atom is an ion, anything else is solute). The terms are reciprocal (mesh, self, background), Coulomb direct, LJ direct and 1-4 exceptions.
- FR-2: The ladder measures how the engine difference is distributed over many configurations.
  It reports every row of "Distributions over frames", evaluating Prolix, OpenMM and the reference on the same frames, nonbonded energy and forces only.
- FR-3: The ladder produces the frame set as its own artifact, under a written protocol.
  It builds the full 1vii system with bonds from `data/pdb/1VII.pdb` by the recipe in `_emit_1vii_gold`, minimises the energy, then runs OpenMM CUDA (context checked by `openmm_cuda_guard.py`) with a Langevin middle integrator at 300 K, friction 1 per ps, seed 261223, 2 fs, constrained bonds to hydrogen and rigid water, PME with the gold's alpha, cutoff and switch on a 64^3 grid, no dispersion correction, in the fixed Modeller box. It discards 100 ps and saves 20 frames 10 ps apart (all judgement values). It stores positions, particle parameters and exceptions with a sha256. It need not equal the gold system. Exceptions read back from OpenMM have returned garbage before (backlog 5055), so a system rebuilt from the stored arrays must reproduce the source system's nonbonded energy within 0.01 kcal/mol on every frame, both on OpenMM Reference (double).
- FR-4: The ladder lists every metric it did not measure, with the reason, and never counts it as a pass.
  This covers the rows of "Metrics that wait" and any failed measurement. A gated row (one with a numeric limit) that was not measured makes the run outcome `fail`, including every frame row when the frame set cannot be produced. Rows that wait and report-only rows do not affect the outcome.
- FR-5: The ladder judges both engines against a reference that imports neither engine.
  The reference is NumPy only: exact Ewald (converged direct and reciprocal sums, energy and forces), switched LJ, exclusion and 1-4 terms by minimum image, and smooth PME at orders 4 and 5 on any grid. Controls are the k cutoff ladder, alpha invariance, finite differences, the rocksalt Madelung constant, and two-body hand-computed values for the switch, an excluded pair and a scaled 1-4 pair.
- FR-6: The ladder judges implementation correctness and discretisation accuracy as separate gates.
  Implementation compares each engine with the reference at the same order, grid and alpha. Accuracy compares each engine with exact Ewald. Engine-to-engine agreement cannot by itself name a wrong engine.
- FR-7: The ladder follows fixed localisation steps after any failed row and returns one verdict from a closed list.
  The steps, the list and the fixes are under "Localisation".
- FR-8: A new 64^3 OpenMM gold is built from the arrays of the existing gold.
  Positions, box, charges, LJ parameters and exceptions are copied unchanged, the system is rebuilt from them (as `openmm_terms` in `scripts/experiments/nl_1vii_term_decomp.py` does), and only the grid changes. The Modeller path is not re-run and exceptions are not read back. The file is `data/oracles/openmm_8.3.1/nl_1vii_g64.json`; the 32^3 file stays.
- FR-9: The 1vii regression test fails when Prolix departs from the reference, not only from OpenMM.
  At both 32^3 and 64^3 it compares Prolix (production float32) with the NumPy order-4 reference: `|dE| <= 0.2` kcal/mol and force relative L2 `<= 1e-4`. At 64^3 it also compares with the OpenMM gold: `|dE| <= 0.596`, force relative L2 `<= 5e-4`, solute relative force RMS `<= 5e-4`, solute maximum component error `<= 0.15` kcal/(mol A). The strict energy xfail is removed in the change that makes the energy assertion pass. The existing `force_rmse < 3.0` assertion stays as a live ceiling, lowered to 1.1 times the first measured value (judgement). A target that fails gets its own strict xfail beside that ceiling; no limit is widened. The test asserts that `PROLIX_PME_GRID_POINTS` is unset.

### Static metrics

`X` is the exact reference: Coulomb direct and reciprocal sums both converged, with the LJ cutoff and switch kept because they are part of the Hamiltonian. `M` is the reference at matched settings, including the 9 A direct cutoff. `O` is OpenMM Reference (double), `P` is Prolix. Energies are kcal/mol, forces kcal/(mol A). "float32" is the production bundle path (`make_bundle_from_system` casts box and positions, `src/prolix/physics/system.py:1826` and `:1910`); "float64" is the term kernels evaluated from the gold arrays. Gates against `O` and `X` use float32 `P`; float64 `P` is reported beside them.

| Metric | Unit | Compared | Limit | Why this limit |
|---|---|---|---|---|
| Total energy | kcal/mol | P - O, 64^3 | <= 0.596 | D-12, kT at 300 K. Weak evidence here, since about -0.34 is already expected |
| Total energy accuracy | kcal/mol | P - X, O - X | <= 0.596 each | Same scale, per engine |
| Total and reciprocal energy, implementation | kcal/mol | P - M(4), O - M(5) | float32 <= 0.2; float64 <= 0.02 | Registered in `nl_1vii_recip_discriminate.bth.toml`; 32^3 reciprocal gave 0.0016 and 2e-7 |
| LJ direct, Coulomb direct | kcal/mol | P - M | float32 <= 0.1; float64 <= 1e-4 | 0.1 is the existing 1vii band; float64 value is judgement |
| 1-4 exceptions | kcal/mol | P - M, O - M | <= 0.01 | Existing decomposition control |
| Force relative L2, RMS(diff)/RMS(ref) | none | P - O, P - X, O - X | <= 5e-4 | Tier A0, which was set against CUDA double at matched order; the transfer is judgement |
| Force relative L2, implementation | none | P - M(4), O - M(5) | float32 <= 1e-4; float64 <= 1e-6 | Judgement; never measured |
| Solute force relative RMS | none | P - O, P - X | <= 5e-4 | Tier A0; bulk water dilutes solute errors |
| Solute maximum component error | kcal/(mol A) | P - O, P - X | <= 0.15 | Tier A0 |
| All-atom maximum component error | kcal/(mol A) | P - O, P - X | <= 0.30 | Judgement, borrowed from the Tier A1 solute bound |
| Per-atom error norm p50, p90, p99, max, by class; force scale bias `<dF.F>/<F.F>`; angle between force vectors | kcal/(mol A), none, degrees | P - X, O - X, P - O | report only | No defensible limit yet (OQ3) |
| Pressure from the volume derivative (isotropic) | bar | P - O, P - M(4), O - M(5) | report only | No limit derived for this system; the 88 bar Tier D value came from water density under NPT and is not reused |

The pressure row is a central difference in volume (dV = 2e-3 V) in float64 with the grid dimensions fixed and the neighbor list rebuilt. Molecules come from the exception graph and move rigidly with their centroid, so no masses are needed.

A constant energy offset is harmless for NVT dynamics, minimisation and reweighting of one topology at one box, because it gives no force and cancels in normalised weights. It is not harmless when it depends on volume, on lambda or charge state, when totals from different systems are subtracted, or when it is the sum of two term errors that cancel. Forces matter in every dynamical use, so a passing energy never excuses a force row.

### Distributions over frames

`dE(x) = E_P(x) - E_O(x)`. All rows use the 20 frames of FR-3 at 64^3.

| Metric | Unit | Compared | Limit | Why this limit |
|---|---|---|---|---|
| SD of dE, one-sided 95% upper bound | kcal/mol | P - O | <= 0.298 (0.5 kT) | Judgement: for Gaussian dE the reweighting efficiency is about exp(-0.25) = 0.78. With 20 independent frames the bound is about 1.37 times the SD |
| SD of dE against the reference | kcal/mol | P - M(4), O - M(5), M(4) - X, M(5) - X | report only | Names which engine or setting produces the spread |
| SD of per-term dE | kcal/mol | P - M, O - M | report only | Locates the spread |
| Reweighting effective sample size, Kish, divided by K | none | weights exp(-dE/kT) | report only | Follows from the SD; 20 frames are too few to gate |
| SD of solute-water and solute-solute interaction energy difference | kcal/mol | P - O | report only | A total can hide solute errors; obtained by zeroing the charges and epsilons of each group |
| Force relative L2, worst frame | none | P - O, P - X, O - X | <= 5e-4 | As the static row |
| Force relative L2 implementation, worst frame | none | P - M(4), O - M(5) | float64 <= 1e-6 | As the static row |
| Per-atom force error norm, pooled over frames, p50, p90, p99, max, by class | kcal/(mol A) | P - X, O - X, P - O | report only | OQ3 |

### Metrics that wait

These limits live in the cited specs, as amended by decision D-04, and are not restated here.

| Metric | Unit | Reference | Limit lives in | Why it waits |
|---|---|---|---|---|
| NVE drift, energy fluctuation ratio | kcal/(mol ns dof), none | absolute | 261211 Tier B | Needs trajectories in both engines with a bonded Prolix system; the gold has none (A6) |
| Temperature split, density, g_OO, D, kappa_T, eps_0 | K, g/cm3, none, cm2/s, 1/bar, none | OpenMM | 261211 Tier C, 261222 spec | Properties of water boxes or of long runs; 1vii is not a Tier C target (OQ5) |
| Protein RMSD, RMSF, Ramachandran, Ala2 PMF | A, none, kcal/mol | OpenMM | 261211 Tier C | Needs ns-scale trajectories (OQ5) |
| Pressure limit, per-axis volume derivative, pressure against X | bar | O, M, X | none yet | The isotropic value is measured first (static metrics); a limit needs a derivation for this system |

### Localisation

Each failed row gets its own verdict, and every term is scored for each engine separately, so no dominant term is needed. The run reports the list of (row, verdict). Its outcome is `pass` if every gated row was measured and none fails, `diagnosed` if every gated row was measured and every failed row has a verdict other than `measurement_invalid`, `reference_suspect` or `unresolved`, and `fail` otherwise. Run the steps in order.

A term misses its comparison when its energy exceeds the static limit for that term (the direct-term limits apply to O - M as well as P - M) or when RMS(dF_term) divided by the RMS of the total reference force exceeds the implementation force limit, float64 1e-6 (judgement). The "SD of dE against the reference" row misses when an implementation SD exceeds 0.02 kcal/mol (judgement).

1. Compare protocols with `diff_baseline_parity`, read OpenMM alpha and grid from the context, and ignore only the declared differences: reference engine, spline order (4 against 5, A9), precision, platform, and alpha within 1e-9 relative. The function compares exactly, so the ladder filters its output. Any other difference gives `protocol_mismatch`.
2. Check the measurement: the rebuilt OpenMM system reproduces its gold within 0.01 kcal/mol; terms sum to the total within 0.05 (float32) and 0.01 (OpenMM); the neighbor list pair set equals brute force; float64 force equals a central finite difference within 1e-5 relative on 30 sampled atoms (judgement); reference controls pass. A failure gives `measurement_invalid`, or `reference_suspect` if a reference control failed.
3. Evaluate `P` in float64. A row that fails in float32 and passes in float64 gives `precision`, and stops for that row.
4. In float64, score each failed row by term: engine against `M` at matched settings, then against `X`.
5. For a term that misses `M`, sweep grid {32, 48, 64, 96} and alpha {0.30, 0.34, 0.40}, comparing with `M` at the same settings, and break the error down by atom class. Total Coulomb moves with alpha at a fixed cutoff and grid even in correct code, so only `X` must be alpha-invariant. Only the reference can sweep spline order, because Prolix lacks order 5 and OpenMM Reference fixes it.

| Failed row | What is compared |
|---|---|
| P - O energy or force | each term: P - M(4), O - M(5), then M(4) - X, M(5) - X |
| P - X or O - X accuracy | that engine against its M, then M - X |
| Solute or maximum force error | the same per term, restricted to the offending atoms |
| SD of dE | SD over frames of P - M(4), O - M(5), M(4) - X, M(5) - X, per term |
| Implementation row | that engine against M, per term, then step 5 |

| Verdict (first that applies) | Condition | Fix |
|---|---|---|
| `protocol_mismatch` | step 1 | Align, re-emit, restart |
| `measurement_invalid` | step 2 | Repair the harness; no engine is judged |
| `reference_suspect` | a reference control fails, or both engines miss M by the same signed amount within 10% | Fix the reference or the shared input arrays |
| `precision` | step 3 | Widen the accumulator or state the float32 floor |
| `prolix_defect` | P misses M in float64 | Fix the component named by the term |
| `openmm_disagrees` | O misses M(5) | Check the gold emitter and M; OpenMM is not patched |
| `discretisation` | engines match M, a row against X or the other engine fails, and the reciprocal part of M - X is the larger | Finer grid, order 5 in Prolix, or a tolerance registered before the next run |
| `truncation` | as above, but the Coulomb direct part of M - X is the larger | Longer cutoff, or larger alpha with a finer grid; spline order does not help |
| `unresolved` | none of the above | Keep the xfail, file debt with the outputs |

The term names the component: reciprocal means spread, influence function, self or background in `pme.py`; a constant in x with no force error means constants, self or background; direct terms mean the cutoff, switch or neighbor list; exceptions mean exclusion and 1-4 tables.

The reference has limits. Order 5 copies OpenMM's Nyquist modulus rule, and whoever writes it may have read `pme.py`. Its Coulomb constant is copied from Prolix, so `P - M` cannot see a wrong constant; only `O - M(5)` can. It reads the same parameter arrays as both engines, so it cannot see a wrong charge made by the converter.

### Worked case: 1vii

The system has 7507 atoms in a 43.31 A cube, alpha 0.34 per A, cutoff 9 A with a switch from 8 A, no dispersion tail, nonbonded only. Numbers are from the research note (runs `29d1497c` and `27bdb3eb`).

| Step | Observation | Reading |
|---|---|---|
| Start, 32^3 | total P - O = -8.649 kcal/mol | fails |
| 1 | order, precision and platform differ, all declared | continue |
| 3 | LJ -0.052 in float32 passes its 0.1 limit (-2e-11 in float64); the total still fails in float64 | continue |
| 4 | reciprocal -8.599 of the total; Coulomb direct +0.002, 1-4 +0.00004 | reciprocal term fails |
| 4 | P - NumPy order 4 differs by 0.0016; O - NumPy order 5 by 2e-7 | both implement their order |
| 4 | against exact -155783.175: order 4 is -5.67, order 5 is +2.93 | `discretisation`, errors of opposite sign |
| Sweep, reference only | at 64^3 the errors are -0.27 and +0.02; P - O reciprocal -0.286 | fix: compare at 64^3 |

The 64^3 total is not measured; adding the direct terms to -0.286 suggests about -0.34 (inferred). No force, frame or direct-truncation number exists for 1vii. There is adverse prior evidence on forces: the host CPU path gave unthresholded force relative L2 on five other regimes of 5.4e-4, 5.1e-4, 5.1e-4, 4.0e-4 (CMAP) and 2.8e-4 (NPT), so three of five exceed 5e-4 (`261222_tier-d-cpu-check.md:11`, decision register line 167). The energy limit was chosen after the 64^3 reciprocal numbers were seen, so a 64^3 energy pass is a regression check, not a confirmation. The research note's caveats stand: dirty tree at run time, campaign created after the run, JSON not hash-checked against the catalog.

The 0.1 kcal/mol band in `nl_omm_parity.bth.toml` also covers the water probe and is not edited. The 1vii limits go in `scripts/experiments/parity_ladder_1vii.bth.toml` before its run, citing D-12 as the change from 0.1.

### What exists and what is missing

| Exists | Gap this spec fills |
|---|---|
| `nl_1vii_term_decomp.py`: energy by term | forces by term, in a new module (the registered script is not edited) |
| `nl_1vii_recip_discriminate.py`: exact and SPME energies | forces, direct space, reusable module |
| `test_v36_pme_and_switched_tail.py`: exact reciprocal forces, `n_max=10`, dense | converged factorised force sum |
| `profiling/parity.py`: RMS, relative, maximum, solute, per term, protocol diff | quantiles, per-atom norms, frame distributions, verdicts |
| `_md_statistics.py` and Tiers A to D | a localisation procedure and a per-engine judge |

From the ACEMD audit, only these lessons apply: per-term limits, solute and maximum errors beside bulk RMS, and a record of margin used (`observed / limit` on every gated row). The localisation procedure is not from the audit.

## Acceptance

Commands run on titanix, Engaging or CI, not on the local machine.

- [FR-1] `uv run pytest tests/validation/test_parity_ladder.py -k static_metrics -q`
- [FR-2] `uv run pytest tests/validation/test_parity_ladder.py -k frame_distributions -q`
- [FR-3] `uv run pytest tests/validation/test_parity_ladder.py -k frame_artifact -q`
- [FR-4] `uv run pytest tests/validation/test_parity_ladder.py -k not_measured -q`
- [FR-5] `uv run pytest tests/validation/test_ewald_reference.py -q`
- [FR-6] `uv run pytest tests/validation/test_parity_ladder.py -k two_gates -q`
- [FR-7] `uv run pytest tests/validation/test_parity_ladder.py -k verdict -q`
- [FR-7] `bth run --tags parity-ladder --campaign-id <id> --output-paths outputs/parity_ladder/1vii.json -- uv run python scripts/experiments/parity_ladder_1vii.py --out outputs/parity_ladder/1vii.json`
- [FR-8] `uv run pytest tests/validation/test_parity_ladder.py -k gold_g64 -q`
- [FR-9] `uv run pytest tests/physics/test_1vii_nl_nonbonded_parity.py -q`

The sidecar registers three outcomes, `pass`, `diagnosed` and a residual `fail`, as defined under "Localisation"; any gated row without a measured value is `fail`. It has one result field per gated row. Its controls run on the real 1vii arrays, each judged on one named row: at 32^3 the total energy P - O row, with term misses judged on energy only, must return `discretisation` (only energies have a known answer there; the force verdicts at 32^3 are reported as results), and with one solute charge scaled by 1.01 in a copy of the Prolix input the float64 total energy P - M(4) row must return `prolix_defect`. Verdicts on other rows of a control do not affect it. A run whose control row returns anything else is `fail`.

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | Prolix Coulomb SPME supports spline orders 3 and 4 only | yes | verified | read: src/prolix/physics/pme.py:429; read: src/prolix/physics/pme.py:605; read: src/prolix/openmm/config.py:288 |
| A2 | The 1vii test takes its grid from the gold file | yes | verified | read: tests/physics/test_1vii_nl_nonbonded_parity.py:112; read: tests/physics/test_1vii_nl_nonbonded_parity.py:156 |
| A3 | The energy path turns grid points into a spacing and derives dimensions again | yes | verified | read: src/prolix/batched_energy.py:597-610 |
| A4 | Requesting 64 points gives (64, 64, 64) for this cubic box, since the bundle box is float32, its float64 mean is exact, and box divided by box/64 is exact | yes | verified | read: src/prolix/physics/system.py:1826; read: src/prolix/batched_energy.py:598-601; read: src/prolix/physics/pme.py:412 |
| A5 | `PROLIX_PME_GRID_POINTS` overrides the grid when no explicit dimensions are passed | yes | verified | read: src/prolix/physics/pme.py:1342-1344 |
| A6 | The 1vii gold bundle has no bonded topology | yes | verified | read: scripts/experiments/nl_omm_parity.py:108-116 |
| A7 | The existing force error helper has no quantiles and no per-atom norms | yes | verified | read: src/prolix/profiling/parity.py:258 |
| A9 | OpenMM Reference used spline order 5 | yes | unverified | deferred: order read from source, not the binary; the NumPy order-5 match is indirect support |
| A10 | OpenMM keeps a requested 64-point grid unchanged | yes | unverified | deferred: needs a run; step 1 reads the context values |
| A11 | Prolix force error at 64^3 with order 4 is within 5e-4 | yes | unverified | deferred: never measured, with adverse evidence on other systems; FR-9 states what happens |
| A12 | Exception-graph components separate water, ions and solute | yes | unverified | deferred: needs a run; class counts are asserted against the atom count |
| A13 | A factorised force k-sum at converged cutoff is affordable for 20 frames of about 7500 atoms | yes | unverified | deferred: only the energy sum has been run |
| A14 | Minimum image is valid for direct space because the cutoff is below half the box | no | unverified | |
| A16 | Direct-space truncation at 9 A and alpha 0.34 is small beside kT | yes | unverified | deferred: needs the converged direct sum; the accuracy row measures it |
| A17 | Exceptions can be read back correctly where the frame emitter runs | yes | unverified | deferred: needs a run; FR-3 checks every frame |
| A18 | The live NumPy reference fits the regression test's run time | yes | unverified | deferred: needs the code; otherwise vendor its output with a sha256 |
| A19 | The float64 term kernels can give forces per term, as they give energies | yes | unverified | deferred: the existing script computes energies only |

## Prior art

- `scripts/experiments/nl_1vii_term_decomp.py`: per-term energies with rebuild and closure controls.
- `scripts/experiments/nl_1vii_recip_discriminate.py`: NumPy exact Ewald and SPME orders 4 and 5.
- `src/prolix/physics/lj_pme.py:256`: order-5 B-spline weights and moduli already exist for dispersion PME (used at `src/prolix/api/ensemble_plan.py:903`), a starting point for Coulomb order 5.
- `src/prolix/profiling/parity.py`: subgroup force parity, protocol diff, margin burn.
- `.praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md`: Tiers A to D.
- `.praxia/docs/specs/261222_tier-c-statistics-tooling.md`: the statistics behind Tier C verdicts.

Queries:
- ripgrep for `nl_1vii`, `virial`, `exact_ewald`, `pme_order` in `src`, `scripts`, `tests`, `.praxia/docs`
- reads of the two parent specs, the research notes and the decision register

## Risks

| Risk | Mitigation |
|------|-----------|
| The energy limit moved from 0.1 to kT after the values were known | D-12; new sidecar; 32^3 gold kept; force and frame rows are still blind |
| A real Prolix defect hides under kT | FR-9 gates Prolix against the matched reference at 0.2 kcal/mol |
| Forces miss 5e-4, as on other systems (5.1e-4 to 5.4e-4) | Strict xfail beside a live ceiling, then localisation |
| Implementation limits set by judgement fail on correct code | Step 3 separates precision; OQ6 is answered before the sidecar |
| Twenty frames from one run are correlated | 10 ps spacing; the bound assumes independence and the report says so |
| kT does not scale with system size | Limits are stated for 1vii only (OQ2) |

## Design decisions

- **D1. Each engine is judged against an independent reference.** The 32^3 gap of 8.6 was -5.67 and +2.93 against exact, which a two-engine comparison cannot show.
- **D2. kT is a scale for one total energy, and the spread of dE over frames is the sampling criterion.** A constant difference does not affect sampling.
- **D3. Quantiles are reported before they are gated.** No source gives a limit, and one chosen after seeing the values would be post hoc.
- **D4. The 64^3 gold is a new file built from the old arrays.** This keeps one configuration across both grids.
- **D5. Distributions over frames are phase 1 and trajectory observables wait.** Single-point evaluations on stored frames give distributions without a bonded Prolix run.
- **D6. The SD gate uses the upper bound.** Gating the point estimate would pass about half the time when the true value equals the limit.

## Open Design Questions

| ID | Question | Alternatives | Status | Decision |
|----|----------|--------------|--------|----------|
| OQ1 | Is 0.596 kcal/mol at 300 K the thermal noise meant? D-12 records it as the agent's reading | kT total (drafted); another unit; dE spread only | Resolved | D-14: kT at 300 K (0.596 kcal/mol) on the total nonbonded energy at 64^3 |
| OQ2 | How should the energy limit scale beyond 1vii? | fixed kT; dE spread only; per atom | Open | |
| OQ3 | Should quantile rows be gated? | report only (drafted); ratio to O - X; values from a calibration system | Open | |
| OQ4 | If order-4 forces fail 5e-4, which fix? Other systems gave 5.1e-4 to 5.4e-4 | finer grid; order 5 from `lj_pme.py` splines (cost unmeasured); a looser limit registered before a new run | Open | |
| OQ5 | Should 1vii get trajectory observables? | frames only (drafted); add 1vii to Tier C | Open | |
| OQ6 | Accept the judgement limits (SD bound 0.5 kT, all-atom max 0.30, implementation force 1e-4 and 1e-6, direct float64 1e-4, ceiling 1.1 times)? | accept; revise before the sidecar | Resolved | D-15: limits with no measured basis are report-only at first; gates are set later from measured values |

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Pressure limit and per-axis volume derivative | the isotropic value has been measured and a 1vii limit is derived |
| Trajectory observables | OQ5 is answered yes |
| Order-5 Coulomb splines in Prolix | an accuracy row fails at 64^3, or a finer grid is too costly |
| Quantile limits | OQ3 is answered on a system other than 1vii |
| Pallas, FFI, GPU and triclinic paths | the CPU ladder passes on 1vii |

## Fixer Tasks

Order: Tasks 1 and 3 are independent; 2 and 4 follow 1; 5 is independent; 6 follows 1 to 5; 7 follows 6. Tasks 6 and 7 are blocked until the owner answers OQ1 and OQ6, and Task 7 also until this spec is reviewed (D-12).

### Task 1: Independent reference (FR-5)

**Files**: `scripts/validation/_ewald_reference.py`, `tests/validation/test_ewald_reference.py`
**Gate**: `uv run pytest tests/validation/test_ewald_reference.py -q`
**Scope estimate**: ~500

1. Copy the energy code from `nl_1vii_recip_discriminate.py` without editing that script.
2. Add factorised exact forces, SPME forces at orders 4 and 5, and the direct, switch, exclusion and 1-4 terms, batched in NumPy.
3. Add the controls of FR-5.

### Task 2: Per-term energy and force adapters for both engines (FR-1)

**Files**: `scripts/validation/_parity_adapters.py`, `tests/validation/test_parity_ladder.py`
**Gate**: `uv run pytest tests/validation/test_parity_ladder.py -k static_metrics -q`
**Scope estimate**: ~300

1. Prolix: float32 production total, and float64 per-term energy and force from the term kernels, without editing `nl_1vii_term_decomp.py`.
2. OpenMM: per-term energy and force from systems built from arrays, and the group-zeroed interaction energies.
3. Both: the volume derivative with centroid scaling and fixed grid dimensions.

### Task 3: 64^3 gold from the existing arrays (FR-8)

**Files**: `scripts/experiments/emit_nl_1vii_grid.py`, `data/oracles/openmm_8.3.1/nl_1vii_g64.json`, `data/oracles/openmm_8.3.1/MANIFEST`, `data/oracles/openmm_8.3.1/README.md`, `tests/validation/test_parity_ladder.py`
**Gate**: `uv run pytest tests/validation/test_parity_ladder.py -k gold_g64 -q`
**Scope estimate**: ~120

1. Rebuild from the 32^3 arrays; at grid 32 require the old energy within 0.01 and the old forces.
2. Emit grid 64, record the context grid, add the sha256 to MANIFEST.
3. Correct the README line that still calls the 1vii comparison a stub. The test requires all arrays but energy, forces and grid to equal the 32^3 file.

### Task 4: Metrics, gates and verdicts (FR-1, FR-2, FR-4, FR-6, FR-7)

**Files**: `scripts/validation/_parity_ladder.py`, `tests/validation/test_parity_ladder.py`
**Gate**: `uv run pytest tests/validation/test_parity_ladder.py -k "frame_distributions or not_measured or two_gates or verdict" -q`
**Scope estimate**: ~450

1. Write the static and frame metrics and the gate record (value, limit, margin used, status).
2. Write the verdict list in its stated precedence as a pure function.
3. Test each verdict with an injected fault in toy inputs.

### Task 5: Frame set emitter (FR-3)

**Files**: `scripts/experiments/emit_nl_1vii_frames.py`, `scripts/slurm/emit_nl_1vii_frames.slurm`, `data/oracles/openmm_8.3.1/nl_1vii_frames.npz`, `data/oracles/openmm_8.3.1/MANIFEST`, `tests/validation/test_parity_ladder.py`
**Gate**: `uv run pytest tests/validation/test_parity_ladder.py -k frame_artifact -q`
**Scope estimate**: ~200

1. Implement the protocol of FR-3, with a tracked sidecar, writing each frame as it is produced.
2. Store the arrays and the sha256, and fail loudly if the rebuild check misses.

### Task 6: Ladder run for 1vii (FR-2, FR-6, FR-7)

**Files**: `scripts/experiments/parity_ladder_1vii.py`, `scripts/experiments/parity_ladder_1vii.bth.toml`, `scripts/slurm/parity_ladder_1vii.slurm`
**Gate**: the `bth run` line in "Acceptance" records an evaluated outcome with both controls held
**Scope estimate**: ~350

1. Create the campaign and commit the sidecar before the run.
2. Evaluate static rows at 32^3 and 64^3 and frame rows at 64^3; persist each engine, grid and frame unit with its own timeout and reuse on matching sha256.
3. Present the results as a private review page.

### Task 7: Update the 1vii regression test (FR-9)

**Files**: `tests/physics/test_1vii_nl_nonbonded_parity.py`
**Gate**: `uv run pytest tests/physics/test_1vii_nl_nonbonded_parity.py -q`
**Scope estimate**: ~120

1. Add the matched-reference assertions at 32^3 and 64^3.
2. Point the OpenMM assertions at `nl_1vii_g64.json`, with the limits of FR-9.
3. Remove the energy xfail only if it passes, and keep the force ceiling.

## Diagram

```mermaid
flowchart TD
  G[64 cubed gold, FR-8] --> S[Static metrics, FR-1]
  K[Frame set, FR-3] --> F[Distributions over frames, FR-2]
  R[Independent NumPy reference, FR-5] --> T[Two gates, FR-6]
  S --> T
  F --> T
  T -->|fail| L[Localisation and verdict, FR-7]
  T --> W[Unmeasured metrics listed, FR-4]
  R --> U[1vii regression test, FR-9]
  G --> U
```

## Revision log

- r0: Initial draft. Nothing was run; no spikes were made.
- r1: Alpha sweep, X definition, campaign margins, float64 path, frame artifact and grid check revised.
- r2: Applied challenge `dsp_69d654682bc3ae6b`; adjudication below. Ids A8 and A15 are retired. Not re-linted: the revision instruction was to run nothing.

### Challenge adjudication (r2)

| Objection | Outcome | Where |
|---|---|---|
| B1 step 1 loops on known differences | fixed: declared differences are filtered | Localisation step 1; worked case |
| B2 dead ends, precision after scoring | fixed: per-row verdicts, per-term miss limits, row-type table, precision first | Localisation |
| B3 regression test passes a broken Prolix | fixed: matched-reference energy and force at 32^3 and 64^3 | FR-9, Task 7 |
| B4 distributions listed, not measured | fixed: frame distributions are phase 1; trajectory observables wait with reasons | FR-2, FR-4, both tables, D5 |
| M1 xfail removes the force guard | fixed: ceiling kept | FR-9 |
| M2 adverse force evidence, borrowed limit | fixed: disclosed | Worked case, Static metrics, Risks, OQ4 |
| M3 pressure needs masses; 88 bar unsupported | fixed: 88 and 1 bar limits dropped, centroid scaling adopted, value reported; the limit waits | Static metrics, Metrics that wait |
| M4 frame set unowned, read-back, SD gate | fixed: protocol, task, rebuild check, upper bound | FR-3, Task 5, D6 |
| M5 partial independence | fixed: two-body controls; limits stated | FR-5, Localisation |
| M6 inconsistent verdicts | fixed: one closed list with precedence, per row, with a run outcome rule; truncation split from discretisation; kernel-path row cut | Localisation |
| M7 toy-only acceptance | fixed: real-data run, outcomes and two controls | Acceptance |
| M8 unowned work, low sizes | fixed: adapter and frame tasks; sizes raised | Fixer Tasks |
| M9 tasks hardcode open questions | fixed: Tasks 6 and 7 blocked; weak evidence noted | Fixer Tasks, Static metrics |
| m1 wrong citation for A3 | fixed | A3 |
| m2 A4 settleable | fixed: verified, fallback removed | A4, FR-9 |
| m3 existing order-5 splines | fixed | Prior art, OQ4 |
| m4 restated tier limits | fixed: pointers only | Metrics that wait |
| m5 missing check tolerances | fixed | Localisation step 2 |
| m6 precision of P rows, step 6, box claim | fixed: precision stated, step 6 and pressure text removed | Static metrics, Localisation |
| Missing metrics | added except per-axis derivative and pressure against X, which wait | both metric tables, Metrics that wait |
| Cuts | taken, except p50 and p90 (the task asked for quantiles and they cost nothing) and isotropic pressure (the task asked for a virial) | Static metrics |
- r3: Re-check of r2. N1: `pass` and `diagnosed` require every gated row to be measured. N2: the 32^3 control is judged on energies only. Linted after this revision.
