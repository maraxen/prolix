---
title: Tier C statistics tooling (autocorrelation, bootstrap equivalence, water dielectric, C-8)
description: NumPy tooling that decides whether Prolix agrees with OpenMM on an equilibrium observable, computes eps_0 from whole water molecules, and proves the atom-wrapping negative control trips.
status: draft
task_id: 261222_tier_c_stats_spec
date: '261222'
sources: '.praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md §3.3, §5.2; .praxia/docs/specs/261211_prolix-master-backlog-dag-and-publication-roadmap.md (W3-TIER-C-MULTINS); scripts/validation/validate_release_physics_and_observables.py; scripts/validation/_release_observables_helpers.py; src/prolix/physics/pme.py'
---

# Spec: Tier C statistics tooling (autocorrelation, bootstrap equivalence, water dielectric, C-8)

## Goal

Give the later Tier C campaign a tested tool that says whether Prolix and OpenMM agree on an equilibrium observable. The tool treats correlated frames honestly, computes the static dielectric constant of a water box, and catches the known error of computing dipoles from atom-wrapped coordinates. It covers the tooling half of backlog 7244.

## Non-goals

- Running the campaign: no GPU runs, job submission, frame persistence, bathos sidecar or change to the Tier 4 driver.
- New estimators for g_OO, diffusion, kappa_T, the alanine PMF or Jensen-Shannon divergence.
- eps_0 for boxes with solute or ions, triclinic boxes, or boundary conditions other than conducting (tin-foil) PME.
- Setting margins for observables other than eps_0.

## Functional requirements

- FR-1: The tool estimates how many independent samples a correlated time series contains.
  `statistical_inefficiency(x)` takes `(..., T)` and returns `g` of shape `(...)`, where `g = 2 * tau_int / frame_interval = 1 + 2 * sum(rho_k)`, so `N_eff = T / g`. It uses an FFT autocorrelation and Geyer's initial monotone sequence, batched over leading axes, and clips `g` to at least 1. With `pool_axis`, it averages the autocovariances along that axis (each series about its own mean) before the Geyer sum and returns one `g` for the group; verdict checks use this pooled form across builds. A series with fewer than 4 frames or zero variance raises `ValueError`.
- FR-2: The tool gives a within-trajectory error bar for a mean by resampling blocks of consecutive frames.
  `block_bootstrap_se_mean(x, *, block_len, n_boot, seed)` uses a circular block bootstrap over block sums. The default block length used in reports is `ceil(5 * g)` frames. This number is a diagnostic and never sets a verdict.
- FR-3: The tool compares two engines across paired builds and returns one of four verdicts against a margin the caller must state.
  `compare_paired_builds` takes per-build sufficient statistics `(K, F)` for the reference and test engines, an estimator of pooled sums, a contrast (`difference` or `log_ratio`) and a required `margin` with no default. It draws builds with replacement, using the same draw for both engines, and forms `estimate ± t(q, K-1) * sd(bootstrap) * sqrt(K / (K-1))`. The 90% interval (`q = 0.95`) decides the verdict; the 95% interval is reported. For `log_ratio` the limit is `ln(1 + margin)`, otherwise `margin`. Verdicts are `equivalent` (interval wholly inside the limits), `different` (wholly outside one limit), `inconclusive` (anything else) and `descriptive_only` (fewer than `min_builds = 6` builds, or any build shorter than `20 * g` frames, where `g` is the largest pooled-across-builds value over engines and series). The floor of 20 is a design choice that only rejects badly under-sampled runs; the uncertainty itself comes from the spread across builds. The result also carries the standard error, per-build values, `min_provable_margin = (t(.95) + t(.90)) * se` and `mde_difference = (t(.975) + t(.80)) * se`, both mapped through `exp(.) - 1` for `log_ratio`. `mde_difference` is the effect detectable against zero with the 95% interval; a `different` verdict needs more, because the 90% interval must clear the margin.
- FR-4: The tool computes the static dielectric constant of a pure water box from whole molecules.
  `water_box_dipoles(positions, charges, water_indices, box)` takes `(T, N, 3)` in Å, charges in e, `(W, 3)` indices with oxygen first and an orthorhombic box `(3,)` or `(T, 3)`. It returns `(T, 3)` in e·Å, using each hydrogen's minimum-image displacement from its own oxygen. It raises if a water is not neutral, the first charge is not negative, an O-H distance exceeds 2 Å, or the box is not orthorhombic. `dielectric_from_sums` computes `eps = 1 + 4*pi*C * (<|M|^2> - |<M>|^2) / (3 * <V> * kT)` with `C` in kcal·Å/(mol·e²) and `kT` in kcal/mol, from sums pooled over builds. Per-build eps values are never averaged into the pooled value. `compare_dielectric` applies FR-3 to `log_ratio` of eps and reports `N_eff`, each engine's `|<M>|^2 / <|M|^2>`, and `g` as the maximum over engines and over `Mx`, `My`, `Mz` and `|M|^2`, each pooled across builds (FR-1).
- FR-5: The tool shows that computing dipoles from atom-wrapped coordinates fails the comparison.
  `run_c8_control` computes `M` from wrapped coordinates without rejoining molecules, compares it with the reference engine through FR-3, and returns `controls_held = true` only when the corrupted eps is at least 1.2 times the reference and the verdict is `different`. An `inconclusive` or `descriptive_only` result leaves the control not held. The uncorrected sum lives only in the control module; `water_box_dipoles` has no switch that turns minimum image off.
- FR-6: The release helpers expose the dielectric estimator for Tier 4 style replica arrays.
  `compute_water_static_dielectric(replicas_pos_A, spec, *, box_L, build_ids, temperature_k)` in `_release_observables_helpers.py` takes charges and water indices from `spec.bundle_f64`, refuses `spec.electrostatics != "pme"`, pools replicas that share a build id, and passes `prolix.constants.COULOMB_CONSTANT` to the core.
- FR-7: The protein comparison reports autocorrelation-aware numbers next to its old keys.
  `compare_protein_ensembles` adds `g`, `n_eff_a`, `n_eff_b` and a KS statistic on every `ceil(g)`-th frame for Cα RMSD, Rg and, when present, ligand RMSD. It reshapes the pooled arrays to `(n_replicas, n_frames_per_replica)` first. No p-value is added and no existing key changes.
- FR-8: The statistics core runs without JAX, OpenMM or pymbar and has no Python loop over bootstrap draws.
  Bootstrap draws are a `(n_boot, K)` count matrix multiplied into the `(K, F)` sums.

## Acceptance

All commands run on titanix, Engaging or CI, not on the local machine.

- [FR-1] `uv run pytest tests/validation/test_md_statistics.py -k inefficiency -q`
- [FR-2] `uv run pytest tests/validation/test_md_statistics.py -k block_bootstrap -q`
- [FR-3] `uv run pytest tests/validation/test_md_statistics.py -k equivalence -q`
- [FR-4] `uv run pytest tests/validation/test_md_statistics.py -k dielectric -q`
- [FR-5] `uv run pytest tests/validation/test_md_statistics.py -k c8 -q`
- [FR-6] `uv run pytest tests/validation/test_tier_c_helpers.py -k static_dielectric -q`
- [FR-7] `uv run pytest tests/validation/test_tier_c_helpers.py -k protein_comparison -q`
- [FR-8] `uv run pytest tests/validation/test_md_statistics.py -k pure_and_vectorised -q`

### Synthetic controls have known answers

All use fixed seeds and `numpy.random.default_rng`. Tolerances come from throwaway probes (A8).

| Control (test name contains) | Input | Required result |
|---|---|---|
| inefficiency, white noise | T = 20000 | `1.0 <= g <= 1.15` |
| inefficiency, AR(1) | phi = 0.9, T = 100000, true g = 19 | `g` within 20% of 19 |
| block_bootstrap, AR(1) | same series, block_len = 380 | SE within 20% of `sqrt(19 / T)` |
| equivalence, coverage | K = 8 builds, 3-D OU dipoles, frame 0.5 ps, tau 7 ps, 2800 frames per build, 1000 experiments | 90% interval covers the truth in 86% to 94%, no experiment `descriptive_only` |
| equivalence, at the margin (negative) | true eps ratio = 1.10, margin 0.10, 2800 frames per build | fraction `equivalent` at most 0.08, no experiment `descriptive_only` |
| equivalence, power (positive) | ratio 1.0, margin 0.10, 2800 frames per build | fraction `equivalent` at least 0.70, no experiment `descriptive_only` |
| equivalence, spike-in | ratio 1.30, margin 0.10, 2800 frames per build | fraction `different` at least 0.95, no experiment `descriptive_only` |
| equivalence, one build | K = 1 with three seeds | `descriptive_only` |
| equivalence, short run | any build shorter than `20 * g` (pooled `g`) | `descriptive_only` |
| dielectric, exact | rigid waters straddling faces, then wrapped atom by atom | `M` equals the unwrapped `M` to relative 1e-8 |
| dielectric, closed form | 895 randomly oriented rigid TIP3P waters, 30 Å cube, 300 K, 1000 frames | eps within 10% of `1 + 4*pi*C*N*mu^2 / (3*V*kT)` (about 19.5) |
| c8 (negative) | the same waters wrapped, no rejoining, against whole-molecule reference in 8 builds | corrupted over reference eps at least 5; verdict `different`; `controls_held` true |
| c8, one build | the same corruption with K = 1 | `controls_held` false |

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | Prolix Tier 4 frames are wrapped atom by atom, which splits waters across box faces | yes | verified | read: scripts/validation/validate_release_physics_and_observables.py:2912 |
| A2 | Every Tier 4 replica in both engines starts from one structure, so the current B = 8 is one build | yes | verified | read: scripts/validation/validate_release_physics_and_observables.py:2010; read: scripts/validation/validate_release_physics_and_observables.py:2826 |
| A3 | The current comparison feeds all pooled correlated frames to a two-sample KS test | yes | verified | read: scripts/validation/_release_observables_helpers.py:1921-1922; read: scripts/validation/_release_observables_helpers.py:1968 |
| A4 | Prolix PME drops the k = 0 term on both the standard and Pallas paths, which is the conducting boundary condition | yes | verified | read: src/prolix/physics/pme.py:595; read: src/prolix/physics/pme.py:802-810 |
| A12 | The OpenMM PME reference also uses the conducting boundary condition | yes | unverified | deferred: OpenMM's reciprocal-space source was not read; confirm it before the campaign compares eps_0 |
| A5 | OpenMM charges reach the bundle in elementary charge units | yes | verified | read: src/prolix/openmm/converter.py:1742 |
| A6 | Converter water indices are ordered oxygen, hydrogen, hydrogen | yes | verified | read: src/prolix/openmm/converter.py:1073-1074 |
| A7 | pymbar can switch JAX to 64-bit mode on first use, so the core does not use it | no | unverified | read: scripts/data_prep/fetch_dhfr_benchmark.py:16-22 |
| A8 | With 8 builds the corrected t interval has near-nominal coverage (probe 0.89 to 0.90) and about 5% false equivalence at the margin, while the percentile bootstrap has about 9% | yes | unverified | deferred: dispatch allows one file, so the NumPy probe was not recorded as a spike; re-checked by the equivalence tests in Task 1 |
| A9 | Wrapped-atom dipoles inflate eps far beyond the 20% threshold (random-orientation probe: 1349 against 19) | yes | unverified | deferred: unrecorded NumPy probe; re-checked by the c8 test in Task 2 |
| A10 | TIP3P dipole relaxation under this thermostat is about 7 ps | yes | unverified | deferred: needs trajectories; sets the sampling plan and the control-test series (tau, frame counts); the campaign pilot measures g |
| A11 | Frames from `enforcePeriodicBox=True` and atom-wrapped Prolix frames both give the same dipole after minimum image, because O-H is far below half the box | no | unverified | |

## Prior art

- `scripts/validation/_release_observables_helpers.py` has RDF, diffusion, solute unwrapping and the KS comparison, but no autocorrelation, bootstrap or dielectric code.
- `/home/marielle/repos/molly/src/free_energy/stats.jl` estimates statistical inefficiency in Julia with an initial positive sequence; it is a cross-check for the method, not a dependency.
- `/home/marielle/projects/bathos/src/bathos/linter.py` recognises a `block_bootstrap` pooling unit in sidecars but computes nothing.
- `pymbar` is a prolix dependency with `statistical_inefficiency`; it is not used, see A7.

Queries:
- ripgrep for autocorrelation, block bootstrap, dielectric, statistical inefficiency, minimum image and unwrap in `src`, `scripts`, `tests`
- ripgrep for block bootstrap and autocorrelation in `~/projects/{naurmalade,isochore,xtrax,maraxiom}` (hits only in naurmalade skill text, sidecars and a vendored cosolvkit, none reused)
- praxia `search` over stores for 7244; the backlog and debt legs were unavailable from this worktree, so scope comes from the dispatch and `W3-TIER-C-MULTINS`

## Risks

| Risk | Mitigation |
|------|-----------|
| Builds equilibrated too briefly stay correlated and the interval is too narrow | The campaign records how each build was made; `per_build` values are reported for inspection |
| Eight builds give a noisy standard error | t with K-1 degrees of freedom, `min_builds = 6`, and `min_provable_margin` printed with every verdict |
| `g` is biased low on short series | Autocovariances are pooled across builds, and runs shorter than `20 * g` per build are `descriptive_only` |
| A caller picks the margin after seeing numbers | `margin` has no default and the campaign sidecar must register it before the run |
| Positions of 8 builds exhaust memory | `water_box_dipoles` processes frames in fixed-size chunks; callers may reduce each build to sums and drop positions |
| Pooled agreement is read as converged equilibrium | Results describe what the protocol sampled; reports say so |

## Design decisions

- **D1. Agreement means an equivalence test with a registered margin.** The 90% interval must lie inside the margin, which is a two one-sided test at 5% per side. A non-significant KS test or "within 2 sigma of OpenMM A against B" passes more easily the noisier the run is. OpenMM A against B and Prolix A against B go through the same function as controls and never set a margin. Requiring every registered observable to pass needs no multiplicity correction.
- **D2. The independent unit is the build.** A build is one starting configuration, used by both engines; each engine draws its own velocity and noise seeds. Extra seeds within a build are pooled and add precision, not degrees of freedom. This overrides the parent's "B = 8 independent seeds".
- **D3. Eight builds are planned, six are the floor.** Six leaves 5 degrees of freedom; fewer makes the t quantile too wide to be useful.
- **D4. The build is the bootstrap block.** The percentile bootstrap under-covered with 8 builds (A8), so the interval uses the bootstrap standard error, the `sqrt(K/(K-1))` correction and a t quantile. For a mean this equals a paired interval over builds, which is allowed because builds, not seeds, are the units. Time blocks within a build are a diagnostic only, because resampling both levels over-covered (97% at nominal 90%) and lost power.
- **D5. All frames are used; nothing is subsampled for estimates.** This replaces parent §3.3 item 1 (subsample at `2 * tau_int`, then KS). Subsampling discards data, and the KS statistic stays as a description without a gate.
- **D6. eps_0 assumes conducting boundaries and fixed or per-frame volume.** `<M>` is the pooled mean of the same engine in the same bootstrap draw. The margin applies to eps; for water `(eps - 1) / eps` is near 0.99, so margins on eps and eps - 1 barely differ.
- **D7. The core is a new NumPy and SciPy module under `scripts/validation/`.** `_release_observables_helpers.py` imports JAX, OpenMM and prolix at module level, and importing `prolix.constants` runs `prolix/__init__`. The core therefore takes `coulomb_constant` and `kT` as arguments, and the helper wrapper supplies them.

## Open Design Questions

| ID | Question | Alternatives | Status | Decision |
|----|----------|--------------|--------|----------|
| OQ1 | What margin on eps_0 counts as agreement? | 5% (about 43 ns per engine); 10% (about 11 ns, recommended); 20% (about 3 ns, too loose to catch much) | Open | Owner |
| OQ2 | How much sampling? The parent's `>= 5 ns` gave only 38% chance of declaring equivalence at 10%, against 81% at 11.2 ns (planning values from unrecorded probes that assumed A10, no build variance and no frame floor) | 8 builds x 1.4 ns per engine after a pilot measures g (recommended); keep 5 ns and accept about 15% provable margin; 16 builds x 0.7 ns | Open | Owner |
| OQ3 | How are builds made? | Separate OpenMM NVT equilibrations of at least 200 ps with distinct seeds, final frame handed to both engines (recommended); independently packed boxes; keep one shared start (result stays descriptive only) | Open | Owner |
| OQ4 | Which margins apply to other observables? | Register per observable in the campaign sidecar, reusing the parent's density 0.005 g/cm³ (recommended); derive from a pilot; leave them descriptive | Open | Owner |
| OQ5 | Does the owner accept replacing the parent's KS and "within 2 sigma" gates for eps_0 and scalar means? | Accept D1 and D5 and amend the parent (recommended); keep both gates side by side | Open | Owner |

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Calling the estimators from Tier 4 and persisting per-frame dipoles with a sha256 and completion stamp per build | the Tier C campaign spec is written |
| Curve observables (g_OO, PMF) under the same verdicts | a margin for a curve distance is registered |
| Solute, ion, triclinic or NPT-specific dielectric handling | such a system is added to Tier C (per-frame volume already works) |
| Moving the core into `src/prolix` | a second consumer outside `scripts/` needs it |

## Fixer Tasks

### Task 1: Statistics core and equivalence test (FR-1, FR-2, FR-3, FR-8)

**Files**: `scripts/validation/_md_statistics.py`, `tests/validation/test_md_statistics.py`
**Gate**: `uv run pytest tests/validation/test_md_statistics.py -q`
**Scope estimate**: ~300

1. Add `statistical_inefficiency` (FR-1) and `block_bootstrap_se_mean` (FR-2), importing only NumPy and SciPy.
2. Add the frozen dataclass `EquivalenceResult` with fields `verdict, estimate, ci90, ci95, se, ref_value, test_value, per_build_ref, per_build_test, n_builds, min_provable_margin, mde_difference, reasons`.
3. Add `mean_from_sums(sums)` for `(..., 2)` sums of `(n, sum_x)`, `pool_by_build(sums, build_ids) -> (ids, (K, F))`, and `compare_paired_builds(sums_ref, sums_test, *, estimator, contrast, margin, frames_per_g, n_boot=20000, seed, min_builds=6) -> EquivalenceResult`, where `frames_per_g` is the shortest build length divided by the largest pooled `g` over engines and series. For K < 2 the intervals are NaN.
4. Write the inefficiency, block_bootstrap, equivalence and pure_and_vectorised tests from the control table. Generate OU series with `scipy.signal.lfilter`. The purity test imports the module in a subprocess and asserts `jax`, `openmm` and `pymbar` are absent from `sys.modules`; it also checks with `ast` that no loop or comprehension ranges over `n_boot`.

### Task 2: Water dielectric and C-8 control (FR-4, FR-5)

**Files**: `scripts/validation/_md_statistics.py`, `scripts/validation/_md_statistics_controls.py`, `tests/validation/test_md_statistics.py`
**Gate**: `uv run pytest tests/validation/test_md_statistics.py -k "dielectric or c8" -q`
**Scope estimate**: ~200

1. Add `water_box_dipoles(positions, charges, water_indices, box, *, chunk_frames=256) -> (T, 3)` with the checks in FR-4.
2. Add `dipole_sums(M, volume) -> (6,)` holding `(n, Mx, My, Mz, |M|^2, V)` and `dielectric_from_sums(sums, *, kT, coulomb_constant)`, both broadcasting over leading axes.
3. Add `compare_dielectric(M_ref_by_build, M_test_by_build, *, volume, kT, coulomb_constant, margin, n_boot=20000, seed) -> EquivalenceResult`; inputs are dicts from build id to `(T, 3)`, and the two key sets must match.
4. In the controls module add `run_c8_control(wrapped_pos_by_build, M_ref_by_build, *, charges, water_indices, volume, kT, coulomb_constant, margin, seed) -> dict` with keys `corrupted_over_ref`, `verdict` and `controls_held`.
5. Write the exact, closed-form and c8 tests. The c8 tests include K = 1 giving `controls_held = false`. The exact test also asserts that the uncorrected sum on wrapped atoms differs from the whole-molecule `M`.

### Task 3: Helper wiring (FR-6, FR-7)

**Files**: `scripts/validation/_release_observables_helpers.py`, `tests/validation/test_tier_c_helpers.py`
**Gate**: `uv run pytest tests/validation/test_tier_c_helpers.py -q`
**Scope estimate**: ~120

1. Add `compute_water_static_dielectric` (FR-6). It returns `eps`, `per_build_eps`, `n_builds`, `n_eff`, `g`, `mean_m_sq_ratio` and `descriptive_only`, and accepts positions `(B, T, N, 3)` in Å. Slice water indices to `spec.n_waters` and charges to `spec.n_real_atoms`.
2. Extend `compare_protein_ensembles` (FR-7); leave existing keys untouched.
3. Test the wrapper with a stub `spec` built from `types.SimpleNamespace`, and the comparison with synthetic AR(1) pooled arrays. Use `pytest.importorskip("openmm")`.

## Diagram

```mermaid
flowchart LR
  P[Positions per build and engine] --> D[Whole water dipoles, FR-4]
  D --> S[Sums per build, FR-4]
  A[Scalar series per build] --> G[Autocorrelation length, FR-1]
  G --> B[Block error bar, FR-2]
  G --> S
  S --> E[Paired build comparison, FR-3]
  E --> V[Verdict against registered margin, FR-3]
  P --> C[Wrapped atom control, FR-5]
  C --> E
  D --> H[Release helpers, FR-6 and FR-7]
```

## Revision log

- r0: Initial draft.
