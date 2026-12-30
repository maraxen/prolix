---
artifact_url: https://claude.ai/artifact/TXzR6zrxSod6G9MEDEPAmN
title: Tier C statistics tooling (autocorrelation, build-level equivalence, water dielectric, C-8)
description: NumPy tooling that decides whether Prolix agrees with OpenMM on an equilibrium observable, computes eps_0 from whole water molecules, and proves the atom-wrapping negative control trips.
status: draft
task_id: 261222_tier_c_stats_spec
date: '261222'
sources: '.praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md §3.3, §5.2; .praxia/docs/specs/261211_prolix-master-backlog-dag-and-publication-roadmap.md (W3-TIER-C-MULTINS); scripts/validation/validate_release_physics_and_observables.py; scripts/validation/_release_observables_helpers.py; src/prolix/physics/pme.py'
---

# Spec: Tier C statistics tooling (autocorrelation, build-level equivalence, water dielectric, C-8)

## Goal

Give the later Tier C campaign a tested tool that says whether Prolix and OpenMM agree on an equilibrium observable. The tool treats correlated frames honestly, computes the static dielectric constant of a water box, and catches the known error of computing dipoles from atom-wrapped coordinates. It covers the tooling half of backlog 7244.

## Non-goals

- Running the campaign: no GPU runs, job submission, frame persistence, bathos sidecar or change to the Tier 4 driver.
- New estimators for g_OO, diffusion, kappa_T, the alanine PMF or Jensen-Shannon divergence.
- eps_0 for boxes with solute or ions, triclinic boxes, or boundary conditions other than conducting (tin-foil) PME.
- Setting margins for observables other than eps_0.
- Building equilibration inside Prolix (OQ3; backlog 7386).

## Functional requirements

- FR-1: The tool estimates how many independent samples a correlated time series contains.
  `statistical_inefficiency(x)` takes `(..., T)` and returns `g` of shape `(...)`, where `g = 2 * tau_int / frame_interval = 1 + 2 * sum(rho_k)`, so `N_eff = T / g`. It uses an FFT autocorrelation and Geyer's initial monotone sequence, batched over leading axes, and clips `g` to at least 1. A series with fewer than 4 frames or zero variance raises `ValueError`. `pooled_statistical_inefficiency(series)` returns one `g` for a list of 1-D trajectories of possibly unequal length: `C_k = sum_j sum_t (x_jt - xbar_j)(x_j,t+k - xbar_j) / sum_j T_j` for `k < min_j T_j`, then the same Geyer sum; it raises if every trajectory is constant. Verdict checks use this pooled form across builds. Non-finite series or `g` raise `ValueError`.
- FR-3: The tool compares two engines across paired builds and returns one of four verdicts against a margin the caller must state.
  The public entry points are `compare_means(ref, test, *, contrast, margin)` and `compare_dielectric` (FR-4). `ref` and `test` are dicts from build id to `(T,)` or `(S, T)` series with identical key sets, else they raise; both compute `g` and lengths themselves. The sufficient-statistics comparator `_compare_sums` is private. `margin` has no default; `MIN_BUILDS = 6` and `MIN_FRAMES_PER_G = 20` are module constants, not arguments. `difference` is `test - ref` and `log_ratio` is `ln(test / ref)`. Limits are `-L` and `+L`, with `L = margin` for `difference` and `ln(1 + margin)` for `log_ratio`, so eps at margin 0.10 needs a ratio in [1/1.1, 1.1] (-9.1% / +10%). The interval is `theta_hat ± t(q, K-1) * se`; the 90% interval (`q = 0.95`) decides and the 95% interval is reported. `se` is the paired delete-one-build jackknife: `theta_(i)` drops build `i` from both engines and `se = sqrt((K-1)/K * sum_i (theta_(i) - mean_i theta_(i))^2)`. There is no correction factor, `n_boot` or seed.

  Checks run in this order: non-finite series, sums or `g` raise; a non-finite `theta_hat` raises, as does a non-finite `se` with `K >= 2`; `K < 2` gives NaN intervals; `K < 6`, or any contiguous trajectory shorter than `20 * g` frames (`g` the largest pooled value over engines and series), gives `descriptive_only`; otherwise inclusion tests apply. Verdicts are positive inclusion tests: `equivalent` iff `lo > -L` and `hi < L`; `different` iff `lo > L` or `hi < -L`; otherwise `inconclusive`. The floor of 20 is a design choice that only rejects badly under-sampled runs. The result also carries `se`, per-build values, `g`, `per_build_g`, `between_build_sd`, `within_build_se`, `min_provable_margin = (t(.95) + t(.90)) * se` and `mde_difference = (t(.975) + t(.80)) * se`, both mapped through `exp(.) - 1` for `log_ratio`. `mde_difference` is the effect detectable against zero with the 95% interval; a `different` verdict needs more, because the 90% interval must clear the margin. `between_build_sd` is the `ddof=1` spread over builds of the per-build contrast. `within_build_se` has shape `(2, K)` (engine, build): `sqrt(var_b * g / T_b)` for a mean, and `4*pi*C / (3 * <V> * kT) * sd(|M_t - Mbar_b|^2) * sqrt(g / T_b)` for eps.
- FR-4: The tool computes the static dielectric constant of a pure water box from whole molecules.
  `water_box_dipoles(positions, charges, water_indices, box)` takes `(T, N, 3)` in Å, charges in e, `(W, 3)` indices with oxygen first and an orthorhombic box `(3,)` or `(T, 3)`. It returns `(T, 3)` in e·Å, using each hydrogen's minimum-image displacement from its own oxygen. It raises unless `3 * W == N` and the indices are unique and cover `0..N-1`. It also raises if a water has `|sum q| > 1e-4 e`, the first charge is not negative, an O-H distance exceeds 2 Å, the box is not orthorhombic, or positions or box are not finite. `dielectric_from_sums` computes `eps = 1 + 4*pi*C * (<|M|^2> - |<M>|^2) / (3 * <V> * kT)` with `C` in kcal·Å/(mol·e²) and `kT` in kcal/mol, from sums pooled over builds; `dipole_sums` stores the sum of `V`, so `<V> = V / n`. Per-build eps values are never averaged into the pooled value. `compare_dielectric(M_ref, M_test, *, volume_ref, volume_test, kT, coulomb_constant, margin)` applies FR-3 to `log_ratio` of eps. `M_ref` and `M_test` are dicts from build id to `(T, 3)` or `(S, T, 3)`; each volume is a dict from build id to a scalar, `(T,)` or `(S, T)`. It reports `N_eff`, each engine's `|<M>|^2 / <|M|^2>`, and `g` as the maximum over engines and over `Mx`, `My`, `Mz` and `|M|^2`, each pooled across builds (FR-1). Non-finite dipoles, volumes or sums raise `ValueError`.
- FR-5: The tool shows that computing dipoles from atom-wrapped coordinates fails the comparison.
  `run_c8_control(pos_by_build, M_ref_by_build, *, box_by_build, charges, water_indices, volume_ref_by_build, kT, coulomb_constant, margin)` applies `np.mod(pos, box)` itself, so molecule-whole input is corrupted too. It computes `M` without rejoining molecules, compares it with the reference engine through FR-3, and returns `controls_held = true` only when the corrupted eps is at least 1.2 times the reference and the verdict is `different`. An `inconclusive` or `descriptive_only` result leaves the control not held. The uncorrected sum lives only in the control module; `water_box_dipoles` has no switch that turns minimum image off. The control shows that wrapping matters; the comparator's sensitivity is covered by the FR-3 controls.
- FR-6: The release helpers expose the dielectric estimator for Tier 4 style replica arrays.
  `compute_water_static_dielectric(replicas_pos_A, spec, *, box_L, build_ids, temperature_k)` in `_release_observables_helpers.py` takes charges and water indices from `spec.bundle_f64`, refuses `spec.electrostatics != "pme"`, requires `3 * spec.n_waters == spec.n_real_atoms == positions.shape[-2]`, pools replicas that share a build id, and passes `prolix.constants.COULOMB_CONSTANT` to the core. `box_L` is a cubic edge given as a scalar, `(B,)` or `(B, T)`.
- FR-7: The protein comparison reports autocorrelation-aware numbers next to its old keys.
  For each observable X in `{ca_rmsd, rg, lig_rmsd}` (ligand only when present), `compare_protein_ensembles` adds `X_g`, `X_n_eff_a`, `X_n_eff_b` and `X_ks_stat_decorrelated`. `X_g` is the larger of the pooled-over-replicas `g` of ensemble a and of ensemble b, and the KS statistic uses every `ceil(X_g)`-th frame within each replica. It reshapes the pooled arrays to `(n_replicas, n_frames_per_replica)` first. No p-value is added and no existing key changes.
- FR-8: The statistics core imports and runs without JAX, OpenMM or pymbar.

## Acceptance

All commands run on titanix, Engaging or CI, not on the local machine.

- [FR-1] `uv run pytest tests/validation/test_md_statistics.py -k inefficiency -q`
- [FR-3] `uv run pytest tests/validation/test_md_statistics.py -k equivalence -q`
- [FR-4] `uv run pytest tests/validation/test_md_statistics.py -k dielectric -q`
- [FR-5] `uv run pytest tests/validation/test_md_statistics.py -k c8 -q`
- [FR-6] `uv run pytest tests/validation/test_tier_c_helpers.py -k static_dielectric -q`
- [FR-7] `uv run pytest tests/validation/test_tier_c_helpers.py -k protein_comparison -q`
- [FR-8] `uv run pytest tests/validation/test_md_statistics.py -k pure -q`

### Synthetic controls have known answers

All use fixed seeds and `numpy.random.default_rng`. Every Monte Carlo row runs 1000 experiments. Tolerances are analytic or come from unrecorded probes (A8), so they are unverified until the tests run.

The dipole rows use `T = 300 K`, `kT = 0.0019872041 * 300`, `C = 332.06371329919216`, `V = 27000 Å³`, `eps_ref = 90`, tau 7 ps and frame 0.5 ps. Each component of `M` is an OU series with variance `sigma^2 = (eps_ref - 1) * V * kT / (4*pi*C)` (about 343 e²Å²). The test engine at eps ratio `r` uses `sigma^2 * (r * eps_ref - 1) / (eps_ref - 1)`.

| Control (test name contains) | Input | Required result |
|---|---|---|
| inefficiency, white noise | T = 20000 | `1.0 <= g <= 1.15` |
| inefficiency, AR(1) | phi = 0.9, T = 100000, true g = 19 | `g` within 20% of 19 |
| inefficiency, pooled | 8 AR(1) builds, phi 0.9, different means, different lengths of at least 5000 totalling about 100000 | pooled `g` within 20% of 19 |
| equivalence, exact | `_compare_sums`, mean estimator, `difference`, K = 6, equal n per build, reference build means all 0, test build means 1..6 | estimate 3.5; `se` 0.763763; ci90 (1.960981, 5.039019); ci95 (1.536685, 5.463315); margin 6 `equivalent`, 3 `inconclusive`, 1 `different`. rel 1e-6 against these values and 1e-12 against the SciPy paired t |
| equivalence, negative shift | the same with test means -1..-6, margin 1 | `different` |
| equivalence, build unit | K = 8, `difference` through `compare_means`; series `u_bk` + AR(1) (phi 0.9, unit marginal variance, T = 2000), `u_bk ~ N(0, 0.3^2)` independent per engine and build; truth 0 | 90% interval covers 86% to 94%; a reference interval the test builds from within-series variance `* g / T` alone covers below 65% (analytic about 39%) |
| equivalence, coverage | K = 8 builds, OU dipoles, ratio 1.0, 2800 frames per build | 90% interval covers the truth in 86% to 94%, no experiment `descriptive_only` |
| equivalence, at the upper margin (negative) | eps ratio 1.10, margin 0.10, 2800 frames per build | fraction `equivalent` at most 0.08, no experiment `descriptive_only` |
| equivalence, at the lower margin (negative) | eps ratio 1/1.10, margin 0.10, 2800 frames per build | fraction `equivalent` at most 0.08, no experiment `descriptive_only` |
| equivalence, power (positive) | ratio 1.0, margin 0.10, 2800 frames per build | fraction `equivalent` at least 0.70, no experiment `descriptive_only` |
| equivalence, spike-in high | ratio 1.30, margin 0.10, 2800 frames per build | fraction `different` at least 0.95, no experiment `descriptive_only` |
| equivalence, spike-in low | ratio 1/1.30, margin 0.10, 2800 frames per build | fraction `different` at least 0.95, no experiment `descriptive_only` |
| equivalence, one build | K = 1 with three seeds | `descriptive_only` |
| equivalence, short run | 8 AR(1) builds of 100 frames (phi 0.9) end to end through `compare_means` | `descriptive_only` |
| equivalence, non-finite | one NaN injected into each entry point's input | `ValueError` |
| dielectric, hand-computed | `C = 1`, `kT = 1`; build 1 `M = [(1,0,0), (3,0,0)]`, `V = 10`; build 2 `M = [(-1,2,0), (-1,4,0)]`, `V = 20` | pooled eps `= 1 + 22*pi/45` (2.535890), rel 1e-12 |
| dielectric, unequal volume | identical dipoles, `volume_test = 2 * volume_ref` | each engine's `eps - 1` scales as `1 / V` |
| dielectric, exact | rigid waters straddling faces, wrapped atom by atom, float64 | `max abs(M_rejoined - M_unwrapped) <= 1e-8 e·Å` |
| dielectric, not pure water | one extra atom | `ValueError` |
| dielectric, closed form | 895 randomly oriented rigid TIP3P waters, 30 Å cube, 300 K, 1000 frames | eps within 10% of `1 + 4*pi*C*N*mu^2 / (3*V*kT)` (about 19.5) |
| c8 (negative) | the same waters, once atom-wrapped and once molecule-whole, against the whole-molecule reference in 8 builds | corrupted over reference eps at least 5; verdict `different`; `controls_held` true |
| c8, one build | the same corruption with K = 1 | `controls_held` false |

## Assumptions

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | Prolix Tier 4 frames are wrapped atom by atom, which splits waters across box faces | yes | verified | read: scripts/validation/validate_release_physics_and_observables.py:2912 |
| A2 | Every Tier 4 replica in both engines starts from one structure, so the current B = 8 is one build | yes | verified | read: scripts/validation/validate_release_physics_and_observables.py:2010; read: scripts/validation/validate_release_physics_and_observables.py:2826 |
| A3 | The current comparison feeds all pooled correlated frames to a two-sample KS test | yes | verified | read: scripts/validation/_release_observables_helpers.py:1921-1922; read: scripts/validation/_release_observables_helpers.py:1968 |
| A4 | Prolix PME drops the k = 0 term on both the standard and Pallas paths, which is the conducting boundary condition | yes | verified | read: src/prolix/physics/pme.py:595; read: src/prolix/physics/pme.py:802-810 |
| A12 | The OpenMM PME reference also uses the conducting boundary condition | yes | unverified | deferred: run `uv run pytest tests/physics/test_openmm_explicit_anchor.py -m slow` on the cluster and record it before the campaign; its two-charge case at lines 152-192 would fail on a boundary mismatch |
| A5 | OpenMM charges reach the bundle in elementary charge units | yes | verified | read: src/prolix/openmm/converter.py:1742 |
| A6 | Converter water indices are ordered oxygen, hydrogen, hydrogen | yes | verified | read: src/prolix/openmm/converter.py:1073-1074 |
| A7 | pymbar can switch JAX to 64-bit mode on first use, so the core does not use it | no | unverified | read: scripts/data_prep/fetch_dhfr_benchmark.py:16-22 |
| A8 | With 8 builds a t interval over builds has near-nominal coverage (probe 0.89 to 0.90 for the corrected bootstrap) and about 5% false equivalence at the margin, while the percentile bootstrap has about 9% | yes | unverified | deferred: unrecorded NumPy probe of the bootstrap, not of the jackknife; spike S1 is not recorded; re-checked by the equivalence tests in Task 1 |
| A9 | Wrapped-atom dipoles inflate eps far beyond the 20% threshold (random-orientation probe: 1349 against 19) | yes | unverified | deferred: unrecorded NumPy probe; spike S2 is not recorded; re-checked by the c8 test in Task 2 |
| A10 | TIP3P dipole relaxation under this thermostat is about 7 ps | yes | unverified | deferred: needs trajectories; sets the sampling plan and the control-test series (tau, frame counts); the campaign pilot measures g |
| A11 | Frames from `enforcePeriodicBox=True` and atom-wrapped Prolix frames both give the same dipole after minimum image, because O-H is far below half the box | no | unverified | deferred: checked by the exact dielectric test (wrapped then rejoined) in Task 2 |
| A13 | Builds taken after 200 ps equilibrations of one packed box are independent | yes | unverified | deferred: needs trajectories; the campaign pilot checks between-build spread |
| A14 | 1.4 ns per build gives a usable per-build eps | yes | unverified | deferred: needs trajectories; the campaign pilot reports per-build values |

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
| `g` is biased low on short series (each about its own mean); pooling reduces variance, not this bias, and does not see builds stuck at different means | Runs under `20 * g` are `descriptive_only`; `per_build_g`, `between_build_sd` and `within_build_se` are reported |
| A caller picks the margin after seeing numbers | `margin` has no default and the campaign sidecar must register it before the run |
| Positions of 8 builds exhaust memory | `water_box_dipoles` processes frames in fixed-size chunks; callers may reduce each build to sums and drop positions |
| Pooled agreement is read as converged equilibrium | Results describe what the protocol sampled; reports say so |

## Design decisions

- **D1. Agreement means an equivalence test with a registered margin.** The 90% interval must lie inside the margin, which is a two one-sided test at 5% per side. A non-significant KS test or "within 2 sigma of OpenMM A against B" passes more easily the noisier the run is. OpenMM A against B and Prolix A against B (same builds, new seeds) go through the same function as controls and never set a margin. A control with verdict `different` makes the cross-engine verdict for that observable uninterpretable; an `inconclusive` or `descriptive_only` control is reported and does not change it. Run length and build count are registered and there is no extension after a verdict; a repeat uses all-new builds and both runs are reported. Requiring every registered observable to pass needs no multiplicity correction for false equivalence, but joint power falls: five independent observables at 0.8 power each pass together about 33% of the time, and this is reported.
- **D2. The independent unit is the build.** A build is one starting configuration, used by both engines; each engine draws its own velocity and noise seeds. Each engine discards its own equilibration from the shared start before recording; the length is registered in the sidecar (at least `5 * g` frames by the pilot `g`) and never chosen after seeing results. Extra seeds within a build are pooled and add precision, not degrees of freedom. This overrides the parent's "B = 8 independent seeds".
- **D3. Eight builds are planned, six are the floor.** Six leaves 5 degrees of freedom; fewer makes the t quantile too wide to be useful.
- **D4. The build is the resampling unit, and `se` is its jackknife.** The percentile bootstrap under-covered with 8 builds (A8). The jackknife is deterministic; for a mean with equal frames per build it equals a paired t interval over builds, which is allowed because builds, not seeds, are the units. A registered build bootstrap was rejected (owner, OQ6): it adds Monte Carlo noise and a seed that can flip a borderline verdict. Pairing is used because both engines share each build's start, so a shared build effect cancels; with no correlation the cost is `t(.95, 7) = 1.895` against `t(.95, 14) = 1.761`. A sign-flip permutation test is not used for the verdict: it tests a zero-difference null, not equivalence, and pooled eps has no additive per-build contrast. The build-level variance floor is reported as `between_build_sd` next to `within_build_se`. This departs from the block-bootstrap wording of parent line 80 ("95% block-bootstrap CIs") and of the review-page and md-analysis rules; those texts are not yet amended, and changing the global rules is an owner action.
- **D5. All frames are used for estimates.** For eps_0 and scalar means this replaces parent §3.3 item 1. The parent's protein KS gate `D <= 0.12` is unchanged and is read from the thinned statistic (FR-7).
- **D6. eps_0 assumes conducting boundaries, with volume given per engine and build.** `<M>` is the pooled mean of the same engine over the same set of builds as the rest of the estimate. The margin applies to eps; for water `(eps - 1) / eps` is near 0.99, so margins on eps and eps - 1 barely differ.
- **D7. The core is a new NumPy and SciPy module under `scripts/validation/`.** `_release_observables_helpers.py` imports JAX, OpenMM and prolix at module level, and importing `prolix.constants` runs `prolix/__init__`. The core therefore takes `coulomb_constant` and `kT` as arguments, and the helper wrapper supplies them.

## Open Design Questions

| ID | Question | Alternatives | Status | Decision |
|----|----------|--------------|--------|----------|
| OQ1 | What margin on eps_0 counts as agreement? A 10% margin means a ratio in [1/1.1, 1.1] | 5% (about 43 ns per engine); 10% (about 11 ns); 15% (about 5.2 ns); 20% (about 3 ns, too loose to catch much) | Resolved | 10%, with a 15% fallback ([1/1.15, 1.15]) that may be chosen only before production, from a reference-only pilot (its g, variance or the budget, never the observed engine difference), and never after an inconclusive result (D-02, `.praxia/docs/decisions/2026-12-22_tier-c-gates-decisions.md`, which holds the reasoning and its limits). The ns figures are analytic (D-02) |
| OQ2 | How much sampling, at a fixed registered length with no extension? Unrecorded bootstrap-era probes (assuming A10, no build variance, no discard, no frame floor) gave 38% power at 5.6 ns per engine and 81% at 11.2 ns; re-derive for the jackknife, discard and joint power across observables | 8 builds x 1.4 ns per engine after a pilot measures g; keep 5 ns; 16 builds x 0.7 ns | Resolved | 8 builds x 1.4 ns per engine, after the pilot |
| OQ3 | How are builds equilibrated, and in which ensemble? Parent line 83 makes TIP3P NPT at 1 bar and the current Prolix Tier 4 stepper shows no barostat | Equilibration in Prolix (chosen); separate OpenMM equilibrations; independently packed boxes; one shared start (stays descriptive only) | Resolved | In Prolix (D-03): a minimise/NVT/NPT driver on ProlixSimulation, each build keeping its own box (D-06, backlog 7386). The campaign stays blocked until a pre-registered TIP3P density run agrees with OpenMM; Tasks 1-3 are not blocked |
| OQ4 | Which margins apply to other observables, given that joint power falls with each one added? | Register per observable in the campaign sidecar, reusing the parent's density 0.005 g/cm³; derive from a pilot; leave them descriptive | Resolved | Registered per campaign |
| OQ5 | Does the owner accept these parent amendments? (a) D1 and D5 replace the KS and "within 2 sigma" gates for eps_0 and scalar means; (b) parent line 153 reads "controls_held = true when the corruption is caught", with "at least 20% dipole corruption" read as eps at least 1.2 times; (c) protein KS `D <= 0.12` is kept on the thinned statistic | Accept all three; keep the old and new gates side by side | Resolved | Replace: all three accepted. The parent file is not yet edited |
| OQ6 | Which method computes `se` (FR-3)? | J, paired delete-one-build jackknife; B, registered build bootstrap with seed | Resolved | J. B rejected (D4). Parent line 80 wording is to be amended to jackknife intervals |

**Sizing note (D-02).** Total ns per engine = 11.2 x (g_pilot / 7 ps), where g_pilot is the statistical inefficiency of `|M|^2` in ps: run `pooled_statistical_inefficiency` on `|M|^2` and multiply by the frame interval (FR-1 returns frames). Do not use the `g` that FR-4 reports: it is the maximum over `Mx`, `My`, `Mz` and `|M|^2`, and for an exponential correlation a single component has `g = 2 tau` against `g = tau` for `|M|^2`, so it can double the run length. The `20 * g` floor of FR-3 still uses the reported maximum.

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Calling the estimators from Tier 4 and persisting per-frame dipoles with a sha256 and completion stamp per build | the Tier C campaign spec is written |
| Curve observables (g_OO, PMF) under the same verdicts | a margin for a curve distance is registered |
| Solute, ion, triclinic or NPT-specific dielectric handling | such a system is added to Tier C (per-frame volume already works) |
| Moving the core into `src/prolix` | a second consumer outside `scripts/` needs it |
| Equilibration inside Prolix, which the Tier C campaign needs (OQ3, backlog 7386) | tracked in backlog 7386; the campaign opens when its TIP3P density run agrees with OpenMM (D-06) |

## Fixer Tasks

### Task 1: Statistics core, equivalence test and eps from dipoles (FR-1, FR-3, FR-4, FR-8)

**Files**: `scripts/validation/_md_statistics.py`, `tests/validation/test_md_statistics.py`
**Gate**: `uv run pytest tests/validation/test_md_statistics.py -q`
**Scope estimate**: ~350

Order is Task 1, then Task 2, then Task 3.

1. Add `statistical_inefficiency` and `pooled_statistical_inefficiency` (FR-1), importing only NumPy and SciPy.
2. Add the frozen dataclass `EquivalenceResult` with fields `verdict, estimate, ci90, ci95, se, ref_value, test_value, per_build_ref, per_build_test, n_builds, g, per_build_g, between_build_sd, within_build_se, min_provable_margin, mde_difference, reasons`.
3. Add `MIN_BUILDS`, `MIN_FRAMES_PER_G`, the private `_compare_sums` with the jackknife of FR-3, and `compare_means` (FR-3).
4. Add `dipole_sums(M, volume) -> (6,)` holding `(n, Mx, My, Mz, |M|^2, sum V)`, `dielectric_from_sums(sums, *, kT, coulomb_constant)`, both broadcasting over leading axes, and `compare_dielectric` (FR-4).
5. Write the inefficiency, equivalence, hand-computed and unequal-volume dielectric, and pure tests. Generate OU series with `scipy.signal.lfilter`. The purity test imports the module in a subprocess and asserts `jax`, `openmm` and `pymbar` are absent from `sys.modules`.

### Task 2: Whole-water dipoles and C-8 control (FR-4, FR-5)

**Files**: `scripts/validation/_md_statistics.py`, `scripts/validation/_md_statistics_controls.py`, `tests/validation/test_md_statistics.py`
**Gate**: `uv run pytest tests/validation/test_md_statistics.py -k "dielectric or c8" -q`
**Scope estimate**: ~180

1. Add `water_box_dipoles(positions, charges, water_indices, box, *, chunk_frames=256) -> (T, 3)` with the checks in FR-4.
2. In the controls module add `run_c8_control` (FR-5), returning `corrupted_over_ref`, `verdict` and `controls_held`.
3. Write the exact, not-pure-water, closed-form and c8 tests. The exact test also asserts that the uncorrected sum on wrapped atoms differs from the whole-molecule `M`.

### Task 3: Helper wiring (FR-6, FR-7)

**Files**: `scripts/validation/_release_observables_helpers.py`, `tests/validation/test_tier_c_helpers.py`
**Gate**: `uv run pytest tests/validation/test_tier_c_helpers.py -q`
**Scope estimate**: ~120

Depends on Tasks 1 and 2.

1. Add `compute_water_static_dielectric` (FR-6). It returns `eps`, `per_build_eps`, `n_builds`, `n_eff`, `g`, `mean_m_sq_ratio` and `descriptive_only`, and accepts positions `(B, T, N, 3)` in Å. Slice water indices to `spec.n_waters` and charges to `spec.n_real_atoms`, after the FR-6 atom-count check.
2. Extend `compare_protein_ensembles` (FR-7); leave existing keys untouched, except that the two Pearson r keys and the H-bond MAE are None with a reason when undefined, instead of 1.0 or 0.0 (D-07).
3. Test the wrapper with a stub `spec` built from `types.SimpleNamespace` (including one extra atom), and the comparison with synthetic AR(1) pooled arrays. Use `pytest.importorskip("openmm")`.

## Diagram

```mermaid
flowchart LR
  P[Positions per build and engine] --> D[Whole water dipoles, FR-4]
  D --> S[Sums per build, FR-4]
  A[Scalar series per build] --> G[Autocorrelation length, FR-1]
  G --> S
  S --> E[Paired build comparison, FR-3]
  E --> V[Verdict against registered margin, FR-3]
  P --> C[Wrapped atom control, FR-5]
  C --> E
  D --> H[Release helpers, FR-6 and FR-7]
```

## Revision log

- r0: Initial draft.
- r1: Applied challenge dsp_1167240f8b252ae4 per adjudication of defence dsp_38a9afe4d34a8255: lower-limit, build-unit and exact controls; FR-2 removed; self-computing public entry points; pure-water, non-finite and per-engine volume checks; stopping and control rules; jackknife against bootstrap opened as OQ6.
- r2: Recorded owner answers. OQ6 jackknife (bootstrap rejected); OQ2 8 x 1.4 ns after pilot; OQ4 registered per campaign; OQ5 all amendments accepted; OQ3 equilibration to run in Prolix, design open, campaign blocked; OQ1 open pending research.
- r3: OQ1 resolved (10%, 15% fallback; D-02); sizing note on g of |M|^2 added. Decision records D-02 to D-05.
- r4: OQ3 resolved (D-03, D-06): driver on ProlixSimulation, each build keeps its box; campaign still blocked on density validation (backlog 7386).
