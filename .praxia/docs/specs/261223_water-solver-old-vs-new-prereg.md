---
title: Pre-registered comparison of the Horn and reference-SHAKE water constraints on GPU kernels and DHFR
description: Decides, on numbers registered before any run, whether water_position_solver "reference_shake" should replace "horn" as the default (D-11, debt 4071).
status: draft
task_id: 261222_trustworthy_gates
date: '261223'
sources: '.praxia/docs/decisions/2026-12-22_tier-c-gates-decisions.md (D-11); .praxia/docs/research/261222_water-constraint-4071-result.md; .praxia/docs/research/261222_nve-4071-drift-scout.md; scripts/benchmarks/bench_water_constraint_4071.py and .bth.toml on branch run/4071-water; scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py; scripts/explore/nve_bisect_4071_arms_de.py'
---

# Spec: Horn against reference SHAKE, pre-registered

## Goal

Give the owner the numbers needed to keep or change the default water position solver. The comparison runs the compiled GPU Pallas kernels, ending on DHFR, and reports energy drift, constraint accuracy, temperature and speed with pass, fail and inconclusive rules fixed before the first run.

## Non-goals

- Changing the default. The owner does that after reading the result (D-11).
- Explaining any DHFR drift that remains after the solver is swapped.
- Triclinic boxes, implicit solvent, Brownian dynamics (rejected for `reference_shake`), NPT and barostats, multi-replica batch scaling.
- Paths that never receive the option and stay on Horn (`applyConstraints` snaps, CSVR-NPT re-projection, `step_system`, `prolix.simulate`, `api.export_run`), listed at `src/prolix/openmm/config.py:77-82`.
- Testing the Horn fit against OpenMM. No OpenMM run is part of this spec.

## Functional requirements

- FR-1: The comparison is registered before it runs.
  A script `scripts/benchmarks/bench_water_solver_old_vs_new.py`, its `.bth.toml` with the outcomes in FR-9, and a bathos campaign are committed before the first GPU run. The script has `--self-test` (numpy only, no JAX) that drives the decision rule with synthetic cells for every outcome, and `--smoke`.
- FR-2: A compile gate runs every compiled precision path once on the GPU before any trajectory.
  Stage S0 calls the pre-force and post-force kernels with `interpret=False`, both solvers, for the four paths in the table below, and runs the named tests below from `tests/physics/test_water_position_solver.py` on the GPU. A `reference_shake` compile or launch failure (including `CUDA_ERROR_ILLEGAL_ADDRESS`) on a path where Horn succeeds makes the run `unsafe`.

  | Path | Settings | What it exercises |
  |---|---|---|
  | `hybrid` | `precision="mixed"`, `PROLIX_BAOAB_F64_INTERNAL` unset, accumulator `auto` | what `mixed` runs on GPU by default (float64 accumulators, float32 constraint internals) |
  | `f64int` | `precision="mixed"`, `PROLIX_BAOAB_F64_INTERNAL=1` | float64 internals |
  | `fltflt` | `precision="mixed"`, `accumulator_mode="fltflt"` | `_settle_water_fltflt_vec3` |
  | `single` | `precision="single"` | float32 state; the default of `ProlixOpenMMConfig` and `KnobSurface` |

  Every pre-force and post-force call, in S0 and in the harness, passes `f64_accumulators=True` for `hybrid` and `f64int`, `accumulator_mode="fltflt"` for `fltflt`, and `f64_accumulators=False` with float32 state for `single`; the kernel default is False (`settle.py:7083`). `PROLIX_BAOAB_ACCUMULATOR` must be unset, and `PROLIX_BAOAB_F64_INTERNAL` is set only for `f64int`; the script fails otherwise. For each cell it stamps and asserts the result of `_resolve_baoab_accumulator_mode` and the `use_f32_math` / `use_hybrid_f32_math` values recomputed from `settle.py:7161-7173` (they are locals): `hybrid` (f64 accumulators, false, true), `f64int` (f64, false, false), `single` (neither accumulator, false, false), `fltflt` (fltflt accumulator).
  A unit that exceeds its timeout is incomplete, not a compile or launch failure, and never sets `shake_broken` or `unsafe`. `fltflt` units get a compile allowance of 60 min.
  The named tests are the kernel and reference tests: `test_settle_positions_option_matches_reference_and_old_bond_directions`, `test_face_straddling_waters_match_unwrapped`, `test_vec3_precision_modes`, `test_kernel_matches_helper_composition_at_gamma_zero`, `test_fltflt_kernel_path_receives_option`, `test_stated_convergence_bound`, `test_unconverged_water_is_non_finite_not_silently_wrong`, `test_degenerate_reference_is_reported`, `test_every_kernel_call_site_passes_the_option`, `test_every_compiled_runner_key_includes_the_solver` and `test_compiled_kernel_call_sites_honour_option`. The rest of the file is not a gate: its public-API tests bound Horn-to-Horn scatter at 1e-7 without `deterministic_forces` (lines 533-548), and one test exceeded the 900 s per-test timeout on CPU (job 34285961). They run with `--timeout=3600`, and `--smoke` runs them once before registration.

- FR-3: The comparison runs in stages, each with its own arms.
  Arms are `H` (horn), `S` (reference_shake) and `N` (S with deliberate damping). `precision="double"` is not a separate cell, because float64 state on GPU takes one of the paths above.

  | Stage | System | Paths | gamma (ps^-1) | dt (fs) | Arms | Seeds | Length per seed | Gates the verdict |
  |---|---|---|---|---|---|---|---|---|
  | S1 | 32 rigid TIP3P, open boundary, the energy function of `bench_water_constraint_4071.py`, compiled kernels | all four | 0 | 0.5, 1, 2 | H, S; N at 1 fs on `f64int` and `hybrid` | 16 | 200 ps | constraints and safety only |
  | S1p | same system, pure-JAX `settle_langevin` (CPU) | pure-JAX f64 | (gamma, dt) = (0, 0.5) and (10, 1) | paired with gamma | H, S | 16 | 50 ps | constraints and safety only |
  | S2 | 512 TIP3P, orthorhombic, PME, neighbor rebuilds | `hybrid`, `f64int` | 0 | 1, 2 | H, S | 8 | 100 ps | constraints and safety only |
  | S3a | DHFR 23,558 atoms, PME | `hybrid` | 0 | 1, 2 | H, S, N | n from FR-5 | 100 ps | yes, primary |
  | S3b | DHFR | `hybrid`, `f64int` | 0 | 0.5 (`hybrid`); 1 (`f64int`) | H, S | 4 | 100 ps | no, descriptive |
  | S3c | DHFR | `hybrid` | 1 and 10 | 2 | H, S | 8 | 20 ps discarded + 100 ps | temperature at gamma = 1; gamma = 10 descriptive |
  | S3d | DHFR | `single` | 0 | 2 | H, S | 4 | 100 ps | safety only (finite and constraints) |
  | S4 | DHFR through `EnsemblePlan.run`, inference mode | `hybrid` | 1 | 2 | H, S | 1 | 10 ps per timed run, 10 steps routing | routing and speed |

  The pure-JAX dt values follow the unconstrained-solute rigid-water bounds in `AGENTS.md`. The DHFR runs use HBonds constraints plus rigid water, where 2 fs is the documented standard.
  DHFR uses the `9a_ewald_60` operating point (`bench_lever4_ensemble_nve_and_mps.py:48-54,386-402`): method `pme`, cutoff 9 A, grid 60x60x60, PME order 4, no dispersion correction. S2 is 512 waters placed on a cubic lattice with seeded random orientations in a 24.83 A cubic box, same method, cutoff and order, grid 32x32x32. Both use the default 2.0 A neighbor skin and the harness loop of FR-4; the effective values are stamped.
- FR-4: The harness passes the solver to the kernel itself.
  The existing harnesses call `_pallas_baoab_pre_force_batch` without `water_position_solver` (`bench_lever4_ensemble_nve_and_mps.py:771-799`, `nve_bisect_4071_arms_de.py:266`), so setting only the knob surface would run Horn in both arms. The new harness passes the keyword on every kernel call and also sets `ConstraintControls(water_position_solver=...)`. One builder makes the chunk function of every compiled stage. It takes the solver for the unfused first-step site and for the fused inner site as two separate arguments, both equal to the arm's solver in every trajectory. The chunk function takes the number of steps and a `force_scale` as runtime values (`force_scale` multiplies the evaluated forces; 1 in trajectories, 0 in every control), so controls run the same compiled function. `--self-test` applies the AST guard of `tests/physics/test_water_position_solver.py:410-435` to this script: every `_pallas_baoab_pre_force_batch` call passes `water_position_solver` as a non-constant expression.
  The loop is the harness's own, modelled on the Morton runner's fused pattern (`ensemble_plan.py:2626-2684`): chunks of one 100 fs sample interval (200, 100 and 50 steps at 0.5, 1 and 2 fs), an unfused first step, fused inner steps and the post kernel at chunk end. After every pre-force call and before the force evaluation it applies the half-skin check and rebuilds if needed, carrying the current tile pairs and their inverse permutation into the next kernel call. `nl_update_every=20` is passed only to the `EnsemblePlan` runner builder. Arm `N` scales the momenta returned by each pre-force call, once per step.
  One descriptive `hybrid` DHFR cell at 1 fs, 4 seeds, arms `H` and `S`, uses `fuse_prev_post=False` with a post call every step, to relate to the older baseline. The harness fails unless DHFR has N = 23558, W = 7023 and 1221 solute constraints, and computes N_dof from them. It runs with `interpret=False`, `cmm_frequency=0`, `PROLIX_FFI_NONBONDED` and `PROLIX_FFI_SPME` unset, and fails if `jax.default_backend()` is not `gpu`. It checks positions and energies are finite at every sample (direct kernel calls skip `check_water_positions_finite`), and fails if the tile-pair count reaches `max_pairs`. The `fltflt` path passes `positions_lo` and `momentum_lo` with `return_lo_accumulators=True`, but no lo-word carry is exercised: with float64 state the kernel returns hi+lo recombined and ignores the lo words passed in (`settle.py:4155-4179`).
- FR-5: Independent units are seeds, paired between solvers, with the DHFR seed count set by a Horn-only pilot.
  A seed is one velocity draw plus its own 20 ps equilibration (gamma = 1 ps^-1, 300 K, 1 fs, Horn) from the fixture structure, then removal of centre-of-mass momentum. The resulting positions and momenta are hashed and used unchanged by every arm and dt. All DHFR results are conditional on that single built structure; they do not cover build-to-build variation. The pilot runs 4 Horn seeds of 100 ps at 1 and 2 fs, on seed ids never used again. With `s` the larger of the two sample SDs of per-seed drift, `n` is the smallest integer in [8, 24] with `t(0.975, n-1) * sqrt(2) * s / sqrt(n) <= delta/2`, else 24 and the result is flagged `underpowered_by_pilot`. `sqrt(2) * s` assumes pairing removes no variance, because trajectories decorrelate quickly. The droplet uses 16 seeds to match run `2703b563`; the periodic box uses 8 because it gates only safety.
- FR-6: Every cell proves which solver ran, and the check is shown to catch a wrong setting.
  Before a cell's trajectories, the cell's own chunk function (same builder and jit as its trajectories) is run from a shared stressed state with zero initial force and `force_scale = 0` (water rotation about 0.3 rad per half drift, per-atom non-rigid displacement standard deviation 0.02 A, inside the solver's stated 0.5 rad / 0.05 A range). Let `tol` be the path's bond tolerance in FR-8. `active_S`, `active_H` and the mis-route control use a chunk of length 1 and compare positions. `active_S` passes when the compiled `S` output is within `tol` of an independent float64 reference and differs from the float64 Horn reference by at least `10 * tol`; `active_H` is the mirror check. The mis-route control labels the cell `S` but gives both sites "horn", the keyword's default; the run is valid only if `active_S` fails there. A loop check uses a chunk of length 2 with `force_scale = 0` and its own gentler state (rotation 0.15 rad per half drift, no added displacement), so the second step stays well inside the solver's range: all outputs must be finite and the `S` positions must differ from those with only the inner site set to "horn", and from those with only the first site set to "horn", each by more than max(`tol`, 10 x the difference between two identical `H` runs). A failed loop check is an `active_S` failure. In periodic cells the mis-route run repeats the Horn run, so it cannot be judged against the compiled Horn output; there it trips when it differs from the float64 SHAKE reference by more than `tol`. Control runs count only toward `controls_ok` or `secondary_ok`, never toward `shake_broken`.
  For S1 the reference is `make_step("D")` (SHAKE, 8 iterations) and `make_step("A")` (Horn) from `bench_water_constraint_4071.py`, positions only. It runs in its own process, because `_build_engine` sets `PROLIX_BAOAB_F64_INTERNAL=1` and `JAX_PLATFORMS=cpu`. For S2 and S3, which are periodic, the reference is the same kernel in `interpret=True` float64, and the Horn difference is taken between the two compiled outputs. S1p and S4 use the routing checks in FR-9 and FR-10. The second negative control is arm `N`: after each step, momenta are multiplied by `exp(-g*dt)` with `g = delta / (kB*T)` per ns, so the expected extra drift is `-delta`. It passes when the 95% interval of `drift_N - drift_S` is below 0 and its mean is between 0.5 and 1.5 times the expectation. At S1, arm `N` uses `delta = 0.001`; at S3a, `delta = 0.005`.
- FR-7: Drift is measured only at gamma = 0, and temperature only as a paired difference at gamma > 0.
  Drift is the least-squares slope of (total energy - initial total energy) / N_dof against time, one value per seed, in kcal/(mol*ns*dof), with energies sampled every 100 fs and the first 5 ps discarded. N_dof is `6*n_waters` for the restrained droplet, `3N - 3W - 3` for the water box and `3*23558 - 3*7023 - 1221 - 3 = 48381` for DHFR. Intervals are two-sided 95% Student t over seeds. At gamma > 0 the script records per-seed mean total, water translational, water rotational and solute temperatures in K, and forms the paired difference of distances from the target, `|T_S - 300| - |T_H - 300|`, with a 90% interval, so that correcting a cold Horn run does not count as harm. This is a gross-failure check; at gamma > 0 it cannot resolve drift-scale differences (D4). `temp_ok` is true when the upper bound is below 1 K for both total and water rotational temperature; `temp_bad` is true when the lower bound is above 1 K for either.
  The script also reports, per arm and dt, the slope over the first and second halves of the fitted window, and sets `nonlinear_drift` when their means differ by more than delta. It gates nothing and is quoted with the verdict.
- FR-8: Constraint accuracy is checked on absolute coordinates at every sample, with a tolerance per precision.
  The maximum water bond-length error (minimum image) must be at most 1e-6 A on `hybrid`, `f64int`, `fltflt` and pure-JAX, and 5e-5 A on `single`, for both solvers. The maximum velocity residual leaves out the t = 0 sample, which is the equilibrated state and not the arm's output; the t = 0 bond, solute and energy values are kept. An `S` cell fails the water velocity check only if its maximum velocity residual along bonds exceeds both twice that of `H` in the same cell and the path floor: 1e-8 A per AKMA time unit on `f64int` and pure-JAX, 1e-6 on `hybrid` and `fltflt`, 1e-4 on `single` (about 1e-4 of a thermal hydrogen speed). On DHFR an `S` cell fails the solute check only if its maximum solute HBonds constraint error exceeds both twice that of `H` in the same cell and the path's bond tolerance above.
- FR-9: The verdict follows these definitions and outcomes, fixed before the run.
  All drifts are on DHFR `hybrid` at S3a, with `delta = 0.005` kcal/(mol*ns*dof) and both dt required. For seed `s`, `gain_s = |drift_H,s| - |drift_S,s|`. `gain_lo` and `gain_hi` bound the 95% interval of its mean; `shake_lo` and `shake_hi` bound that of `drift_S`.
  Three flags separate a broken harness, a broken option and a broken side stage.
  `controls_ok` covers `s0_tests_ok`, S3a, S3c and S4: every `H` cell finite and within tolerance, every `active_S` and `active_H` pass, every mis-route control tripped, the S3a damping control passed at both dt, the S4 routing check passed and all units complete. `s0_tests_ok` is true when the tests named in FR-2 pass on the GPU, with both parametrizations of `test_compiled_kernel_call_sites_honour_option` run, not skipped. `secondary_ok` is true when S1, S1p, S2 and S3d are complete, both solvers meet FR-8 there, every `active_S` and `active_H` check of FR-6 in S1, S2, S3b and S3d passes (including S1's independent reference), every mis-route control there trips, and the S1 damping controls pass. S1p, which is pure JAX, passes its routing check when `S` and `H` final positions differ by more than 1e-6 A. `underpowered_by_pilot` is reported with the verdict and gates nothing. `shake_broken` is true when, in any S0 compile cell or trajectory cell of any stage (not an FR-6 or FR-10 control run), `S` fails to compile, goes non-finite or misses FR-8 while `H` passes that same cell; it does not depend on `controls_ok`.
  `unsafe` is `shake_broken`, or `controls_ok` together with `temp_bad` or `gain_hi < -delta` at either dt.

  | Outcome | Condition (all require `smoke = false`) | Decision |
  |---|---|---|
  | `unsafe` | `unsafe` | Keep `horn`; fix or retire the option. |
  | `adopt_candidate` | `controls_ok`, `secondary_ok`, not `unsafe`, `temp_ok`, `gain_lo > delta` and `shake_lo >= -delta` and `shake_hi <= delta` at both dt, `speed_ratio_hi <= 1.05` | Recommend `reference_shake` as default for the tested scope (orthorhombic or open, single replica, NVE/NVT, `mixed` for drift); list multi-replica and ragged batching, triclinic, NPT, `single` drift and the Non-goals paths as untested. |
  | `improves_too_slow` | as `adopt_candidate` but `speed_ratio_hi > 1.05` | Owner trades accuracy against speed. |
  | `improves_floor_remains` | `controls_ok`, not `unsafe`, `temp_ok`, `gain_lo > delta` at both dt, and at one or both dt the `drift_S` interval lies wholly outside +/-delta | Report how much drift disappeared. Owner decides; open a task for the remainder. |
  | `equivalent` | `controls_ok`, not `unsafe`, `temp_ok`, the interval of `gain` inside +/-delta at both dt | Keep `horn`; the swap does not change DHFR drift. |
  | `inconclusive_or_invalid` (`is_residual = true`) | `TRUE` | No verdict, including an improvement whose residual interval straddles a band edge or a failed side stage. Read the flags, failed units and intervals. Any rerun needs a new registration. |

  Registered predictions, which gate nothing: S1 `f64int` at 1 fs gives `H` drift near -0.099 and `S` inside +/-0.001 (run `2703b563`), and DHFR `H` minus `S` at 1 fs is near `-0.099 * 42138/48381 = -0.087` if water drift simply adds by degrees of freedom. The result field `water_share_explained` reports observed over predicted. `H` and `S` on `hybrid` differ in internal precision as well as fit, so it supports no attribution to the Horn direction.
- FR-10: Speed is measured apart from the drift runs.
  S4 times `EnsemblePlan.run` in inference mode on DHFR at 2 fs on one GPU with `backend="pallas"` (pinned and stamped, also used by the drift harness; the script fails if an FFI force path is taken). After a discarded compile call it runs 5 ABBA blocks of 5,000-step runs with no energy sampling. Each block gives one ratio (mean `S` ms/step over mean `H` ms/step); `speed_ratio` is the mean over blocks and `speed_ratio_hi` the upper bound of its 95% t interval.
  The routing check through the public API is separate: 10 steps with `deterministic_forces=True`, same seed, run as `H`, `H` again and `S`. It passes when the maximum position difference of `S` from `H` exceeds ten times the `H` to `H` difference and exceeds 1e-6 A. `plan.water_position_solver` is stamped.
  The S4 timed runs count as trajectory cells: the final-position water bonds and finiteness of `H` feed `controls_ok`, and an `S` failure where `H` passes sets `shake_broken`; the routing runs are the FR-10 control runs.
- FR-11: A preempted run resumes without reusing stale or partial work.
  Each unit (equilibrated state, control, or one stage x path x gamma x dt x arm x seed, droplet seeds batched) runs in its own process with its own timeout, because `PROLIX_BAOAB_F64_INTERNAL` is read at trace time. It writes `<unit>.npz` then a stamp, both atomically. A unit is reused only if its input sha256 (config; every file under `src/prolix`; the harness and every repository script it imports; `uv.lock`; fixture; initial-state hash; jax and jaxlib versions; `PROLIX_*` except the path-only `PROLIX_ROOT`, `JAX_*` and `XLA_FLAGS`; GPU model) and artifact sha256 both match. The output lists `reused_units` with their source and `failed_units`. Resume never changes the outcomes. The unit directory is an explicit `--unit-dir` argument with no default.
- FR-12: The output records enough provenance to tell what ran.
  It stamps git sha (not "unknown"), dirty flag, GPU model, jax version, `PROLIX_*` variables, backend, resolved precision flags, FFI flags, the solver read at each call site, pair-capacity headroom, seed count and the pilot SD.

## Acceptance

- [FR-1] `git log --format=%H -1 -- scripts/benchmarks/bench_water_solver_old_vs_new.bth.toml && uv run python scripts/benchmarks/bench_water_solver_old_vs_new.py --self-test`
- [FR-2] `bth run --tags water-solver-prereg --campaign-id <id> --output-paths outputs/water_solver/s0.json -- uv run python scripts/benchmarks/bench_water_solver_old_vs_new.py --stage s0 --out outputs/water_solver/s0.json --unit-dir <dir>`
- [FR-3] `jq -e '.planned_cells == .completed_cells' outputs/water_solver/result.json`
- [FR-4] `jq -e '.backend == "gpu" and .interpret == false and .tile_pairs_saturated == false' outputs/water_solver/result.json`
- [FR-5] `jq -e '.n_seeds_dhfr >= 8 and .n_seeds_dhfr <= 24 and .pilot_sd != null' outputs/water_solver/result.json`
- [FR-6] `jq -e '.active_checks_ok and .misroute_tripped and .damping_controls_ok' outputs/water_solver/result.json`
- [FR-7] `uv run python scripts/benchmarks/bench_water_solver_old_vs_new.py --self-test`
- [FR-8] `jq -e '.horn_constraints_ok and (.shake_broken != null)' outputs/water_solver/result.json`
- [FR-9] `bth run --tags water-solver-prereg --campaign-id <id> --output-paths outputs/water_solver/result.json -- uv run python scripts/benchmarks/bench_water_solver_old_vs_new.py --stage aggregate --out outputs/water_solver/result.json --unit-dir <dir>`
- [FR-10] `jq -e '.speed_ratio_hi > 0 and .routing_check_ok' outputs/water_solver/result.json`
- [FR-11] `uv run python scripts/benchmarks/bench_water_solver_old_vs_new.py --self-test`
- [FR-12] `jq -e '.git_sha != "unknown" and .gpu_model != null' outputs/water_solver/result.json`

## Assumptions

No code was run while writing this spec. Rows tagged `verified` were read in the code.

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | The option takes values "horn" and "reference_shake" with 5 fixed Newton iterations, and unconverged waters are set non-finite | yes | verified | read: src/prolix/physics/settle.py:406-447 |
| A2 | `EnsemblePlan` reads the solver from the knob surface and defaults to horn without one | yes | verified | read: src/prolix/api/ensemble_plan.py:1232-1236 |
| A3 | The Morton runner passes the solver to both fused and unfused pre-force calls | yes | verified | read: src/prolix/api/ensemble_plan.py:2626-2684 |
| A4 | The existing DHFR NVE harness does not pass the solver to the kernel | yes | verified | read: scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py:771-799 |
| A5 | Float32 constraint internals are selected on GPU float64 state unless `PROLIX_BAOAB_F64_INTERNAL=1` | yes | verified | read: src/prolix/physics/settle.py:7161-7173 |
| A6 | The DHFR fixture has 23,558 atoms, 7,023 waters and 1,221 solute HBonds constraints | yes | verified | read: scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py:1122 (constraints); deferred: atom and water counts came from counting residue names in data/pdb/dhfr_jac_benchmark.pdb; FR-4 makes the harness assert them |
| A7 | `reference_shake` compiles and runs on the GPU on all four paths, including per-thread stack limits | yes | unverified | deferred: needs a GPU allocation; FR-2 is the gate |
| A8 | The tests named in FR-2, including the GPU-only one, pass on GPU within 3600 s each | yes | unverified | deferred: running is outside this task; FR-2 runs the named tests first. Which test timed out in job 34285961 is not recorded here |
| A9 | The Horn drain on DHFR is about -0.08 to -0.12 kcal/(mol*ns*dof) | no | unverified | deferred: quoted from a docstring; outputs are not local |
| A10 | A 20 ps equilibration per seed gives states independent enough for seed to be the unit of drift variation | yes | unverified | deferred: needs GPU trajectories |
| A11 | DHFR seed-to-seed drift SD lets n <= 24 resolve delta/2 | yes | unverified | deferred: measured by the FR-5 pilot |
| A12 | The stressed and loop-check states separate Horn from SHAKE by the FR-6 margins on every path, including `single` | yes | unverified | deferred: needs a run; a failure makes the run invalid, not passing |
| A13 | The bond tolerances are attainable by Horn, and the velocity floors exceed rounding noise, on each path | yes | unverified | deferred: needs a run; `--smoke` must check it before registration is run in full |
| A14 | With float64 state the `fltflt` kernels ignore the lo words passed in and return hi+lo recombined, so the harness exercises no lo-word carry | no | verified | read: src/prolix/physics/settle.py:4155-4179 |
| A15 | The compiled kernels accept a 32-water open box with `interpret=False` | yes | unverified | deferred: the earlier parity check used `interpret=True` |
| A16 | DHFR GPU time is 0.4 to 1.2 ms/step | no | unverified | deferred: taken from two older benchmark reports on other harnesses |
| A17 | The default precision of `ProlixOpenMMConfig` and `KnobSurface` is `single` | yes | verified | read: src/prolix/openmm/config.py:88; read: src/prolix/knob_surface.py:158 |
| A18 | In the Morton runner `mixed` with accumulator `auto` gives float64 accumulators, not fltflt, when `PROLIX_BAOAB_ACCUMULATOR` is unset | yes | verified | read: src/prolix/api/ensemble_plan.py:1564-1566; read: src/prolix/physics/settle.py:3216-3237 |
| A19 | With no precision set, the Morton runner picks `mixed` for float64 bundles and `single` otherwise | no | verified | read: src/prolix/api/ensemble_plan.py:1557-1559 |

## Prior art

- `scripts/benchmarks/bench_water_constraint_4071.py` and `.bth.toml` (already in this worktree, no diff against `run/4071-water`): float64 CPU droplet, resume stamps, statistics, independent reference SHAKE.
- `scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py`: DHFR fixture builder, operating points and Morton NVE loop.
- `scripts/explore/nve_bisect_4071_arms_de.py`: the same loop with variable dt.
- `tests/physics/test_water_position_solver.py`: GPU kernel routing test at lines 471-495.

Queries:
- `grep -rn "water_position_solver|reference_shake" src/ tests/`
- `git ls-tree -r run/4071-water | grep -i -E "water|4071|nve|dhfr"`
- `grep -rn "34105036|34105048|33487383" .praxia/ docs/`

## Risks

| Risk | Mitigation |
|------|-----------|
| Both arms silently run Horn | FR-4 passes the keyword at each call; FR-6 runs the trajectory chunk function itself and proves the check trips |
| Float32 forces or solute RATTLE leave a drift floor that hides the water effect | The gain and the residual drift are judged separately (`improves_floor_remains`) |
| The pilot shows the SD is too large for n <= 24 | Flag `underpowered_by_pilot`; the honest result is inconclusive |
| A changed default also reaches paths this run does not test | The owner sees the list in Non-goals before changing anything (open question Q6) |
| Jobs 34105036 / 34105048 (dt scaling of the DHFR drain) finish and change the picture | Read them before registering; if found, record them in the sidecar. Thresholds do not change after a run starts |
| Preemption on long jobs | FR-11 per-unit stamps |

## Design decisions

- **D1. Primary endpoint.** DHFR on the `hybrid` path (`mixed` precision) at both 1 and 2 fs, because 2 fs is the usual step and 1 fs is where the drain was measured. Other cells gate only safety. The default precision is `single`, so `single` has its own DHFR safety cell (S3d); it is not the drift endpoint because float32 state adds its own drift.
- **D2. Improvement and smallness are separate.** A solver can remove most of the drift and still leave some from another source.
- **D3. Gain uses absolute drift.** A solver that turns cooling into equal heating has not improved.
- **D4. Drift only at gamma = 0.** A thermostat removes the drain: at 1 ps^-1 a 0.1 drain shifts temperature by roughly 0.05 K (estimate), so equal temperatures are no evidence that the solvers are equivalent.
- **D5. One GPU model for every paired arm.** The job pins the model and stamps it.
- **D6. Wall time estimate (not measured).** DHFR S3a with pilot and equilibration 1.5 to 5 h; S3b, S3c, S3d and S4 1 to 2 h; S1 and S2 1 to 3 h; the CPU cell S1p 1 to 3 h; compile overhead over hundreds of processes 2 to 4 h (a persistent compile cache reduces it); `fltflt` compiles can exceed 15 min each (`bench_lever4_ensemble_nve_and_mps.py:605`), adding 2 to 5 h if the cache does not help. Total about 7 to 22 h.

## Open Design Questions

These thresholds are judgement calls. The stated value applies unless the owner changes it before registration.

| ID | Question | Alternatives | Status | Decision |
|----|----------|--------------|--------|----------|
| Q1 | DHFR drift band and minimum gain `delta` | 0.005 (proposed, about 5% of the quoted drain); 0.001 as for float64 water; 0.01 | open | |
| Q2 | Largest acceptable slowdown | 5% (proposed); 2%; 10% | open | |
| Q3 | Temperature gross-failure margin | 1 K (proposed); 2 K | open | |
| Q4 | Which friction is "production" | 1 ps^-1 gates (proposed, `context.py:6629`); 10 ps^-1, the `EnsemblePlan.run` default | open | |
| Q5 | Require the improvement at both dt | both (proposed); 2 fs only | open | |
| Q6 | What "change the default" covers | `KnobSurface`, `ProlixOpenMMConfig` and function keyword defaults together (proposed); only the two config objects | open | |
| Q7 | Constraint tolerances per precision | bonds 1e-6 / 5e-5 A; velocity floors 1e-8 / 1e-6 / 1e-4 A per AKMA time unit (proposed, estimated from float32 rounding) | open | |
| Q8 | Which precision path is the DHFR drift endpoint | `mixed` hybrid (proposed, comparable with earlier drift work); `single`, the config default; both | open | |

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| Triclinic boxes | A production user runs triclinic with `reference_shake` |
| Multiple DHFR builds | The verdict is within delta of a boundary |
| NPT and barostat paths | Before the default is changed for NPT |
| Source of any remaining drift | Outcome is `improves_floor_remains` |

## Fixer Tasks

### Task 1: Harness, controls and decision rule (FR-1, FR-4, FR-6, FR-7, FR-8, FR-9, FR-11, FR-12)

**Files**: `scripts/benchmarks/bench_water_solver_old_vs_new.py`, `scripts/benchmarks/bench_water_solver_old_vs_new.bth.toml`, `scripts/benchmarks/bench_water_constraint_4071.py`
**Gate**: `uv run python scripts/benchmarks/bench_water_solver_old_vs_new.py --self-test`
**Scope estimate**: ~1100 LOC

1. Import statistics, stamping and `make_step` from the 4071 script already in the worktree; do not overwrite or copy it.
2. Write the DHFR and water-box drivers (FR-4) and the droplet kernel driver.
3. Write the controls (FR-6) and the aggregator; write the outcomes so their conditions are mutually exclusive.
4. Self-test one synthetic case per outcome, plus: mis-route not tripping, missing unit, NaN in `S`, NaN in `H`, S0 failure of `S` only (gives `unsafe`), a side-stage `H` failure (blocks `adopt_candidate`), `S` warmer than a cold `H` (not `temp_bad`), a wide `drift_S` interval (residual), a side-stage `active_S` failure (blocks `adopt_candidate`), and a resume after a changed input hash (unit rerun).

### Task 2: Stages, routing, speed and Slurm (FR-2, FR-3, FR-5, FR-10)

**Files**: `scripts/benchmarks/bench_water_solver_old_vs_new.py`, `scripts/slurm/bench_water_solver_old_vs_new.slurm`
**Gate**: S0 and `--smoke` pass on the cluster
**Scope estimate**: ~400 LOC

1. Add S0, the pilot and seed rule, S4 and `--smoke` (every cell briefly at production shapes, timing the compiled call, checking Horn meets FR-8, projecting wall time against unit and job limits).
2. Wrap with `bth run` and `_bth_env.sh`; split S1/S2, S3a and S3b/c into separate jobs.

### Task 3: Register and run (FR-1, FR-9)

**Files**: `scripts/benchmarks/bench_water_solver_old_vs_new.bth.toml`
**Gate**: `outcome` evaluated in the bathos record and claimed output paths resolve
**Scope estimate**: ~0 LOC

1. Get owner answers to Q1-Q8, commit the sidecar, create the campaign, run S0 and smoke, then the stages.
2. Report the outcome to the owner. Do not edit the default.

## Diagram

```mermaid
flowchart TD
  R[Register script, sidecar, campaign FR-1] --> C[GPU compile gate FR-2]
  C --> P[Pilot sets DHFR seed count FR-5]
  P --> A[Prove which solver ran, and that a wrong setting is caught FR-6]
  A --> T[Droplet, water box, DHFR runs FR-3 FR-4]
  T --> M[Drift, temperature, constraints FR-7 FR-8]
  T --> S[Speed through the public API FR-10]
  M --> V[Registered verdict FR-9]
  S --> V
  V --> O[Owner decides the default]
```

## Revision log

- r0: Initial draft.
- r1: Adjudicated challenge `dsp_e041c70ede1def1d` against defence `dsp_d5cdb32df4973799`: controls run the trajectory chunk function, side-stage checks enter `secondary_ok`, kernel arguments per path are written out, and the harness loop, speed interval, resume hash and recommendation scope are defined.

| Objection | Ruling | Why |
|---|---|---|
| B1 controls miss the loop | accepted, one change | The defence's mis-route omits the keyword, which its own AST guard forbids; passing "horn" (the default, `settle.py:7094`) is equivalent |
| B2 side checks gate nothing | partly accepted | Side checks block `adopt_candidate`; they do not block `equivalent` or `improves_floor_remains`, which rest on S3a controls. A shared SHAKE error is covered by the numpy reference tests, now required through `s0_tests_ok` |
| B3 `hybrid` undefined | accepted | Kernel default is `f64_accumulators=False` |
| M1, M2, M9 | accepted | Floor added, flag added, hash and scope widened |
| M3 precision confounded | partly accepted | The decision is about the shipped options; only the attribution claim is withdrawn |
| M4 temperature gate blind | partly accepted | Gate kept; relabelled a gross-failure check so a pass is not read as evidence |
| M5 nonlinear 2 fs drift | partly accepted | Diagnostic added; choosing the window from the pilot would break fix-before-run |
| M6 thresholds lack basis | rejected | They are declared owner questions, and a residual floor has its own outcome |
| M7 loop contradictory | accepted | Loop written out; the existing harness already rebuilds after each pre-force call |
| M8 speed rule fragile | partly accepted | Backend pinned and interval added; `deterministic_forces` only reaches force evaluation, so the timed runs need no separate routing assert |
| m1 bond check tautological | rejected | It tests stored coordinates and is a real test for `H` |
| m2, m3, m4, m6 | accepted | Text fixed |
| m5 unstated pairing | partly accepted | Only the unfused cell's loop was missing |
| Defence note: 4071 script present | accepted | Task 1 no longer restores it |

- r2: Re-check `dsp_e041c70ede1def1d.3` (B1-B3 closed, three majors, all accepted). (1) The loop check runs with `force_scale = 0` and a gentler state, and control runs no longer feed `shake_broken`. (2) `s0_tests_ok` gates on named tests, not the whole file. (3) The water velocity floor is set per precision path.
- r3: Harness review `dsp_fdf7902e3979dc91`, before any run: periodic mis-route test (FR-6), t = 0 left out of the velocity maximum (FR-8), S4 timed runs as trajectory cells (FR-10), `PROLIX_ROOT` left out of the resume hash (FR-11), `fltflt` lo-word wording (FR-4, A14). No threshold or outcome condition changed.
- r4 (2026-12-28, owner decision D-30, amendment after smoke runs, before any S1p S result): the `S` (SHAKE) arm stalled in execution on CPU in the pure-JAX path (L40S smoke 34344266: unit `s1p_g0_dt0.5_S` hit 14400 s while `H` took about 15 s; CPU repro 35052468, branch `diag/261228-shake-stall` 4eec944). All stages, S0 included, now run on the source that carries the fix (branch `fix/261228-shake-cpu-stall`, commit 787fabb), not b8dce15. Verification (2026-12-30): the fix's 5 tests pass and fail on the base b56eef8; GPU job 35149467 passed the compiled-kernel and water-solver tests. Two tests in `test_fltflt_settle_c1.py` failed there; their failing assertions call `_nearest_int_quot_ff` and `_rattle_shake_cluster_vec3`, neither of which reaches the changed code (`_shake_water_core` with `loop_newton=True`, only from `_settle_water_batch`). A run of that file on unfixed source (35293668) is queued as confirmation; stage 1 does not wait for it. Arms, thresholds and outcome conditions are unchanged. Stage 1 job 35049816 (old source) was cancelled while pending. No stage launches until the fix passes its tests.
