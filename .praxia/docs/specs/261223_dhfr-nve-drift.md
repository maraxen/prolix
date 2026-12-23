---
title: DHFR NVE drift against an OpenMM reference, as an add-on to the water solver run
description: Adds an OpenMM CUDA reference and a powered 0.5 fs cell to the queued Horn against reference-SHAKE DHFR run (D-25, debt 4071), reusing its units instead of repeating them.
status: draft
task_id: 261222_trustworthy_gates
date: '261223'
sources: '.praxia/docs/decisions/2026-12-22_tier-c-gates-decisions.md (D-25, D-13, D-11); .praxia/docs/specs/261223_water-solver-old-vs-new-prereg.md; .praxia/docs/specs/261223_parity-diagnostic-ladder.md; scripts/benchmarks/bench_water_solver_old_vs_new.py; scripts/explore/nve_bisect_4071_arms_de.py and .bth.toml; blind review rev_1cf3d8795fca'
---

# Spec: DHFR NVE drift against OpenMM

## Goal

Tell the owner whether Prolix with the reference-SHAKE water solver drifts on DHFR like OpenMM does, at 1.0 and 0.5 fs. Much of the comparison D-25 asks for is already in the queued water run (`261223_water-solver-old-vs-new-prereg.md`), so this spec adds only what that run does not measure.

| D-25 item | Water run | This spec |
|---|---|---|
| DHFR, Horn and reference SHAKE, 1.0 fs | S3a: 8 to 24 paired seeds, 100 ps, gates the verdict | reuses those units; adds seeds only if the tighter band needs them |
| 0.5 fs | S3b: 4 seeds, descriptive | adds seeds up to the same count as 1.0 fs, with a verdict |
| Paired seeds, saved energy series | per-seed states, total energy every 100 fs | reused |
| OpenMM reference | excluded by its Non-goals | new: the only new physics measurement |

The Horn against SHAKE contrast at 1.0 fs shares its trajectories with the water verdict, so it is not an independent replication of it. The parity ladder spec covers 1vii energies and forces and runs no dynamics, so it does not overlap.

## Non-goals

- Changing the default water solver, or changing any threshold, outcome or unit of the water run (D-11, D-13).
- Repeating the water run's 2 fs, droplet, water-box, Langevin, speed or `single` cells.
- Identifying the integration order of the drift. The ratio between time steps is reported and gates nothing.
- Explaining any drift that both engines share or that remains in Prolix.
- Build-to-build variation, triclinic boxes, NPT, multi-replica batches.
- Editing `src/prolix`, the water harness or any other file in its code digest.

## Functional requirements

- FR-1: The comparison is registered in two steps, the rules first and the code before any new unit runs.
  Step one, as soon as Q1 to Q5 are answered, commits the sidecar with the band, seed rule, stage rule and outcomes of FR-7, and creates the bathos campaign. Step two commits the driver `scripts/benchmarks/bench_dhfr_nve_drift.py` and the worker `scripts/benchmarks/bench_dhfr_nve_drift_openmm.py` before any OpenMM or added Prolix unit runs. The driver has `--self-test` (numpy only, no JAX) with one synthetic case per outcome, and `--smoke`. The sidecar records `s3a_seen_before_registration` and `s3b_seen_before_registration`, each true if anyone has read a drift value from that stage in any water stage JSON, log or unit file before the step-one commit. A job computing a value does not count: every water job writes drift means over the units finished so far, so `s3a.json`, `s3bcd.json` and the aggregate result should stay unopened until step one. The result carries `prospective_1fs` and `prospective_05fs`, the negations. When one is false, every condition using `D_S`, `D_H`, `C_S` or `C_H` at that dt is labelled non-prospective, `C` included, because only its OpenMM half is new. The FR-10 gate reads only the four water flags, not drift values.
- FR-2: The driver copies the water run's units into its own directory and never writes to the water directory.
  `--water-dir` is opened for reading only and `--unit-dir` is this spec's own new directory; the driver refuses to run if either path, resolved, equals or contains the other. For every water unit it needs, dependencies first, it recomputes `unit_input_sha` with the current child environment and GPU model (as `Store.ensure` does, not with the values recorded in the unit) and requires the stamp's input and artifact sha256 to match. A water `load_units` check is not enough, because it uses the recorded environment and GPU and skips units whose dependency is missing. Any missing or mismatched unit aborts the run before anything is written, with one exception: the S3b `hybrid` 0.5 fs cell (its H and S units and its control `ctl_s3b_hybrid_g0_dt0.5`) may be wholly absent, and is then run in `--unit-dir`. A partial or mismatched cell aborts. It then copies `<unit>.npz` and `<unit>.json` atomically, checks the copy's artifact sha256, and only afterwards calls `Store.ensure`, on `--unit-dir` alone and only for added units and their dependencies. The run checkout is the water run's commit plus new files only, with the same GPU model, `PROLIX_*`, `JAX_*` and `XLA_FLAGS`. If that cannot be met, all Prolix cells are run fresh in `--unit-dir` under a new registration and nothing is pooled.
- FR-3: The driver fixes the seed count from the Horn pilot alone, for a band of 0.001.
  The band is `delta = 0.001` kcal/(mol*ns*dof), the Tier B NVE gate of the 261211 dual-track spec (line 100). It is tighter than the water run's 0.005 because Horn drifts of -0.006 and -0.012 at 0.5 fs (run 1440f470) sit too close to 0.005. With `s` the larger sample SD of per-seed drift in the water pilot (1 and 2 fs, Horn), `n_star` is the smallest integer in [8, 32] with `t(0.975, n-1) * sqrt(2) * s / sqrt(n) <= delta/2`, else 32 with `underpowered = true`. The count is `n = max(n_star, n_water)`, where `n_water` is the water run's seed count. All cells use seeds 0 to n-1. The result reports the achieved SD per arm and dt, and of each contrast, beside the pilot SD: four seeds give only 3 degrees of freedom, and the pilot has no 0.5 fs, SHAKE or OpenMM data.
- FR-4: The added Prolix units run the water harness's own unit code.
  All are on DHFR, `hybrid`, gamma 0, 100 ps, submitted through `Store.ensure` so the water harness executes them. Initial states for seeds `n_water` to n-1 come from the same `ic_dhfr_s<k>` definition (20 ps Horn equilibration at 1 fs, then centre-of-mass momentum removed).

  Unit dictionaries come from `plan_units(n, False)`, because every field except `timeout` enters the input hash. Added ones are inserted into the dictionary given to `Store`. `<A>` is `H` or `S` and `<k>` the seed.

  | Cell | Seeds added | Unit name | Dictionary |
  |---|---|---|---|
  | 1.0 fs H, S and `ic_dhfr_s<k>` | `n_water` to n-1 | `traj_s3a_hybrid_g0_dt1_<A>_s<k>` | the plan's own entry, unchanged |
  | 0.5 fs H, S | 4 to n-1 | `traj_s3b_hybrid_g0_dt0.5_<A>_s<k>` | deep copy of the plan's `..._<A>_s0`; set `name`, `seeds = [k]`, `deps = ["ic_dhfr_s<k>"]` |
  | 1.0 fs drain of 0.001 | 0 to n-1 | `traj_s3a_hybrid_g0_dt1_N1e-3_s<k>` | deep copy of the plan's `traj_s3a_hybrid_g0_dt1_N_s<k>`; set `name`, `delta = 0.001` |

  All keep `kind = "traj"`, `system = "dhfr"`, `path = "hybrid"`, `gamma = 0.0`, `ps = 100.0`, `discard_ps = 0.0`, `fused = True`, `smoke = False` and the harness timeout. If the S3b cell is wholly absent, its seeds 0 to 3 and its control `ctl_s3b_hybrid_g0_dt0.5` are run here from the plan's entries; FR-6 then reads that control from `--unit-dir`.

- FR-5: The OpenMM reference runs the same system from the same states.
  In the Prolix environment the driver builds the system with `_build_openmm_explicit_system(bundle, electrostatic_method="pme", pme_grid_dims=(60,60,60))` from the DHFR bundle and writes its XML with a sha256. The worker imports only OpenMM, NumPy and the CUDA guard, and runs under `scripts/slurm/openmm_cuda_python.sh`. It checks the context with `require_openmm_cuda_context` at precision `mixed` and uses `VerletIntegrator` with constraint tolerance 1e-8. Positions are the `ic_dhfr_s<k>` positions divided by 10 (nm). Velocities are `p / m / (0.01 * AKMA_TIME_UNIT_FS)` (nm/ps), passed to the worker as numbers, followed by `applyConstraints` and `applyVelocityConstraints`. Arms are `O` and `ON` at 1.0 and 0.5 fs, seeds 0 to n-1, 100 ps each. `ON` scales velocities every 100 fs by `exp(-g * 0.1 ps)`, with `g = delta / (kB*T)` per ns, to inject a drift of `-delta`.
- FR-6: Controls show that both engines describe the same system and that the slope detects a drain of the band size.
  On the initial states of seeds 0 to 3, Prolix forces are compared with OpenMM CUDA `double`; force relative L2 must be at most 1e-3 on each, and whether it is at most 5e-4 is reported. The Prolix forces come from the trajectory force path: the water harness's `Periodic(jax, "dhfr", "hybrid", "horn")`, which builds its plan with `backend="pallas"`; `init` with `force_scale = 1` returns forces in Morton order, which are mapped to atom order with `tp.inv_perm` as the lever4 helper does. The FFI variables must be unset and the backend is stamped. The worker asserts 3*7023 + 1221 constraints, no `CMMotionRemover`, cutoff 0.9 nm, PME alpha 3.4 per nm, grid 60, no switching function and no dispersion correction. Damping checks pair drifts by seed: Prolix `N` minus `S` at 1.0 fs, and OpenMM `ON` minus `O` at both dt, must have a 95% interval below 0 and a mean between 0.5 and 1.5 times `-delta`. Prolix has no 0.5 fs damping arm: the estimator, sampling cadence and length are the same, and the OpenMM check covers 0.5 fs.
  Three flags gate the outcomes. `ref_gate_ok` is the force gate and worker assertions passing, with every `O` unit of the stage complete and finite. `system_ok` adds: the water result (FR-10) has `smoke = false`, `controls_ok = true`, `shake_broken = false` and `unsafe = false`; the water `s3a` dt 1 and `s3b` `hybrid` 0.5 fs controls show `active_s`, `active_h` and `misroute_tripped`; every unit of both engines except damped ones is complete and finite; and every Prolix unit meets the 1e-6 A bond tolerance. `controls_ok` adds that all damping units are complete and all damping checks pass. A failed damping check therefore blocks a match but not a residual drift, whose intervals already lie outside the band.
- FR-7: The verdict is taken from paired per-seed contrasts with intervals, under rules fixed here.
  Drift `D` is the least-squares slope of total energy per degree of freedom against time, with N_dof = 48381, samples every 100 fs and the first 5 ps discarded, computed by the same `drift_per_seed` function for both engines. For each seed and dt the contrasts are signed: `C_S = D_S - D_O` and `C_H = D_H - D_O`. Absolute values of single-seed drifts are never averaged, because noise alone gives them a positive mean. Intervals are two-sided Student t over seeds, at 95% except where 97.5% is stated to cover testing two time steps. "Inside" means the whole interval lies within +/-delta; "outside" means the whole interval lies beyond +delta or beyond -delta. `reference_ok` is true when the 95% interval of `D_O` is inside at both dt. The rules are evaluated in the order of the table and the first that holds is the outcome.

  Define `ref_out` as the 95% interval of `D_O` outside at one or both dt; `residual_S` as the 97.5% intervals of both `C_S` and `D_S` outside at one or both dt; `S_in` and `H_in` as the 95% intervals of contrast and arm drift (`C_S`, `D_S`, or `C_H`, `D_H`) inside at both dt; and `H1_out` as the 95% interval of `C_H` at 1.0 fs outside. Each sidecar condition is written out with the negations shown, so that no two non-residual conditions can hold together.

  | Outcome | Condition (all need `smoke = false`) | Decision |
  |---|---|---|
  | `reference_invalid` | `ref_gate_ok` and `ref_out` | No Prolix verdict. The reference itself does not meet the band; report its drift. |
  | `shake_residual_drift` | `system_ok`, `reference_ok`, `residual_S` | Reference SHAKE does not close the gap. Report the remainder and its change with dt; open a task. |
  | `shake_matches_openmm` | `controls_ok`, `reference_ok`, not `residual_S`, `S_in`, `H1_out` | The Horn drain is reproduced and reference SHAKE removes it down to the OpenMM level. |
  | `horn_also_matches` | `controls_ok`, `reference_ok`, not `residual_S`, `H_in` | The drain is not reproduced; do not attribute a gain to the solver. |
  | `inconclusive_or_invalid` (`is_residual = true`) | `TRUE` | No verdict, including a reference interval that straddles a band edge. Read the flags, failed units and intervals. Any rerun needs a new registration. |

  The water run's verdict at 0.005 (D-13) governs the default decision. This verdict is reported beside it and overrides neither way; a water `adopt_candidate` with `shake_residual_drift` here reads "passes 0.005, residual drift at 0.001" (Q4).
  At the planned n, if the achieved SDs equal the pilot-based plan and every true value is zero, each interval in `S_in` lies inside the band with probability at least 0.95 and all four together with at least 0.80 (Bonferroni). No such guarantee holds when `underpowered` or when an achieved SD exceeds the plan.
- FR-8: The result reports the secondary numbers and keeps every energy series.
  Per dt it reports the signed mean drifts of H, S and O with intervals; the gain `|mean D_H| - |mean D_S|` with a paired bootstrap interval over seeds, labelled `gain`, `equivalent`, `worse` or `unclear` against +/-delta; the same outcome flags re-evaluated with a 0.005 band (descriptive); the achieved half-width and the minimum detectable difference `(t(0.975,n-1) + t(0.80,n-1)) * sd / sqrt(n)` for `C_S` and `C_H`; and the slope on each half of the window. The ratio of mean absolute drift at 0.5 and 1.0 fs is reported per arm with a bootstrap interval over seeds, or as null when the 1.0 fs interval includes zero. All per-seed series go to `series.npz` with its sha256 in the result: total energy for Prolix; total, potential and kinetic energy for OpenMM. The result stamps git sha, dirty flag, GPU model, jax and OpenMM versions, system XML sha, and the list of reused units.
- FR-9: A preempted run resumes without reusing stale or partial work.
  Prolix units follow the water harness's stamps (its FR-11). Each OpenMM unit (arm, dt, seed) runs in its own process with a 1800 s timeout and writes `<unit>.npz` then a stamp, both atomically. It is reused only if the input sha256 (worker file, guard file, system XML, initial-state artifact sha, unit parameters, OpenMM version, GPU model, precision) and the artifact sha256 both match. All three directories are explicit arguments with no default (`--water-dir` read only, `--unit-dir` for this spec's Prolix units, `--omm-unit-dir` for OpenMM). Resume never changes the outcomes.
- FR-10: The run is staged and stops early when its result could not be used.
  Nothing launches until the water result exists with `smoke = false`, `controls_ok = true`, `shake_broken = false` and `unsafe = false`, read from the file named by `--water-result`. Stage 1 runs the force gate and OpenMM `O` and `ON` on seeds 0 to `n_water`-1, with no new Prolix units. Stage 2 (added Prolix units and, if n exceeds `n_water`, the other OpenMM seeds) launches unless stage 1 ends in `reference_invalid` or a failed force gate. The rule reads only OpenMM drifts, never a Prolix contrast, so it adds no optional stopping on the question tested. If it stops at stage 1, the aggregate reports the outcome from the stage 1 units. `planned_cells` counts the units of the stages launched.

## Acceptance

- [FR-1] `uv run python scripts/benchmarks/bench_dhfr_nve_drift.py --self-test`
- [FR-2] `uv run python scripts/benchmarks/bench_dhfr_nve_drift.py --self-test`
- [FR-3] `jq -e '.n_seeds >= 8 and .n_seeds <= 32 and .n_seeds >= .n_seeds_water and .pilot_sd != null' outputs/dhfr_drift/result.json`
- [FR-4] `jq -e '.planned_cells == .completed_cells' outputs/dhfr_drift/result.json`
- [FR-5] `jq -e '.openmm_platform == "CUDA" and .openmm_precision == "mixed" and .system_xml_sha256 != null' outputs/dhfr_drift/result.json`
- [FR-6] `jq -e '.controls_ok and .force_rel_l2_max <= 1e-3 and .damping_controls_ok' outputs/dhfr_drift/result.json`
- [FR-7] `bth run --tags dhfr-drift-prereg --campaign-id <id> --output-paths outputs/dhfr_drift/result.json -- uv run --no-sync python scripts/benchmarks/bench_dhfr_nve_drift.py --stage aggregate --out outputs/dhfr_drift/result.json --water-dir <dir0> --water-result <water result.json> --unit-dir <dir> --omm-unit-dir <dir2>`
- [FR-8] `jq -e '.series_sha256 != null and .mde_CS_dt1 > 0 and .git_sha != "unknown"' outputs/dhfr_drift/result.json`
- [FR-9] `uv run python scripts/benchmarks/bench_dhfr_nve_drift.py --self-test`
- [FR-10] `jq -e '.water_controls_ok == true and (.stage_reached == 1 or .stage_reached == 2)' outputs/dhfr_drift/result.json`

## Assumptions

No code was run while writing this spec. The spike runner named by the spec process is not in this repository, so rows that need a run are deferred.

| id | text | load_bearing | status | evidence |
|----|------|--------------|--------|----------|
| A1 | The water plan runs Horn and SHAKE on DHFR at 1 fs with paired seeds (S3a) and at 0.5 fs with 4 seeds (S3b) | yes | verified | read: scripts/benchmarks/bench_water_solver_old_vs_new.py:376-395 |
| A2 | A water trajectory unit saves total energy per sample, not potential and kinetic separately | yes | verified | read: scripts/benchmarks/bench_water_solver_old_vs_new.py:1819-1827 |
| A3 | A unit's input hash covers `src/prolix`, the harness and its imports, `uv.lock`, fixtures, environment and GPU model | yes | verified | read: scripts/benchmarks/bench_water_solver_old_vs_new.py:792-836 |
| A4 | `Store.ensure` reruns and replaces a unit whose stamp does not match | yes | verified | read: scripts/benchmarks/bench_water_solver_old_vs_new.py:905-942 |
| A5 | `load_units` checks a unit against the environment and GPU recorded in it, while `Store.ensure` uses the current ones, so the former cannot guard the latter | yes | verified | read: scripts/benchmarks/bench_water_solver_old_vs_new.py:978; read: scripts/benchmarks/bench_water_solver_old_vs_new.py:913-914 |
| A6 | A trajectory unit takes its damping from the unit's own `delta` field | yes | verified | read: scripts/benchmarks/bench_water_solver_old_vs_new.py:1788 |
| A7 | The OpenMM builder disables the dispersion correction and sets PME alpha from the bundle and the given grid | yes | verified | read: scripts/benchmarks/bench_v34_system_ladder.py:432-446 |
| A8 | The OpenMM builder lives in a module that imports jax at top level, so the CUDA venv receives XML instead | yes | verified | read: scripts/benchmarks/bench_v34_system_ladder.py:43 |
| A9 | The CUDA guard imports only the standard library at module level | yes | verified | read: scripts/benchmarks/openmm_cuda_guard.py:13-26 |
| A10 | The Prolix environment and the D-09 venv both use OpenMM 8.3.1 on Linux x86_64 | yes | verified | read: uv.lock:651; read: scripts/slurm/openmm_cuda_python.sh:4 |
| A11 | `Periodic.init` evaluates forces on the harness's `backend="pallas"` plan and returns them in Morton order | yes | verified | read: scripts/benchmarks/bench_water_solver_old_vs_new.py:1275-1278; read: scripts/benchmarks/bench_water_solver_old_vs_new.py:1357-1383 |
| A12 | The momentum to OpenMM velocity factor is `0.01 * AKMA_TIME_UNIT_FS` | yes | verified | read: scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py:1006-1009 |
| A13 | The water jobs are still queued or running and their S3a units will exist | yes | unverified | deferred: cluster state was not checked; FR-2 and FR-10 stop otherwise |
| A14 | The DHFR seed-to-seed drift SD is small enough for n <= 32 to resolve 0.0005 | yes | unverified | deferred: measured by the water pilot; `underpowered` records a failure |
| A15 | Force relative L2 on equilibrated DHFR states is at most 1e-3 | yes | unverified | deferred: needs a GPU; the only prior value, 4.41e-4, is quoted from a spec and was for one configuration |
| A16 | OpenMM `mixed` DHFR drift is far inside 0.001 | no | unverified | deferred: +0.000163 (one seed, 5 ps) is quoted from the 261211 dual-track spec; the JSON was not read. `reference_invalid` covers a failure |
| A17 | The CUDA venv has NumPy and can read the serialised system | yes | unverified | deferred: needs the cluster venv; `--smoke` checks it |
| A18 | OpenMM reports leapfrog kinetic energy time-shifted to the position step, and reads set velocities as half a step behind | no | unverified | deferred: an offset adds noise or a start-up shift, both outside the fitted slope to first order |
| A19 | GPU time per step is 0.4 to 1.2 ms for Prolix and 0.15 to 0.5 ms for OpenMM on DHFR | no | unverified | deferred: from older reports on other harnesses |

## Prior art

- `scripts/benchmarks/bench_water_solver_old_vs_new.py`: units, resume, controls and drift slope for Horn and SHAKE on DHFR.
- `scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py`: an OpenMM `mixed` Verlet NVE on the same DHFR system (one seed, 5 ps, default constraint tolerance).
- `scripts/benchmarks/bench_v34_system_ladder.py`: `_build_openmm_explicit_system`.
- `scripts/explore/nve_bisect_4071_arms_de.py`: single-seed 1.0 against 0.5 fs Horn drift without an OpenMM arm.

Queries:
- `grep -rnE "VerletIntegrator" scripts/benchmarks scripts/validation`
- `grep -rnE "openmm.*drift|drift.*openmm" -i docs/benchmarks .praxia/docs/research`
- `grep -rnE "9a_ewald_60" . --include=*.json --include=*.md`

## Risks

| Risk | Mitigation |
|------|-----------|
| The add-on overwrites a water unit | FR-2 never writes to the water directory and checks hashes with the current environment before copying |
| Merged fixes (D-24) change `src/prolix` and break unit reuse | Run from the water run's commit; otherwise rerun all cells and pool nothing |
| The water run is unsafe, broken or failed its controls | FR-10 launches nothing, and `system_ok` in FR-6 is false |
| 0.001 is not attainable without smooth force truncation | The stage 1 OpenMM run shows it for the reference before Prolix seeds are spent; Q1 states the unmet precondition |
| The OpenMM system differs from the Prolix one | FR-6 force gate and settings assertions; OpenMM uses 5th order PME splines and Prolix 4th, which the force gate bounds |
| The tighter band is out of reach at n = 32 | `underpowered` is reported; a match then falls to the residual outcome, and a gross drain can still be declared |
| All states come from one DHFR structure | The verdict is stated as conditional on that structure |

## Design decisions

- **D1. Add-on, not a new matrix.** The water run already has the Horn and SHAKE trajectories at 1 fs, so repeating them would spend GPU time and create a second answer to the same question.
- **D2. The unit of independence is the seed.** A seed is one velocity draw with its own 20 ps equilibration, shared by all arms, time steps and both engines. Samples within a trajectory are not independent. Pairing is by initial state only, so the seed rule assumes it removes no variance (`sqrt(2) * s`).
- **D3. Power is stated in units of the SD, which is not yet measured.** With sd the SD of the signed paired contrast, the minimum detectable difference at 80% power and two-sided 95% is 1.15 sd at n = 8, 0.75 sd at n = 16, 0.60 sd at n = 24 and 0.51 sd at n = 32. The design condition is a half-width of at most delta/2, which needs sd below about 0.0006 (n = 8), 0.0009 (16), 0.0012 (24) or 0.0014 (32). At a half-width equal to delta the chance of a match is near zero even with no true gap, so that is not a design limit. A rough extrapolation from the 32-water run 2703b563 puts the per-seed SD near 0.0003 to 0.0008, which ignores float32 noise, PME and solute.
- **D4. A band of its own.** 0.001 applies to this spec only and leaves D-13's 0.005 in force for the default decision.
- **D5. Signed contrasts.** A match needs both the contrast with OpenMM and the arm's own drift inside the band, so cooling turned into equal heating does not pass.
- **D6. Cost estimate, not measured.** Stage 1 is 4 `n_water` OpenMM units, about 0.4 to 1.5 h at 8 seeds and 1.2 to 4.5 h at 24. Stage 2 is from about 16 Prolix units at n = 8 (0.8 to 2 h) to about 104 plus initial states at n = 32 with a water count of 24 (5 to 15 h), plus OpenMM for seeds beyond `n_water`. Export and force gate take under 0.5 h. Total about 1.5 to 22 H200 hours, with `--smoke` timing every unit kind before stage 1. Smoke is standalone: its own scratch directory and smoke initial states, no water directory, and it reports timings and pass or fail but no drift.

## Open Design Questions

| ID | Question | Alternatives | Status | Decision |
|----|----------|--------------|--------|----------|
| Q1 | Band for this comparison | 0.001 (proposed). The Tier B gate it comes from is conditional on smooth (C2) force splitting on `mixed/f64` or `mixed/fltflt` (261211 anti-gaming spec line 72); this run truncates at 9 A unswitched on `hybrid`, so that precondition is not met. Alternative: 0.005 as in the water run | open | |
| Q2 | Seed cap | 32 (proposed); 24, matching the water run | open | |
| Q3 | Force gate limit for the reference | 1e-3 (proposed, a mismatch check, twice the Tier A0 limit); 5e-4 | open | |
| Q4 | Which verdict governs if they differ | The water run at 0.005 governs the default and this one is reported beside it (proposed); this one blocks adoption | open | |
| Q5 | When not to launch | Launch nothing unless the water result has `controls_ok`, no `shake_broken` and not `unsafe`; OpenMM first, Prolix only if the reference is not invalid (proposed); launch everything at once | open | |

## Deferred (with triggers)

| Deferred item | Reopen when |
|---|---|
| OpenMM at 2 fs | The owner wants an OpenMM statement about the production time step |
| OpenMM `double` trajectories as a floor | `shake_residual_drift` or `reference_invalid` |
| Multiple DHFR builds | The outcome is within delta of an edge |
| Source of a remaining Prolix drift | Outcome is `shake_residual_drift` |

## Fixer Tasks

### Task 1: Driver, worker and decision rule (FR-1, FR-2, FR-3, FR-7, FR-8, FR-9, FR-10)

**Files**: `scripts/benchmarks/bench_dhfr_nve_drift.py`, `scripts/benchmarks/bench_dhfr_nve_drift_openmm.py`, `scripts/benchmarks/bench_dhfr_nve_drift.bth.toml`
**Gate**: `uv run python scripts/benchmarks/bench_dhfr_nve_drift.py --self-test`
**Scope estimate**: ~600 LOC

1. Import the water harness; do not edit it. Write the read-only hash check and copy, the stage rule, the seed rule and the unit list. The harness's t table covers 95% intervals only, so add t(0.9875) and t(0.80) tables for 7 to 31 degrees of freedom.
2. Write the aggregator and the sidecar conditions with the negations of FR-7.
3. Self-test each outcome; the same code with a different `XLA_FLAGS` or GPU model (abort, nothing written in either directory); `residual_S` together with `H_in` (only `shake_residual_drift`); a failed damping check with a gross drain (still residual drift); an unsafe water result (nothing launches); a missing unit, a non-finite series, a damping control that does not trip, and a resume after a changed XML hash. Add two cases: zero true drift with noisy S and quiet O must not give `shake_residual_drift`, and S and O drifting with opposite signs beyond the band in their contrast must not give a match.

### Task 2: OpenMM export, units, controls and Slurm (FR-4, FR-5, FR-6)

**Files**: `scripts/benchmarks/bench_dhfr_nve_drift.py`, `scripts/benchmarks/bench_dhfr_nve_drift_openmm.py`, `scripts/slurm/bench_dhfr_nve_drift.slurm`
**Gate**: `--smoke` passes on the cluster
**Scope estimate**: ~350 LOC

1. Write the XML export and the force gate, the OpenMM worker with its stamps, and the added Prolix units.
2. Wrap with `bth run` and `_bth_env.sh` in a Slurm script pinned to the water run's GPU model.

### Task 3: Register and run (FR-1, FR-7)

**Files**: `scripts/benchmarks/bench_dhfr_nve_drift.bth.toml`
**Gate**: `outcome` evaluated in the bathos record and claimed output paths resolve
**Scope estimate**: ~0 LOC

1. Get owner answers to Q1 to Q5, set both seen flags, commit the sidecar and create the campaign (FR-1 step one, which can precede Tasks 1 and 2).
2. Run the standalone smoke at any time. After the water result passes FR-10, run stage 1, then stage 2 if the rule allows, then aggregate.
3. Report to the owner. Do not edit any default.

## Diagram

```mermaid
flowchart TD
  R[Register script, sidecar, campaign FR-1] --> G[Check water result and stage the run FR-10]
  G --> W[Verify and copy water units FR-2]
  W --> N[Set seed count from Horn pilot FR-3]
  N --> P[Added Prolix seeds and drain arm FR-4]
  N --> O[OpenMM reference from the same states FR-5]
  P --> C[Same system and drain detection controls FR-6]
  O --> C
  C --> V[Registered paired verdict FR-7]
  V --> S[Report secondary numbers and energy series FR-8]
  P --> Z[Resume by hash FR-9]
  O --> Z
```

## Revision log

- r0: Initial draft.
- r1: Advisor review before hand-off: signed contrasts replace differences of per-seed absolute drifts (biased by noise), `reference_invalid` needs a reference interval wholly outside the band, and the force gate pins the trajectory backend.
- r2: Adjudicated challenge `dsp_5ad0323a746ab247`. C1: separate unit directory, hashes checked with the current environment. C2: registration deadline and `prospective_1fs`. C3: precedence and stop rule (FR-10, Q4, Q5). C4: water flags enter `system_ok`. C5: force gate uses `Periodic`. C6: unmet precondition stated in Q1. C7: power restated, achieved SD reported. C8: explicit negations. C9: unit names and dictionaries. C10: OpenMM damping at 0.5 fs, carry-over argued for Prolix. C11: staged run.
- r3: Registration split in two and keyed to reading a drift value, with flags for both time steps; an absent S3b 0.5 fs cell and its control are run locally; smoke made standalone.
