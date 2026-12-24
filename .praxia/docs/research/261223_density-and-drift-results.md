---
title: TIP3P NPT density and #4071 drift arms D/E results
description: Density equivalent within margin; DHFR NVE drift is timestep-driven and force error is small. Stepbacks pending.
status: active
date: '261223'
task_id: 261222_trustworthy_gates
---

# TIP3P NPT density (Slurm 34290020, bathos run 9a694949-0316-4837-8339-628d207efeaf, campaign b956d472)

Registered verdict: `equivalent`. 8 builds, 895 waters, 1000 ps each.

- Density Prolix 0.98505, OpenMM 0.98421 g/cm3; difference 0.00083 (SE 0.00021), 90% CI [0.00043, 0.00124], margin 0.005.
- The interval excludes 0: a small difference is resolved, inside the margin.
- Mean temperature Prolix 297.74 K, OpenMM 300.37 K (velocity convention differs; see the result file).
- Prolix 0.179 ms/step, OpenMM 0.123; zero steady-state compiles.

# #4071 DHFR NVE drift, arms D and E (Slurm 34158942, runs 1440f470, 97f6ac41, campaign 35ab7ec3)

Drift in kcal/(mol ns dof), 5 ps, one trajectory per cell (no uncertainty estimate):

| Setting | dt 1.0 fs | dt 0.5 fs | ratio |
|---|---|---|---|
| 7 A | -0.1105 | -0.0060 | 0.055 |
| 9 A Ewald | -0.1028 | -0.0124 | 0.121 |

- Both ratios are at or below the 0.35 scout threshold: timestep-driven.
- Arm E force relative L2 against float64: 4.38e-06 (scout bug threshold 1e-3). No force bug.
- Consistent with, not proof of, the water-constraint cause (arm A, campaign 7507be9e: -0.0995 at 1 fs).
- git_sha is unknown in both arm files.

## Blind step-back, drift campaign (rev_1cf3d8795fca): HOLD, level 2, composite 3.15

Scores 4/3/3/4, risk and confound 2. Report: `.praxia/subagent_outputs/dsp_9db9d2613422e9c3.1.md` (main checkout).

- The ratios support only that most of the drift at 1 fs depends on the timestep, not an order or a cause: one seed, no error bars, no saved energy series. The sidecar's dt^2 wording would mean a ratio of 0.25.
- Unexplained: drift at 0.5 fs (-0.006, -0.012) is 6 to 12 times the 0.001 gate; a 2.45 kcal/mol Morton vs float64 energy offset; source commit unknown.
- The 32-water run 2703b563 implicates the Horn fit; DHFR is untested.
- Record discrepancy: commit 798b018 (2026-12-22 08:15 local) indicates no arm D result existed, but run 81d52f10 (arm dt) completed at 11:12 UTC that day (03:12 local). The thresholds (commit 34ca558, 2026-12-21) predate the run.
- Proposed next run: DHFR, Horn against reference SHAKE, dt 1.0 and 0.5 fs, paired seeds, saved energies, OpenMM reference.

## Blind step-back, density campaign (rev_1e05e89eedea): composite 4.05, PIVOT

Report: `.praxia/subagent_outputs/dsp_eccb32d163cf54bb.1.md` (main checkout). Escalation esc_aae36a8c4036 (level 1) is open.

- Density equivalence holds in scope: rigid TIP3P, 895 waters, 300 K, 1 bar. It could have failed beyond about +/-0.0046 g/cm3 (shown on synthetic data only; no A/B control). The 8 builds are independent.
- This is not evidence that the thermostat is right. In all 8 builds Prolix kinetic temperature is 2.63 K lower and potential energy per water 0.0705 +/- 0.0031 kJ/mol lower, so the sampled ensembles differ. The velocity-convention explanation of the temperature offset is unverified.
- Stale campaign 8437c24b holds an unreconciled 0.017-0.018 g/cm3 gap from a different code path.
- Builds 0-4 predate the bathos run (after the sidecar commit) and were reused by hash; git hash unknown.
