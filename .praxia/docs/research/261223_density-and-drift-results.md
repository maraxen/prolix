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
