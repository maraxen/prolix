---
title: Tier D OOD harness, GPU check run
description: First GPU run of the eight-regime harness; outcome invalid_or_incomplete, five failed checks, eleven unmeasured.
status: active
date: '261223'
task_id: 261222_trustworthy_gates
---

# Tier D GPU check (Slurm 34281284, bathos run 81def4be)

Code: test worktree at a551e87 (before the water solver option). OpenMM CUDA reference. Manifest: `outputs/tier_d_ood_gpu/fast_path_activation_manifest.json` (not committed). The manifest records `git_sha: unknown`.

Registered outcome: `invalid_or_incomplete`; `tier_d_pass` is false. All 8 regimes activated the fast path, no silent fallback, controls held. 50 checks: 5 failed, 11 unmeasured.

| Failed check | Value | Limit |
|---|---|---|
| triclinic_box force_rel_l2 | 9.87e-4 | 5e-4 |
| restraints harmonic_force_rel_l2_group_query | 1.19e-6 | 1e-6 |
| restraints flat_bottom_force_rel_l2_group_query | 1.69e-6 | 1e-6 |
| checkpoint_resume state_resume_force_rmse | 2.35e-4 | 0 |
| checkpoint_resume checkpoint_resume_force_rmse | 2.34e-4 | 0 |

- Triclinic: the registered expectation was a declared fallback (`triclinic_box`); the run took the fast path (`expectation_met: false`). Energy error 4.1e-5 is inside 1e-4. The CPU check had given force 2.7e-3 on the dense path (debt 4387).
- Restraints: both force errors exceed the limit by less than a factor of 2.
- Resume: the limit is exactly zero. Post-resume energy and volume differences are 0, temperature 1.8e-5 K.
- Unmeasured or unthresholded include the TIP4P-Ew final PE difference (1.4e-2, no limit) and custom VJP gradient error.

Not done: cause of any failure; no limit was changed.
