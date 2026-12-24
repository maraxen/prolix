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

## Blind step-back review (rev_a84d2f80ad55): HOLD, escalation level 2

Scores: question validity 3, empirical progress 3, theoretical grounding 2, resource efficiency 3, risk and confound 2. Report: `.praxia/subagent_outputs/dsp_b5c1c24529774c63.1.md` (main checkout).

- Neither pass nor fail was reachable (null checks, `git_sha` unknown), so the 5 failures and 1 unmet expectation appear only as `invalid_or_incomplete`.
- New claim, not yet verified: after NPT steps, 2-4 protein bonds are split across the box, so pressure samples are unreliable; the finiteness check did not catch it. Under investigation.
- Resume force RMSE == 0 and restraint 1e-6 limits are judged threshold problems; triclinic force undetermined; the triclinic expected fallback is judged stale in the spec (owner decision); 10 nulls are harness gaps.
- Resume volume and finiteness checks could not usefully fail.

Do not loosen limits to turn this run green; owner decisions are needed on the restraint and resume limits.
