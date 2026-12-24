# Tier D harness: CPU check run (job 34166967)

Harness exercise on CPU, OpenMM Reference; not under bathos, not a finding about the fast path.
Code: the harness as of d3a9cb3 (triclinic/large-box limit still 1e-4, before D-08).

- Manifest emitted for 8 regimes: 7 `silent_fallback` (expected on CPU), `large_box` skipped, 0 errors.
  Live and synthetic controls held. `tier_d_pass` false.
- 46 checks, 3 failed, 20 without a threshold.
- Failed: triclinic energy rel err 4.2e-4 and force rel L2 2.7e-3 (debt 4387; force also exceeds 5e-4);
  restraints flat-bottom force rel L2 1.17e-6 against 1e-6.
- Unthresholded force rel L2 on the host path: TIP4P-Ew 5.4e-4, restraints 5.1e-4, softcore 5.1e-4,
  CMAP 4.0e-4, NPT 2.8e-4. Three of these exceed 5e-4.

The tolerance proposal (`261222_tier-d-tolerance-proposal.md`) was written before these numbers existed.
It should not be revised to fit them; they are host-path values, not the GPU path Tier D judges.
The triclinic path question (D-08) needs a GPU run.
