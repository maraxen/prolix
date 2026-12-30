---
title: tier-c-gates Decisions
description: Decision register for tier-c-gates
status: active
task_id: 261222_decision_records
date: 2026-12-22
topic: tier-c-gates
doc_type: decision_register
---
# tier-c-gates Decisions

### D-02: eps_0 equivalence margin (TIP3P, PME) is 10%, with a 15% fallback
- id: D-02
- date: 2026-12-22
- decision: The pooled eps ratio Prolix/OpenMM must lie within [1/1.1, 1.1] (90% interval, spec FR-3). 15%, i.e. [1/1.15, 1.15], may be chosen only before production, from a reference-only pilot, never after an inconclusive result.
- owner_quote: 10%, 15% fallback (Recommended) | earlier: what is a reasonable value here, let's record the reasoning in a persistent record
- source: AskUserQuestion, 2026-12-22
- premises: ["A10: TIP3P dipole relaxation is about 7 ps (unverified)","Margin and fallback are judgement; no published cross-engine eps tolerance was found and no source was read in full (unverified)"]
- implemented_by: [".praxia/docs/specs/261222_tier-c-statistics-tooling.md"]
- status: active
- tags: ["tier-c","eps0"]

#### D-02 reasoning (literature pass dsp_a6638f281ef9dacb; its "Decision" is what the owner then accepted)

Task 261222_eps_margin. Date 2026-12-22. Confidence: medium.

Verification rule: NO source was read in full text. "[S]" = value seen in a web-search summary or snippet. "[D]" = my derivation. "[R]" = recalled, unverified. "[J]" = judgement.

#### D-02 reasoning: Decision
- Margin: **10% on the pooled eps ratio**, L = ln(1.1), i.e. eps_Prolix/eps_OpenMM in [0.909, 1.10]. Verdict by the 90% interval (spec FR-3). Reference is a matched OpenMM run, never a literature or experimental value.
- Plan: 8 builds x 1.4 ns per engine (about 11 ns per engine).
- Fallback: **15%**, chosen before production, triggered only by a reference-only pilot's g, variance or the budget. Never by the observed engine difference. Never widen after `inconclusive`.
- Meaning of a pass: no discrepancy larger than about 10% in eps under this protocol. It does not show the engines are identical.

#### D-02 reasoning: What is evidence and what is judgement
Evidence: model swaps move eps by about 30% or more; sampling cost follows from dipole correlation time.
Judgement: choosing 10% rather than 15% or 20%; the 15% fallback; the 81% power target. No published cross-engine eps tolerance was found.

#### D-02 reasoning: Literature values (298 K)
| Item | Value | Note |
|---|---|---|
| Experiment | about 78.5 [S, secondary] | Fernandez et al., J Phys Chem Ref Data 26:1125 (1997), https://srd.nist.gov/jpcrdreprint/1.555997.pdf ; value and uncertainty not checked there |
| TIP3P | 97±7 and 97±6 (two variants) [S] | Hochtl et al., J Chem Phys 109:4927 (1998). Same source: SPC/E 68±6, SPC 65±5; tau_D 7.3 (TIP3P), 12.1 ps (SPC/E) (tau seen via a secondary citation) |
| TIP3P | 94 [S] | https://arxiv.org/pdf/2204.12114 (also TIP4P-Ew 66, SPC/E 68) |
| TIP3P / TIP4P-Ew | 95 (preprint about 97.5) / 63 [S] | Shevy et al., J Chem Phys 165:084101, doi 10.1063/5.0344621, https://www.osti.gov/pages/servlets/purl/3729580 |
| TIP3P, reaction field | 102±3 [S] | https://www.tandfonline.com/doi/abs/10.1080/08927029808024175 |
| TIP3P, other | 100.2 [S] | https://www.mdpi.com/1099-4300/27/10/1073 |
| TIP3P-Ew (refit) | 89; 76 with LJ long-range correction [S] | Price and Brooks, J Chem Phys 121:10096 (2004), https://pubmed.ncbi.nlm.nih.gov/15267980 ; authors call the 89 to 76 gain about the size of the uncertainty |
| SPC/E across studies | 68 to 75, beyond statistical error [S] | APS 2026 abstract, https://meetings-archive.aps.org/smt/2026/mar-u66/8/ |

Spread of quoted TIP3P values is about 94 to 102. It mixes noise, variants and protocols, so it is a reason to run a matched reference, not a justification for the margin.

#### D-02 reasoning: Can the margin tell models apart?
- SPC/E vs TIP3P: 68/97, ln = -0.36 [D from S]. TIP4P-Ew: ln = -0.35 to -0.40. Both 10% and 20% (ln 0.18) reject these. **Model discrimination does not choose between 10% and 20%.**
- Flexible TIP3P: flexibility appears to raise eps substantially (perhaps 20 to 40%) [S, weak: one table partly uninterpretable, https://pmc.ncbi.nlm.nih.gov/articles/PMC10201526/ ]. SPC/Fw about 23% above SPC [S], doi 10.1063/1.2136877.
- Not resolvable at 10%: original vs CHARMM-modified TIP3P; the TIP3P-Ew value of 89 (5 to 8% from TIP3P). The 76 value (about 20% lower) is outside 10%, so LJ tail treatment must be matched.

#### D-02 reasoning: Sampling and statistics [D]
For Gaussian M with exponential decay time tau: SE(ln eps) = sqrt(2 tau / (3 T)) per engine. At T = 11.2 ns, tau = 7 ps: 2.0% per engine, 2.9% on the difference; minimum provable margin about 10%.

About 80% power, zero true difference, no build variance:
| Margin | ns per engine |
|---|---|
| 5% | about 43 |
| 10% | about 11 |
| 15% | about 5.2 |
| 20% | about 3 |

- Power at 10% falls to about 60% if the true difference is 3%, about 40% if 5% (normal approximation).
- `different` needs observed |ln ratio| above about 0.15; 80% power needs a true ratio about <=0.84 or >=1.19. True shifts of 10 to 16% will mostly be `inconclusive`.
- Sizing rule to register: total ns per engine = 11.2 x (g_pilot / 7 ps), where g_pilot is the inefficiency of |M|^2 in ps. For |M|^2, g = tau; for a single component Mx, g = 2 tau. FR-4 reports the maximum over both, so do not plug the reported maximum into this rule without halving or using the |M|^2 value.
- The 7.3 ps Debye time supports spec assumption A10 [S]. Thermostat friction can lengthen it [J]; the pilot must measure it.
- Conflict: one summary says 20 ns gives 1% for SPC/E (https://arxiv.org/pdf/1401.5090); the formula above gives about 2% at tau = 12 ps.

#### D-02 reasoning: Which errors would the gate catch?
| Error | Effect | Caught at 10%? |
|---|---|---|
| Vacuum-boundary dynamics analysed with the tin-foil formula | 1+3(eps-1)/(eps+2), about 3.9 for eps=97 [D] | yes |
| Missing rigidity (flexible water) | 20 to 40% [S, weak] | likely |
| Charge scale off 1% | about 2% before structural response [D] | no; about 5% or more would be needed |
| Temperature off 1 K | about -0.5% per K for real water [R]; no TIP3P slope found | no (about 20 K needed) |
| Density/volume off 1% | about 1% explicit factor [D] | no |
| PME tolerance, constraint tolerance, LJ/direct cutoff | no eps-specific magnitude found | assume no |

Small errors belong to the force/energy, density and kinetic-temperature gates. Passing eps does not replace them.

#### D-02 reasoning: Cross-engine tolerances
- Shirts et al. 2017, J Comput Aided Mol Des 31:147, doi 10.1007/s10822-016-9977-1: single-point energies agree within 0.1% [S]; Coulomb-constant choice is a leading discrepancy. Not eps.
- Schappals et al. 2017, doi 10.1021/acs.jctc.7b00489: inter-group deviations often exceeded statistical error [S]. Alkanes, not eps.
- OpenMM validation docs, https://docs.openmm.org/latest/userguide/library/07_testing_validation.html : force comparisons with GROMACS and strong Ewald-tolerance dependence of accuracy [S]. Not eps.

#### D-02 reasoning: Gaps
No full text read; no published eps equivalence tolerance; no same-protocol table confirming TIP4P-Ew next to TIP3P beyond secondary summaries (Vega and Abascal doi 10.1039/C1CP22168J exists, dielectric numbers not seen); no error-size data for PME/constraint/cutoff; no SAMPL eps criterion.

### D-03: Equilibration for Tier C builds is to run within Prolix
- id: D-03
- date: 2026-12-22
- decision: Builds are to be equilibrated in Prolix, which may require building a new feature. Ensemble and design are not decided (spec OQ3 stays open); the Tier C campaign is blocked on this, spec Tasks 1-3 are not.
- owner_quote: we want to have equilibartion within prolix, so this might be a feature we need to build.
- source: AskUserQuestion, 2026-12-22
- premises: ["The current Prolix Tier 4 stepper shows no barostat (unverified: capability survey pending)"]
- implemented_by: []
- status: active
- tags: ["tier-c","equilibration"]

### D-04: Tier C method and gates: jackknife, 8 x 1.4 ns after a pilot, new gates replace old
- id: D-04
- date: 2026-12-22
- decision: se is the paired delete-one-build jackknife (spec FR-3, OQ6; build bootstrap rejected). Sampling is 8 builds x 1.4 ns per engine after a pilot measures g (OQ2). The equivalence gates replace the parent spec's KS / 'within 2 sigma' gates for eps_0 and scalar means, with the other OQ5 amendments accepted (parent file not yet edited).
- owner_quote: Jackknife (Recommended) | 8 x 1.4 ns, after pilot (Recommended) | Replace (Recommended)
- source: AskUserQuestion, 2026-12-22
- premises: ["D-02: the sampling plan assumes a 10% margin","A8: 8-build t interval has near-nominal coverage (unverified: probe was of the bootstrap, not the jackknife)","A10: TIP3P dipole relaxation is about 7 ps (unverified)","A13: builds after 200 ps equilibration of one packed box are independent (unverified)","A14: 1.4 ns per build gives a usable per-build eps (unverified)"]
- implemented_by: [".praxia/docs/specs/261222_tier-c-statistics-tooling.md",".praxia/sprint_plans/261222_trustworthy_gates.toml"]
- status: active
- tags: ["tier-c","statistics"]

### D-05: Retire legacy batched_simulate; batched_produce is deprecate-only until v2.0
- id: D-05
- date: 2026-12-22
- decision: The legacy batched_simulate code is to be retired. batched_produce is to emit a deprecation warning now and be removed in v2.0.
- owner_quote: Retire it (Recommended) | Deprecate now (Recommended)
- source: AskUserQuestion, 2026-12-22
- premises: ["batched_produce removal is scheduled for v2.0 (CHANGELOG and 2026-05-20 legacy-api-migration spec, per sprint plan; unverified)"]
- implemented_by: [".praxia/sprint_plans/261222_trustworthy_gates.toml"]
- status: active
- tags: ["legacy"]

### D-06: Prolix equilibration driver with validated density; each build keeps its box; guard EnsemblePlan now, file SCR
- id: D-06
- date: 2026-12-22
- decision: Settles the design D-03 left open. Build a minimise/NVT/NPT driver on ProlixSimulation plus a pre-registered TIP3P density run against OpenMM; production is blocked until density agrees (backlog 7386). Each independently equilibrated build keeps its own box. EnsemblePlan is to raise when pressure_atm would be ignored (backlog 7387), and the suspected SCR barostat error is filed (debt 4360). The existing NPT density shortfall is recorded as debt 4361.
- owner_quote: Driver + validate (Recommended) | Each build keeps its box (Recommended) | Guard now, file SCR (Recommended)
- source: AskUserQuestion, 2026-12-22
- premises: ["ProlixSimulation with openmm.MonteCarloBarostat can minimise, run NVT and NPT, and hand off positions and box (unverified: static survey dsp_b13e393f767ca762, nothing run)","EnsemblePlan silently ignores pressure_atm outside the Morton runner (unverified: static reading)","SCR overestimates pressure for rigid water (unverified: static reading, debt 4360)","Prolix NPT density is 0.016-0.018 g/cm3 below OpenMM in the 261111 benchmark, Tier 3C script barostat, cause unknown (committed result, not re-run; debt 4361)"]
- implemented_by: [".praxia/docs/specs/261222_tier-c-statistics-tooling.md"]
- status: active
- tags: ["tier-c","equilibration"]

### D-07: Release-script correlations report no value instead of 1.0 for NaN or constant profiles
- id: D-07
- date: 2026-12-22
- decision: In the release validation script, the C-alpha RMSF and H-bond persistence correlations between Prolix and OpenMM stop defaulting to 1.0 when a profile contains NaN or is constant. They report no value plus a visible flag, never counted as a pass.
- owner_quote: Fix now (Recommended)
- source: AskUserQuestion, 2026-12-22
- premises: ["A NaN or constant profile yields r=1.0 (verified by reading _release_observables_helpers.py on feat/7244-tier-c-stats, lines 2040-2052; not run)"]
- implemented_by: ["scripts/validation/_release_observables_helpers.py"]
- status: active
- tags: ["tier-c","validation"]

### D-08: Tier D registration choices: 5e-4 limit, tolerances proposed before confirmatory, triclinic judged after the check run
- id: D-08
- date: 2026-12-22
- decision: In the Tier D OOD harness (backlog 7245), the triclinic and large-box energy/force limit is 5e-4, not 1e-4. Tolerances the spec omits are proposed from base-tier limits and reference precision, not from Tier D results, and approved by the owner before any confirmatory run. The triclinic expectation (declared fallback or fast path) is decided after the check run shows which path runs. For the 1vii decomposition, "localized" stays max|d_i|/sum|d_i| >= 0.8.
- owner_quote: Check run first (Recommended) | Use 5e-4 (Recommended) | Propose for approval (Recommended) | Keep it (Recommended)
- source: AskUserQuestion, 2026-12-22
- premises: ["No Tier D regime has been executed when the limit is set","The 4.41e-4 base-tier force error is quoted from the spec by the harness report (not re-measured)","The harness report says triclinic appears to run on Morton (static reading, unverified)"]
- implemented_by: ["scripts/validation/validate_tier_d_ood.bth.toml"]
- status: active
- tags: ["tier-d","1vii"]

### D-09: OpenMM CUDA reference rebuilt as a pip venv; Tier D tolerances approved as proposed
- id: D-09
- date: 2026-12-22
- decision: Replace the missing b1-openmm conda env with a venv holding openmm[cuda12]==8.3.1 under /orcd/compute/so3/002/maarxaru/envs. Register the Tier D tolerances of 261222_tier-d-tolerance-proposal.md unchanged; checks for which the proposal found no defensible value stay unthresholded.
- owner_quote: pip venv on so3/002 (Recommended) | Approve as proposed (Recommended)
- source: AskUserQuestion, 2026-12-22
- premises: ["A find for libOpenMMCUDA.so returned nothing but hit its timeout","Proposal values were written before any Tier D number; CPU host-path values seen at approval (5.1e-4 to 5.4e-4) exceed the 5e-4 force limit"]
- implemented_by: ["scripts/slurm/openmm_cuda_python.sh","scripts/validation/validate_tier_d_ood.bth.toml"]
- status: active
- tags: ["tier-d","openmm"]

### D-10: OpenMM venv on pool/007 while so3/002 is at quota; triage so3/002 read-only
- id: D-10
- date: 2026-12-22
- decision: Build the OpenMM CUDA venv under /orcd/pool/007/maarxaru/envs (supersedes D-09's location only). A subagent triages /orcd/compute/so3/002 and proposes alternatives for venvs, cache and outputs; nothing is deleted without approval.
- owner_quote: pool/007 and consider other options, have a subagent triage 002 as well and consider alternatives we might use
- source: AskUserQuestion, 2026-12-22
- premises: ["Empty-file creation under /orcd/compute/so3/002/maarxaru returned Disk quota exceeded on 2026-12-22 while df showed 7% used"]
- implemented_by: ["scripts/slurm/openmm_cuda_python.sh"]
- status: active
- tags: ["storage","openmm"]

### D-11: water constraint fix goes behind a non-default option
- id: D-11
- date: 2026-12-23
- decision: Add the reference-direction SHAKE water constraint to the Horn implementations in settle.py as a non-default option, then pre-register old against new on the real GPU kernels and DHFR. The default changes only after the owner approves it on those numbers.
- owner_quote: Fix behind an option (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Run 2703b563 outcome supported: float64 open-boundary gamma=0 only","Blind review rev_821b1c34f5ec: GPU float32, PBC, DHFR untested"]
- implemented_by: ["src/prolix/physics/settle.py"]
- status: active
- tags: ["4071"]

### D-12: parity assessment uses a broad metric set; 1vii compared at a finer grid to thermal noise
- id: D-12
- date: 2026-12-23
- decision: Parity is assessed with a large set of metrics and distributional qualities from the outset, with a procedure to localise and fix a failure. For 1vii, compare at a finer PME grid with the energy limit at thermal noise (kT at 300 K, 0.596 kcal/mol; the value is the agent's reading of "thermal noise"). The strict xfail stays until the spec for this is reviewed.
- owner_quote: "generally, we should consider a large set of metrics and distributional qualities when assessing parity at the outset. i think finer grid at thermal noise is reasonable, but how will we identify what the issue is and how we can solve it?"
- source: AskUserQuestion, 2026-12-23
- premises: ["Run 27bdb3eb: spline order explains the 32^3 gap; 64^3 errors -0.27 and +0.02 kcal/mol"]
- implemented_by: [".praxia/docs/specs/261223_parity-diagnostic-ladder.md"]
- status: active
- tags: ["parity","1vii"]

### D-13: water solver comparison thresholds accepted as proposed
- id: D-13
- date: 2026-12-23
- decision: Register the spec's proposed thresholds before any run (drift band 0.005 kcal/(mol ns dof), at most 5% slower, temperature within 1 K, gating friction 1 ps^-1, gain required at 1 and 2 fs). Spec questions Q6-Q8 take the proposed values. The default changes only if all pass and the owner then approves.
- owner_quote: Accept as proposed (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Spec 261223_water-solver-old-vs-new-prereg r2; thresholds are judgement calls, not measured"]
- implemented_by: [".praxia/docs/specs/261223_water-solver-old-vs-new-prereg.md"]
- status: active
- tags: ["4071"]

### D-14: 1vii energy limit is kT at 300 K on the total nonbonded energy
- id: D-14
- date: 2026-12-23
- decision: Thermal noise means kT at 300 K, 0.596 kcal/mol, on the total nonbonded energy at a 64^3 grid.
- owner_quote: Yes, kT total (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Limit chosen after the 64^3 reciprocal errors were seen, so the energy pass is a regression check, not an independent test"]
- implemented_by: [".praxia/docs/specs/261223_parity-diagnostic-ladder.md"]
- status: active
- tags: ["parity","1vii"]

### D-15: unmeasured judgement limits are report-only at first
- id: D-15
- date: 2026-12-23
- decision: Limits in the parity spec with no measured basis (force-difference spread, max force error, implementation force check, pressure) are reported on the first run; gates are set later from measured values.
- owner_quote: Report only at first (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["None of these limits had been measured"]
- implemented_by: [".praxia/docs/specs/261223_parity-diagnostic-ladder.md"]
- status: active
- tags: ["parity"]

### D-16: resume force limit comes from a measured noise floor
- id: D-16
- date: 2026-12-23
- decision: The Tier D resume force check gets a repeat-evaluation control with no restore; its limit is a small multiple of that spread, registered before the rerun. Exact zero is dropped.
- owner_quote: Measured noise floor (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Observed resume force RMSE 2.3e-4 kJ/mol/nm, about 2e-7 relative", "No repeat-evaluation control existed"]
- implemented_by: ["scripts/validation/validate_tier_d_ood.py"]
- status: active
- tags: ["tier-d"]

### D-17: restraint anchors in float64, limit stays 1e-6
- id: D-17
- date: 2026-12-23
- decision: Fix restraint anchor storage to float64 and keep the 1e-6 force limit; remaining error is a separate defect.
- owner_quote: Anchors in float64 (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Reviewer reproduced 1.03e-6 and 1.56e-6 from float32 anchors alone"]
- implemented_by: ["src/prolix/openmm/converter.py"]
- status: active
- tags: ["tier-d"]

### D-18: triclinic boxes are expected on the fast path
- id: D-18
- date: 2026-12-23
- decision: The Tier D expectation for triclinic boxes becomes the fast tile path; spec and AGENTS.md text are updated, and the force error is tested with a finer PME grid along the third box axis.
- owner_quote: Expect fast path (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Run took the fast path, energy within limit, force 9.87e-4 vs 5e-4", "Grid spacing along c was about 0.133 nm"]
- implemented_by: ["scripts/validation/validate_tier_d_ood.py"]
- status: active
- tags: ["tier-d"]

### D-19: host-path passes count only for checks with no fast-path form
- id: D-19
- date: 2026-12-23
- decision: In Tier D, host-path passes count toward the outcome only for checks that have no fast-path form (CMAP, restraint groups, dU/dlambda). Main energy and force parity must come from the fast path. The result lists which checks were host-only.
- owner_quote: Only those checks (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Those checks cannot run on the fast path today"]
- implemented_by: ["scripts/validation/validate_tier_d_ood.py"]
- status: active
- tags: ["tier-d"]

### D-20: fixed ceiling on the resume force limit
- id: D-20
- date: 2026-12-23
- decision: The D-16 noise-floor limit is capped at 1e-6 of the RMS force.
- owner_quote: 1e-6 of RMS force (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Observed resume error about 2e-7 of RMS force", "A tile-rebuild defect would raise floor and measurement together"]
- implemented_by: ["scripts/validation/_tier_d_ood_regimes.py"]
- status: active
- tags: ["tier-d"]

### D-21: custom-gradient limit is 1e-5 relative L2, gating
- id: D-21
- date: 2026-12-23
- decision: The Tier D custom_vjp check (direct-space gradient against an f64 central difference) gates at 1e-5 relative L2, registered before its first run.
- owner_quote: 1e-5, gating (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Spec 3.4 states no limit", "No value had been measured"]
- implemented_by: ["scripts/validation/_tier_d_ood_regimes.py"]
- status: active
- tags: ["tier-d"]

### D-22: the custom-gradient host pass counts
- id: D-22
- date: 2026-12-23
- decision: Extends D-19. The custom_vjp check is added to the host-only list, so its host pass counts and the result lists it as host-only.
- owner_quote: Yes, add it (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["The check can only run on the host path"]
- implemented_by: ["scripts/validation/validate_tier_d_ood.py"]
- status: active
- tags: ["tier-d"]

### D-23: water comparison and 1vii parity specs approved
- id: D-23
- date: 2026-12-23
- decision: The specs 261223_water-solver-old-vs-new-prereg.md and 261223_parity-diagnostic-ladder.md are approved as written; their queued jobs run as registered.
- owner_quote: Approve both (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Both passed adversarial review and lint; no results existed at approval"]
- implemented_by: [".praxia/docs/specs/261223_water-solver-old-vs-new-prereg.md", ".praxia/docs/specs/261223_parity-diagnostic-ladder.md"]
- status: active
- tags: ["spec"]

### D-24: merge passing fixes and open one draft PR
- id: D-24
- date: 2026-12-23
- decision: Each of the barostat, units and Tier D fixes is merged into the sprint branch once its tests pass; then one draft PR against main. The agent does not merge the PR.
- owner_quote: Merge and draft PR (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["The three fixes were untested on the cluster"]
- implemented_by: []
- status: active
- tags: ["process"]

### D-25: next spec is the DHFR drift run
- id: D-25
- date: 2026-12-23
- decision: Specify a DHFR NVE drift comparison: Horn against reference SHAKE, dt 1.0 and 0.5 fs, paired seeds, saved energies, OpenMM reference. The temperature offset waits (debt 4445).
- owner_quote: Drift on DHFR (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["Drift step-back rev_1cf3d8795fca was HOLD: one seed, no error bars, DHFR untested"]
- implemented_by: []
- status: active
- tags: ["4071"]

### D-26: DHFR drift limits
- id: D-26
- date: 2026-12-23
- decision: DHFR NVE drift run uses a pass band of 0.001 kcal/(mol ns dof), at most 32 seeds, and a force-error gate of 1e-3.
- owner_quote: Accept all three (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["The 0.001 band comes from a gate that assumed smooth force switching, which this run lacks"]
- implemented_by: [".praxia/docs/specs/261223_dhfr-nve-drift.md"]
- status: active
- tags: ["4071", "threshold"]

### D-27: the water comparison governs the default
- id: D-27
- date: 2026-12-23
- decision: If the water comparison and the DHFR run disagree, the water comparison's verdict governs; DHFR is reported beside it. Changing the default still needs owner approval (D-13).
- owner_quote: Water run governs (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["The water comparison uses a 0.005 band, DHFR a 0.001 band"]
- implemented_by: [".praxia/docs/specs/261223_dhfr-nve-drift.md"]
- status: active
- tags: ["4071"]

### D-28: DHFR launches after a clean water run
- id: D-28
- date: 2026-12-23
- decision: Launch DHFR only after the water comparison has finished cleanly, OpenMM reference cells first.
- owner_quote: After a clean water run (Recommended)
- source: AskUserQuestion, 2026-12-23
- premises: ["The sidecar must be committed before anyone opens the water run's drift outputs"]
- implemented_by: []
- status: active
- tags: ["4071"]

### D-29: merge the positions-units fix with one test case unverified
- id: D-29
- date: 2026-12-24
- decision: Merge fix/261222-openmm-positions-units although inference_two_sizes (pure_jax) has never completed; track the hang as debt 4472.
- owner_quote: Merge, track the hang (Recommended)
- source: AskUserQuestion, 2026-12-24
- premises: ["The other water position tests pass", "No run has completed inference_two_sizes; no pre-fix run reached it, so whether the hang predates the fix is unknown"]
- implemented_by: ["36ddd54"]
- status: active
- tags: ["units", "testing"]

- id: D-30
- date: 2026-12-28
- decision: Amend the water solver old-vs-new pre-registration and run every stage, stage 1 included, on source with the SHAKE CPU stall fixed. Thresholds and arms are unchanged.
- owner_quote: Amend, run fixed code (Recommended)
- source: AskUserQuestion, 2026-12-28
- premises: ["S droplet units on CPU did not finish (L40S smoke 34344266; repro 35052468)", "A fori_loop form matched the old SHAKE output to 9e-16", "No S1p S result exists"]
- implemented_by: []
- status: active
- tags: ["water", "prereg"]

- id: D-31
- date: 2026-12-30
- decision: Add PME interpolation order 5 to Prolix, keep order 4 the default, and have the Tier D gate request the same order as its OpenMM reference. The 5e-4 force limit is unchanged.
- owner_quote: Add order 5 support (Recommended)
- source: AskUserQuestion, 2026-12-30
- premises: ["Run 3dbf1a29 (job 35205545) recorded confirmed: the triclinic gap is the order 4 vs 5 difference on one frame and grid", "Prolix rejects pme_order 5", "The cluster OpenMM uses order 5"]
- implemented_by: ["bee564e", "85aad18 (branch feat/261230-pme-order5 at 17bb941; unmerged, GPU tests 35294729 and Tier D 35295415 not yet run)"]
- status: active
- tags: ["pme", "tier-d"]

- id: D-32
- date: 2026-12-30
- decision: Raise the Tier D flat_bottom_force_rel_l2_group_query limit from 1e-6 to 1e-5. No product code change; harmonic force and both restraint energy limits stay at 1e-6. The limit changed after the failing result.
- owner_quote: Raise limit to 1e-5 (Recommended)
- source: AskUserQuestion, 2026-12-30
- premises: ["Run dc0b4a52 recorded both_confirmed: the 1.41e-6 error is float32 rounding over a reference floor of 8.9e-7, on one frame", "A 1e-6 nm anchor shift scores 3.3e-5"]
- implemented_by: ["e6ed955 (branch feat/261230-pme-order5, unmerged; gate not yet rerun)"]
- status: active
- tags: ["tier-d", "limits"]

- id: D-33
- date: 2026-12-30
- decision: The Tier D gate keeps gating PME order 5 and also reports order-4 numbers without pass/fail, so the default order's behaviour stays visible. The default stays 4.
- owner_quote: Report both, gate 5 (Recommended)
- source: AskUserQuestion, 2026-12-30
- premises: ["Three step-back reviews (rev_63ca241d8133, rev_b2e6d5209213, rev_a416e9ecd894) noted the gate tests order 5 while the default is 4"]
- implemented_by: ["d5c4c6e (branch test/261230-tier-d-hardening, unmerged; CPU smoke 35306534 and GPU gate 35307339 not yet run)"]
- status: active
- tags: ["tier-d", "pme"]

- id: D-34
- date: 2026-12-30
- decision: Before the next gate run, add a deliberately broken force control, pin the restraint limits in the wiring check, and justify the D-32 limit from the measured noise floor. Replace the queued rerun 35304372.
- owner_quote: Add all, then rerun (Recommended)
- source: AskUserQuestion, 2026-12-30
- premises: ["The step-back reviews asked for these as exit conditions for the hold"]
- implemented_by: ["d5c4c6e (branch test/261230-tier-d-hardening, unmerged; CPU smoke 35306534 and GPU gate 35307339 not yet run)"]
- status: active
- tags: ["tier-d", "limits"]

Note (2026-12-24, not a decision): `bth sync` does not carry campaigns to Engaging, so equivalents were created
there. Water: 254e7c7b-af69-4fe6-8896-2b38389813af (replaces 7507be9e). Parity ladder:
4c8e9468-eaa2-4c2d-89de-0dfaa6c2ae3a (replaces 38a11f98). The older local ids have no completed runs.
DHFR: 4d45e3a3-3b78-4743-aca2-194fd9ca583b (replaces 993117bb). Use the cluster ids for every later stage (water s12, s3a, s3bcd, aggregate).
