# lever4-sub80us Internal Docs

Superseded and archived docs: [HISTORY.md](HISTORY.md).

## Daily
- [260904_overnight-decisions](daily/260904_overnight-decisions.md) — Decisions taken without a human gate during the L5 autonomous run on
- [260426_sprint5-kups-crossval](daily/260426_sprint5-kups-crossval.md)
- [260426_sprint6-npt-barostat](daily/260426_sprint6-npt-barostat.md)
- [260425_sprint4-temperature-validation](daily/260425_sprint4-temperature-validation.md)
- [260424_calibration-blocked](daily/260424_calibration-blocked.md)
- [260424_efa-eval-harness](daily/260424_efa-eval-harness.md)
- [260424_phase2-validation-results](daily/260424_phase2-validation-results.md)
- [260424_rff-efa-mvp](daily/260424_rff-efa-mvp.md)
- [260424_sprint3-csvr](daily/260424_sprint3-csvr.md)
- [260423_p2-final-report](daily/260423_p2-final-report.md)
- [260423_p2-temperature-validation-results](daily/260423_p2-temperature-validation-results.md)
- [260423_p2c-debug-findings](daily/260423_p2c-debug-findings.md)
- [260423_p2c-final-assessment](daily/260423_p2c-final-assessment.md)
- [260423_p2c-implementation-summary](daily/260423_p2c-implementation-summary.md)
- [260423_phase-2c-resolution](daily/260423_phase-2c-resolution.md)
- [260423_phase2-kickoff](daily/260423_phase2-kickoff.md)
- [260423_v030-phase1-complete](daily/260423_v030-phase1-complete.md)

## Handoffs
- [261016_harness-state-snapshot](handoffs/261016_harness-state-snapshot.md) — Verbatim relocation of the sprint-status, epic phase-plan and backlog-priority blocks from the retired root GEMINI.md; a dated snapshot, not a ledger.
- [260601_hp4-s71-campaign-close](handoffs/260601_hp4-s71-campaign-close.md) — HP4 §7.1 campaign close
- [260601_p0-parallel-close](handoffs/260601_p0-parallel-close.md) — P0 closed: LFMiddle FALSIFIED, NPT KE fix confirmed (b6e5bb9)
- [260601_p1a-close](handoffs/260601_p1a-close.md) — P1a MolecularBundle closed + NPT confirmed; next: P2b cross-val harness or Phase 5 thermostat
- [260601_s71-close-complete](handoffs/260601_s71-close-complete.md) — S71 campaign close; LFMiddle next
- [260528_sprint5-paper-gate-close](handoffs/260528_sprint5-paper-gate-close.md) — Sprint 5 paper gate close
- [260527_p2b-sprint-handoff](handoffs/260527_p2b-sprint-handoff.md) — P2b sprint handoff
- [260526_p2a-1d-sprint-handoff](handoffs/260526_p2a-1d-sprint-handoff.md) — P2a-1d sprint handoff
- [260501_kups-decouple-cluster-smoke](handoffs/260501_kups-decouple-cluster-smoke.md) — kUPS decouple + cluster smoke
- [260423_oracle-critique-handoff-260417](handoffs/260423_oracle-critique-handoff-260417.md) — oracle critique handoff
- [260124_archive-handoff-analysis](handoffs/260124_archive-handoff-analysis.md)

## Plans
- [260527_p2b-nonbonded-comparator](plans/260527_p2b-nonbonded-comparator.md)
- [260527_s71-external-comparator-plan](plans/260527_s71-external-comparator-plan.md) — Sprint 4 Track C: §7.1 external comparator figure decomposition (C1–C7) with user decisions locked
- [260526_p1a-1d-bonded-analytical-forces](plans/260526_p1a-1d-bonded-analytical-forces.md) — expand analytical_forces.py with 5 bonded force functions
- [260526_p2a-openmm-parity-bonded](plans/260526_p2a-openmm-parity-bonded.md) — OpenMM parity harness for bonded-only terms on alanine dipeptide
- [260423_expaloma-plan-critique-final](plans/260423_expaloma-plan-critique-final.md)
- [260423_explicit-solvent-validation-comprehensive](plans/260423_explicit-solvent-validation-comprehensive.md)
- [260423_phase2-next-steps](plans/260423_phase2-next-steps.md)
- [260423_prolix-tip3p-jax-dtype](plans/260423_prolix-tip3p-jax-dtype.md)
- [260423_settle-integration-plan](plans/260423_settle-integration-plan.md)
- [260423_tip3p-residual-bias-closure-v6](plans/260423_tip3p-residual-bias-closure-v6.md)
- [260423_validation-plan-summary](plans/260423_validation-plan-summary.md)
- [260423_week-1-kickoff](plans/260423_week-1-kickoff.md)
- [260415_engaging-protein-benchmarks](plans/260415_engaging-protein-benchmarks.md)
- [260415_explicit-solvent-gaps-and-espaloma-charges](plans/260415_explicit-solvent-gaps-and-espaloma-charges.md)
- [260415_remaining-gap-backlog](plans/260415_remaining-gap-backlog.md)
- [260415_settle-plan-c1](plans/260415_settle-plan-c1.md)
- [260415_settle-plan-c2](plans/260415_settle-plan-c2.md)
- [260415_settle-plan-c3](plans/260415_settle-plan-c3.md)
- [260415_settle-plan-c4](plans/260415_settle-plan-c4.md)
- [260410_explicit-solvent-implementation-plan](plans/260410_explicit-solvent-implementation-plan.md)
- [260410_explicit-solvent-phases-3-4-6-8-9](plans/260410_explicit-solvent-phases-3-4-6-8-9.md)
- [260410_phase4-solvation-implementation-plan](plans/260410_phase4-solvation-implementation-plan.md)

## Specs
- [261210_mtt-effective-resistance-sparse-electrostatics-spike](specs/261210_mtt-effective-resistance-sparse-electrostatics-spike.md) — Falsifiable Stage 0A/1/2 specification testing effective-resistance graph sparsification, neutral-group/control-variate Neyman sampling, and FDT-consistent thermostat/DPD compensation for sparse far-field electrostatics in Prolix, hardened against spectral collapse, diagonal-cancellation blowup, FDT violation, and O(N^2) sampling walls.
- [261123_prolix-cli-mcp](specs/261123_prolix-cli-mcp.md) — Implementation spec for debt #3555: a cisternal-wired prolix CLI and MCP server (src/prolix/agent) exposing seconds-scale operations in-process on CPU and rendering or submitting long runs through myxcel; built on xtrax.agent.
- [261026_epic-knob-governance-and-naurmalade-parity](specs/261026_epic-knob-governance-and-naurmalade-parity.md) — EPIC: Control-Knob Governance (redsox + bathos) & naurmalade Feature Parity
- [260827_nb-parity-1vii-nl-switch-energy-compare](specs/260827_nb-parity-1vii-nl-switch-energy-compare.md) — NB-PARITY-1VII-NL — Prolix NL+switch vs vendored 1vii gold (energy_fn_from_bundle)
- [260824_neighbor-list-config](specs/260824_neighbor-list-config.md) — OpenMM-shaped NonbondedConfig / NL Verlet+LJ-switch; flash tile JAX; vendored OpenMM 8.3.1 gold campaign (Pallas deferred)
- [260820_jax-profiling-skill-DRAFT](specs/260820_jax-profiling-skill-DRAFT.md) — DRAFT source for the xtrax `jax-profiling` skill (not P9; fill §Open after Stage-2 pull → rank → kernel decision)
- [260817_jax-profiling-optimization-workflow](specs/260817_jax-profiling-optimization-workflow.md) — Layered split (jax-profiling skill for judgment, authored cross-repo in xtrax/agent_assets/skills/ + prolix-local scripts/profiling/ primitives + machine-checked stage/scale validity contract), with bathos scoped to the confirmation loop and the xtrax CODE upstream still deferred behind a named trigger; plus an ordered CPU-first implementation plan ending in one small-system H200 probe and one cross-repo skill-authoring step
- [260817_where-should-a-reusable-staged-cpu-synth](specs/260817_where-should-a-reusable-staged-cpu-synth.md)
- [260812_decide-the-fix-approach-for-prolix-backl-2](specs/260812_decide-the-fix-approach-for-prolix-backl-2.md)
- [260812_decide-the-fix-approach-for-prolix-backl](specs/260812_decide-the-fix-approach-for-prolix-backl.md)
- [260812_re-derive-stage-0d-reachability-for-prol](specs/260812_re-derive-stage-0d-reachability-for-prol.md)
- [260718_xr-while-carry](specs/260718_xr-while-carry.md) — Scope a lax.while_loop-backed WhileCarry strategy for xtrax (upstream), motivated by debt 760's neighbor-list carry in prolix's EnsemblePlan inference dispatch
- [260715_b1-nonbonded-parity](specs/260715_b1-nonbonded-parity.md) — B1-NONBONDED-PARITY
- [260715_b1-settle-stack](specs/260715_b1-settle-stack.md) — B1-SETTLE-STACK
- [260713_b1-infer](specs/260713_b1-infer.md) — B1-INFER
- [260713_b1-xtrax-wire](specs/260713_b1-xtrax-wire.md) — B1-XTRAX-WIRE
- [260712_b1-full-shrink-gpu-footprint-profiles-fi](specs/260712_b1-full-shrink-gpu-footprint-profiles-fi.md)
- [260710_hmw-audit-epic-260709-xtrax-rewire-xr-ep](specs/260710_hmw-audit-epic-260709-xtrax-rewire-xr-ep.md)
- [260710_xtrax-rewire_audit_spec](specs/260710_xtrax-rewire_audit_spec.md) — Epic audit — XR-EPIC / 260709_xtrax_rewire closeout
- [260709_prolix-xtrax-0-4-rewire-epic-collapse-du](specs/260709_prolix-xtrax-0-4-rewire-epic-collapse-du.md)
- [260709_xr-a2a3](specs/260709_xr-a2a3.md) — XR-A2A3 — Sprint A exclusions + settle-dt
- [260709_xr-bucket](specs/260709_xr-bucket.md) — XR-BUCKET — tiling #746 bucketing invariant
- [260709_xr-budget](specs/260709_xr-budget.md) — XR-BUDGET — MemoryBudget; drop secondary demotion
- [260709_xr-carry](specs/260709_xr-carry.md) — XR-CARRY
- [260709_xr-dedup](specs/260709_xr-dedup.md) — XR-DEDUP
- [260709_xr-dispatch-multi](specs/260709_xr-dispatch-multi.md) — XR-DISPATCH-MULTI — make_axis_dispatch beyond N_MOLS
- [260709_xr-dispatch](specs/260709_xr-dispatch.md) — XR-DISPATCH — make_axis_dispatch EnsemblePlan
- [260709_xr-fit-flip](specs/260709_xr-fit-flip.md) — XR-FIT-FLIP — fitting onto shared planner
- [260709_xr-kill-fork](specs/260709_xr-kill-fork.md) — XR-KILL-FORK — delete prolix greedy BatchPlanner
- [260709_xr-parity-kups](specs/260709_xr-parity-kups.md) — XR-PARITY-KUPS — kUPS thermostat crossval bathos sidecar
- [260709_xr-parity-omm-protein](specs/260709_xr-parity-omm-protein.md) — XR-PARITY-OMM-PROTEIN — OpenMM vacuum protein confirmatory
- [260709_xr-parity-omm-water](specs/260709_xr-parity-omm-water.md) — XR-PARITY-OMM-WATER — OpenMM TIP3P confirmatory
- [260709_xr-parity-torch](specs/260709_xr-parity-torch.md) — XR-PARITY-TORCH — external_baseline rewire regression
- [260709_xr-pin](specs/260709_xr-pin.md) — XR-PIN — xtrax version floor + CI assert
- [260709_xr-shadow](specs/260709_xr-shadow.md) — XR-SHADOW — fitting↔MD plan equality
- [260709_xr-sink-xtc](specs/260709_xr-sink-xtc.md) — XR-SINK-XTC
- [260709_xr-vacuum-dt](specs/260709_xr-vacuum-dt.md) — XR-VACUUM-DT — vacuum-protein timestep policy
- [260709_xtrax-rewire-epic](specs/260709_xtrax-rewire-epic.md) — Prolix × xtrax 0.4 rewire epic
- [260706_b1-core-md-path-fix](specs/260706_b1-core-md-path-fix.md) — Prolix core MD-path fix — make MolecularBundle run real proteins (B1 unblock)
- [260601_p2b-crossval-harness](specs/260601_p2b-crossval-harness.md) — P2b nonbonded parity leg (f1–f7, already implemented); scope + forward pointers
- [260601_p2b-dynamics-tests](specs/260601_p2b-dynamics-tests.md) — P2b remaining 5 tasks: NVE/NVT/NPT/shim/kUPS cross-validation (fixer-executable, t1–t5)
- [260528_b1-preregistration](specs/260528_b1-preregistration.md)
- [260528_lfmiddle-scope](specs/260528_lfmiddle-scope.md)
- [260527_p2b-nonbonded-comparator](specs/260527_p2b-nonbonded-comparator.md)
- [260526_p1a-1d-bonded-analytical-forces](specs/260526_p1a-1d-bonded-analytical-forces.md) — Fixer-executable spec for 5 bonded analytical force functions
- [260526_p2a-openmm-parity-bonded](specs/260526_p2a-openmm-parity-bonded.md) — Fixer-executable spec with task decomposition and gates
- [260521_bundle-port-spec](specs/260521_bundle-port-spec.md)
- [260423_v030-phase2-validation-spec](specs/260423_v030-phase2-validation-spec.md)

## Manifests

## Actuation Surfaces

## Audits
- [260710_xtrax-rewire_audit_adversarial](audits/260710_xtrax-rewire_audit_adversarial.md)
- [260710_xtrax-rewire_audit_dag](audits/260710_xtrax-rewire_audit_dag.md)
- [260710_xtrax-rewire_next_steps](audits/260710_xtrax-rewire_next_steps.md)
- [260710_xtrax-rewire_triage](audits/260710_xtrax-rewire_triage.md)
- [260710_xtrax-rewire_verify_checklist](audits/260710_xtrax-rewire_verify_checklist.toml) ⚠️ non-standard extension
- [260623_hp2_make_bundle_field_audit](audits/260623_hp2_make_bundle_field_audit.md)
- [260526_p2a-bonded-field-audit](audits/260526_p2a-bonded-field-audit.md) — PhysicsSystem field-access audit for bonded energy path; extended for P2b nonbonded fields (260527)
- [ROLLUP](audits/xr_rewire_challenges/ROLLUP.json)
- [ROLLUP](audits/xr_rewire_challenges/ROLLUP.md)
- [XR-A2A3_challenge_summary](audits/xr_rewire_challenges/XR-A2A3_challenge_summary.json)
- [XR-BUDGET_challenge_summary](audits/xr_rewire_challenges/XR-BUDGET_challenge_summary.json)
- [XR-CARRY_challenge_summary](audits/xr_rewire_challenges/XR-CARRY_challenge_summary.json)
- [XR-DISPATCH_challenge_summary](audits/xr_rewire_challenges/XR-DISPATCH_challenge_summary.json)
- [XR-FIT-FLIP_challenge_summary](audits/xr_rewire_challenges/XR-FIT-FLIP_challenge_summary.json)
- [XR-KILL-FORK_challenge_summary](audits/xr_rewire_challenges/XR-KILL-FORK_challenge_summary.json)
- [XR-PARITY-OMM-WATER_challenge_summary](audits/xr_rewire_challenges/XR-PARITY-OMM-WATER_challenge_summary.json)
- [XR-PIN_challenge_summary](audits/xr_rewire_challenges/XR-PIN_challenge_summary.json)
- [XR-SHADOW_challenge_summary](audits/xr_rewire_challenges/XR-SHADOW_challenge_summary.json)
- [praxia_id_map](audits/xr_rewire_challenges/praxia_id_map.json)

## Research
- [261210_acemd-engine-audit](research/261210_acemd-engine-audit.md) — Audit of Acellera's AI-written MIT-licensed GPU MD engine (reference-2, commit bbb8729), separating silent Hamiltonian truncation and benchmark-overfitted dispatch guards from genuine BCC mesh, role-split pair list, Tensor-Core screening, and CUDA graph insights, plus verifier-hardening lessons for Prolix and Bathos.
- [260901_nl-bucketing-runtime-tax-single-system-production](research/260901_nl-bucketing-runtime-tax-single-system-production.md) — Size-bucketing (meant to share compiled programs across differently-shaped systems) inflates neighbor-list capacity K by ~2.1x based on bucket padding, imposing a permanent ~2.7x per-step runtime tax on single-protein production trajectories that have no other shape to share a compile with.
- [260831_stage-2-profiling-sweep-synthesis-full-md-path-matrix-p7-stage2-full-md-production-defaults](research/260831_stage-2-profiling-sweep-synthesis-full-md-path-matrix-p7-stage2-full-md-production-defaults.md) — Synthesizes 3 open bathos campaigns (#4326): NL vs flash vs dense harness quality + preliminary ranking, a sidecar-schema-mismatch bug that made every p7-stage2 flash-vs-dense sweep run gate-fail regardless of content, and confirmation that full-md-production-defaults was pre-registered but never executed.
- [260710_xtrax-rewire-epic-closeout-audit](research/260710_xtrax-rewire-epic-closeout-audit.md)
- [260710_xtrax-rewire_audit](research/260710_xtrax-rewire_audit.md)
- [260710_xtrax-rewire_postmortem](research/260710_xtrax-rewire_postmortem.md)
- [260709_xr-a2a3-a3-vacuum-dt](research/260709_xr-a2a3-a3-vacuum-dt.md) — XR-A2A3 A3 — vacuum-protein settle-dt root cause
- [260615_claim1-hetero-batch-precedent](research/260615_claim1-hetero-batch-precedent.md) — DR-claim1-1 heterogeneous-batched MD precedent scan — §Related Work + RR1 rebuttal + §7.1 positioning
- [260615_rr1-differentiation-evidence](research/260615_rr1-differentiation-evidence.md) — RR1 rebuttal: prolix hetero-batch vs kUPS/jax-md/OpenMM/GROMACS; codebase evidence at bundles.py:113 + planner.py:63
- [260615_rr7-differentiability-evidence](research/260615_rr7-differentiability-evidence.md) — RR7 reviewer rebuttal evidence — differentiability × hetero-batch = S71 novelty; D1/D2 S1 test synthesis
- [260612_p5-dt1fs-size-crossover](research/260612_p5-dt1fs-size-crossover.md) — dt=1fs warm bias is translational finite-size; crossover N*≈16
- [260603_p5-rstep-liquid-density-rootcause](research/260603_p5-rstep-liquid-density-rootcause.md) — P5 R-step PBC min-image + Horn quaternion SETTLE fix
- [260423_cycle49](research/260423_cycle49.md)
- [260423_cycle51](research/260423_cycle51.md)
- [260423_cycle84](research/260423_cycle84.md)
- [260423_explicit-solvent-validation-recon-260416](research/260423_explicit-solvent-validation-recon-260416.md)
- [260124_agent-collaboration](research/260124_agent-collaboration.md)
- [260124_agent-memory](research/260124_agent-memory.md)
- [260124_batch-api](research/260124_batch-api.md)
- [260124_cli-dispatch-analysis](research/260124_cli-dispatch-analysis.md)
- [260124_cost-tracking](research/260124_cost-tracking.md)
- [260124_dispatch-maintenance-feature](research/260124_dispatch-maintenance-feature.md)
- [260124_dispatch-retry](research/260124_dispatch-retry.md)
- [260124_gemini-cli-headless](research/260124_gemini-cli-headless.md)
- [260124_maintenance-prompt-library](research/260124_maintenance-prompt-library.md)
- [260124_matrix-ops-analysis](research/260124_matrix-ops-analysis.md)
- [260124_mcp-server-spec](research/260124_mcp-server-spec.md)
- [260124_prompt-versioning](research/260124_prompt-versioning.md)
- [260124_refresh-context-feature](research/260124_refresh-context-feature.md)
- [260124_rmcp-multi-module-tools-report](research/260124_rmcp-multi-module-tools-report.md)
- [260124_rmcp-multi-module-tools](research/260124_rmcp-multi-module-tools.md)
- [260124_rust-mcp-options](research/260124_rust-mcp-options.md)
- [260124_skill-loading-analysis](research/260124_skill-loading-analysis.md)
- [260124_tags-feature](research/260124_tags-feature.md)
- [260124_task-system-analysis](research/260124_task-system-analysis.md)

## Decisions
- [260824_adr-006-pallas-pme-spline](decisions/260824_adr-006-pallas-pme-spline.md) — ADR 006: atom-parallel Pallas SPME spread/gather (**deferred** 2026-08-24 until high-level JAX bottlenecks on implicit/explicit paths are exhausted; XLA stencil remains production)
- [260717_b1-connect-existing-engines-scope](decisions/260717_b1-connect-existing-engines-scope.md) — Phase 5 scoping of debt 760 (NL+PME) and 761 (analytical/flash forces) connection work for EnsemblePlan, with concrete technical designs and recommended sequencing
- [260501_adr-001-kups-prolix-potential-eval](decisions/260501_adr-001-kups-prolix-potential-eval.md)
- [260501_adr-002-neighbor-list-invalidation](decisions/260501_adr-002-neighbor-list-invalidation.md)
- [260501_adr-003-shard-map-donation-evaluation](decisions/260501_adr-003-shard-map-donation-evaluation.md)
- [260501_adr-005-integrator-refactoring-revised-v2](decisions/260501_adr-005-integrator-refactoring-revised-v2.md)
- [260501_adr-005-integrator-refactoring](decisions/260501_adr-005-integrator-refactoring.md)
- [260423_release-decision-v10](decisions/260423_release-decision-v10.md)
- [260423_tip3p-ke-x64-rerun-decision](decisions/260423_tip3p-ke-x64-rerun-decision.md)

## Preregistration

## Reference
- [261026_main_vs_b1full_trial_merge](reference/261026_main_vs_b1full_trial_merge.md)
- [261025_import_architecture_hardening](reference/261025_import_architecture_hardening.md)
- [261024_pallas_vs_xla_scaling_results](reference/261024_pallas_vs_xla_scaling_results.md)
- [261023_xtrax_composition_and_pallas_optimization_guide](reference/261023_xtrax_composition_and_pallas_optimization_guide.md)
- [261007_batched-production-simulations](reference/261007_batched-production-simulations.md) — Cold-start LangevinState initialization for batched_produce, moved verbatim from CLAUDE.md.
- [261007_bathos-anti-patterns](reference/261007_bathos-anti-patterns.md) — bathos provenance failures and the fix for each, moved verbatim from CLAUDE.md.
- [261007_bathos-query-patterns](reference/261007_bathos-query-patterns.md) — bathos sql, campaign review, and compact commands, moved verbatim from CLAUDE.md.
- [261007_cluster-common-commands](reference/261007_cluster-common-commands.md) — Engaging cluster login, workspace sync, submit, and queue commands moved verbatim from CLAUDE.md.
- [261007_phase2-background](reference/261007_phase2-background.md) — Explicit-solvent temperature-control approaches investigated in Phase 2, moved verbatim from CLAUDE.md.
- [261007_phase2-dt-cap](reference/261007_phase2-dt-cap.md) — SETTLE-thermostat kinetic-energy feedback explanation and the production-scale dt lift, moved verbatim from CLAUDE.md.
- [261007_phase2-files-affected](reference/261007_phase2-files-affected.md) — Per-file inventory for the explicit-solvent integrator, moved verbatim from CLAUDE.md.
- [261007_phase2-production-usage](reference/261007_phase2-production-usage.md) — NVT and NPT call patterns for settle_langevin and settle_csvr_npt, moved verbatim from CLAUDE.md.
- [261007_phase2-references](reference/261007_phase2-references.md) — SETTLE and stochastic cell rescaling citations, moved verbatim from CLAUDE.md.
- [261007_project-state-snapshot](reference/261007_project-state-snapshot.md) — Verbatim relocation of CLAUDE.md blocks that record sprint status, release history, roadmap plans, and dated campaign results.
- [261007_testing-and-validation](reference/261007_testing-and-validation.md) — Pytest command catalog and CI JSON report queries moved verbatim from CLAUDE.md.
- [260901_named-scope-attribution-limits](reference/260901_named-scope-attribution-limits.md) — Why some prolix named_scope labels never resolve under XLA fusion, preserved from scripts/profiling/trace.py before the xtrax.profiling migration
- [260415_explicit-solvent-runbook](reference/260415_explicit-solvent-runbook.md)
- [230912_dmff](reference/230912_dmff.md) — DMFF: An Open-Source Automatic Differentiable Platform for Molecular Force Field Development and MD Simulation — Wang, Li, Yang et al., JCTC, 2023
- [221107_espaloma](reference/221107_espaloma.md) — End-to-End Differentiable Construction of Molecular Mechanics Force Fields — Wang et al., Chemical Science, 2022; espaloma-0.3.0 Takaba et al., Chemical Science, 2024
- [210401_torchmd](reference/210401_torchmd.md) — TorchMD: A Deep Learning Framework for Molecular Simulations — Doerr, Majewski, Pérez et al., JCTC, 2021

## Roadmaps

### prolix
- [260515_prolix-strategic-roadmap](roadmaps/prolix/260515_prolix-strategic-roadmap.md)
- [260430_v1-1-roadmap](roadmaps/prolix/260430_v1-1-roadmap.md)
- [260423_production-roadmap](roadmaps/prolix/260423_production-roadmap.md)

## Archive

## Misc
- [260522_index](misc/260522_index.md)
- [260505_sprint12-final-plan-v3](misc/260505_sprint12-final-plan-v3.md)
- [260505_sprint12-final-plan](misc/260505_sprint12-final-plan.md)
- [260501_cluster-config](misc/260501_cluster-config.md)
- [260501_local-smoke-nojit](misc/260501_local-smoke-nojit.md)
- [260501_scanjit-smoke](misc/260501_scanjit-smoke.md)
- [260501_smoke-step2-report](misc/260501_smoke-step2-report.md)
- [260501_sprint-b-hypotheses](misc/260501_sprint-b-hypotheses.md)
- [260501_sprint-b-oracle-brief](misc/260501_sprint-b-oracle-brief.md)
- [260501_sprint-b-step1-execution](misc/260501_sprint-b-step1-execution.md)
- [260501_sprint-b-step1-rationale](misc/260501_sprint-b-step1-rationale.md)
- [260501_sprint-b-step1-report-template](misc/260501_sprint-b-step1-report-template.md)
- [260501_sprint-b-step2-constraint-impulse-report-template](misc/260501_sprint-b-step2-constraint-impulse-report-template.md)
- [260501_sprint-b-step2-constraint-impulse-report](misc/260501_sprint-b-step2-constraint-impulse-report.md)
- [260501_step2-single-smoke](misc/260501_step2-single-smoke.md)
- [260426_untitled](misc/260426_untitled.md)
- [260423_30-critique](misc/260423_30-critique.md)
- [260423_35th-critique](misc/260423_35th-critique.md)
- [260423_54-critique](misc/260423_54-critique.md)
- [260423_66th-critique](misc/260423_66th-critique.md)
- [260423_67th-critique](misc/260423_67th-critique.md)
- [260423_critique-052](misc/260423_critique-052.md)
- [260423_critique-13](misc/260423_critique-13.md)
- [260423_critique-14](misc/260423_critique-14.md)
- [260423_critique-15](misc/260423_critique-15.md)
- [260423_critique-26](misc/260423_critique-26.md)
- [260423_critique-29](misc/260423_critique-29.md)
- [260423_critique-36](misc/260423_critique-36.md)
- [260423_critique-37](misc/260423_critique-37.md)
- [260423_critique-53](misc/260423_critique-53.md)
- [260423_critique-55](misc/260423_critique-55.md)
- [260423_critique-57](misc/260423_critique-57.md)
- [260423_critique-59](misc/260423_critique-59.md)
- [260423_critique-65](misc/260423_critique-65.md)
- [260423_critique-69](misc/260423_critique-69.md)
- [260423_critique-72-1](misc/260423_critique-72-1.md)
- [260423_critique-72](misc/260423_critique-72.md)
- [260423_critique-75](misc/260423_critique-75.md)
- [260423_critique-82](misc/260423_critique-82.md)
- [260423_critique-83](misc/260423_critique-83.md)
- [260423_cycle-27](misc/260423_cycle-27.md)
- [260423_cycle-4-report](misc/260423_cycle-4-report.md)
- [260423_cycle-40-oracle-critique](misc/260423_cycle-40-oracle-critique.md)
- [260423_cycle-5-oracle-critique](misc/260423_cycle-5-oracle-critique.md)
- [260423_cycle-6-oracle-critique](misc/260423_cycle-6-oracle-critique.md)
- [260423_cycle-62](misc/260423_cycle-62.md)
- [260423_cycle-81](misc/260423_cycle-81.md)
- [260423_cycle-9-oracle-critique](misc/260423_cycle-9-oracle-critique.md)
- [260423_executive-summary](misc/260423_executive-summary.md)
- [260423_l2-dynamics-protocol](misc/260423_l2-dynamics-protocol.md)
- [260423_l3-observables-protocol](misc/260423_l3-observables-protocol.md)
- [260423_nose-hoover-implementation-status](misc/260423_nose-hoover-implementation-status.md)
- [260423_oracle-critique-1](misc/260423_oracle-critique-1.md)
- [260423_oracle-critique-2-explicit-solvent-validation](misc/260423_oracle-critique-2-explicit-solvent-validation.md)
- [260423_oracle-critique-21](misc/260423_oracle-critique-21.md)
- [260423_oracle-critique-3-explicit-solvent-validation](misc/260423_oracle-critique-3-explicit-solvent-validation.md)
- [260423_oracle-critique-46](misc/260423_oracle-critique-46.md)
- [260423_oracle-critique-80](misc/260423_oracle-critique-80.md)
- [260423_oracle-critique-83](misc/260423_oracle-critique-83.md)
- [260423_oracle-critique-84](misc/260423_oracle-critique-84.md)
- [260423_oracle-critique-85-1](misc/260423_oracle-critique-85-1.md)
- [260423_oracle-critique-85](misc/260423_oracle-critique-85.md)
- [260423_oracle-critique-86](misc/260423_oracle-critique-86.md)
- [260423_oracle-critique-87](misc/260423_oracle-critique-87.md)
- [260423_oracle-critique-88](misc/260423_oracle-critique-88.md)
- [260423_oracle-critique-89](misc/260423_oracle-critique-89.md)
- [260423_oracle-critique-90](misc/260423_oracle-critique-90.md)
- [260423_oracle-critique-cycle-3](misc/260423_oracle-critique-cycle-3.md)
- [260423_oracle-critique-cycle-78](misc/260423_oracle-critique-cycle-78.md)
- [260423_oracle-critique](misc/260423_oracle-critique.md)
- [260423_phase-2c-investigation-report](misc/260423_phase-2c-investigation-report.md)
- [260423_release-next-steps](misc/260423_release-next-steps.md)
- [260423_release-summary](misc/260423_release-summary.md)
- [260423_revisions-c1-to-c2](misc/260423_revisions-c1-to-c2.md)
- [260423_tip3p-benchmark-policy](misc/260423_tip3p-benchmark-policy.md)
- [260423_tip3p-epic-c-hypotheses](misc/260423_tip3p-epic-c-hypotheses.md)
- [260423_tip3p-p2a-b2-e2e](misc/260423_tip3p-p2a-b2-e2e.md)
- [260423_untitled-1](misc/260423_untitled-1.md)
- [260423_untitled-10](misc/260423_untitled-10.md)
- [260423_untitled-11](misc/260423_untitled-11.md)
- [260423_untitled-12](misc/260423_untitled-12.md)
- [260423_untitled-13](misc/260423_untitled-13.md)
- [260423_untitled-14](misc/260423_untitled-14.md)
- [260423_untitled-15](misc/260423_untitled-15.md)
- [260423_untitled-16](misc/260423_untitled-16.md)
- [260423_untitled-17](misc/260423_untitled-17.md)
- [260423_untitled-18](misc/260423_untitled-18.md)
- [260423_untitled-2](misc/260423_untitled-2.md)
- [260423_untitled-3](misc/260423_untitled-3.md)
- [260423_untitled-4](misc/260423_untitled-4.md)
- [260423_untitled-5](misc/260423_untitled-5.md)
- [260423_untitled-6](misc/260423_untitled-6.md)
- [260423_untitled-7](misc/260423_untitled-7.md)
- [260423_untitled-8](misc/260423_untitled-8.md)
- [260423_untitled-9](misc/260423_untitled-9.md)
- [260423_untitled](misc/260423_untitled.md)
- [260423_v030-phase1-risk-assessment](misc/260423_v030-phase1-risk-assessment.md)
- [260423_v030-phase1-theory](misc/260423_v030-phase1-theory.md)
- [260423_v1-0-release-approved](misc/260423_v1-0-release-approved.md)
- [260415_explicit-solvent-benchmarks](misc/260415_explicit-solvent-benchmarks.md)
- [260415_explicit-solvent-parity-and-benchmark-requirements](misc/260415_explicit-solvent-parity-and-benchmark-requirements.md)
- [260415_openmm-comparison-protocol](misc/260415_openmm-comparison-protocol.md)
- [260415_spatial-sorting-profile-gate](misc/260415_spatial-sorting-profile-gate.md)
- [260415_untitled-1](misc/260415_untitled-1.md)
- [260415_untitled](misc/260415_untitled.md)
- [260410_current-implementation](misc/260410_current-implementation.md)
- [260410_energy-accumulation-precision](misc/260410_energy-accumulation-precision.md)
- [260410_ewald-boundary-conditions](misc/260410_ewald-boundary-conditions.md)
- [260410_explicit-solvent-architecture](misc/260410_explicit-solvent-architecture.md)
- [260410_explicit-solvent-progress](misc/260410_explicit-solvent-progress.md)
- [260410_gpu-optimization-strategies](misc/260410_gpu-optimization-strategies.md)
- [260410_notes](misc/260410_notes.md)
- [260410_phase4-solvation-full-outputs](misc/260410_phase4-solvation-full-outputs.md)
- [260410_phase4-solvation-queries](misc/260410_phase4-solvation-queries.md)
- [260410_phase4-solvation-synthesis](misc/260410_phase4-solvation-synthesis.md)
- [260124_general](misc/260124_general.md)
- [260124_html-css](misc/260124_html-css.md)
- [260124_javascript](misc/260124_javascript.md)
- [260124_python](misc/260124_python.md)
- [260124_typescript](misc/260124_typescript.md)
- [251204_api](misc/251204_api.md)
- [251204_examples](misc/251204_examples.md)
- [251204_index](misc/251204_index.md)
- [251204_untitled](misc/251204_untitled.md)

## Superpowers
> Skill outputs live in `.praxia/docs/superpowers/plans/` and `.praxia/docs/superpowers/specs/.
- [plans](superpowers/plans/) — brainstorming + writing-plans outputs
- [specs](superpowers/specs/) — specification outputs

