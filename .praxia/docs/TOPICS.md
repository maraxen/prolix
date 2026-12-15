# lever4-sub80us Internal Docs — Topics

> Live docs grouped by topic. Full category index: [INDEX.md](INDEX.md).

## autonomous-loop
- [260615_rr1-differentiation-evidence](research/260615_rr1-differentiation-evidence.md) — [draft] RR1 rebuttal: prolix hetero-batch vs kUPS/jax-md/OpenMM/GROMACS; codebase evidence at bundles.py:113 + planner.py:63

## b1_physics_parity
- [260718_xr-while-carry](specs/260718_xr-while-carry.md) — [draft] Scope a lax.while_loop-backed WhileCarry strategy for xtrax (upstream), motivated by debt 760's neighbor-list carry in prolix's EnsemblePlan inference dispatch
- [260717_b1-connect-existing-engines-scope](decisions/260717_b1-connect-existing-engines-scope.md) — [active] Phase 5 scoping of debt 760 (NL+PME) and 761 (analytical/flash forces) connection work for EnsemblePlan, with concrete technical designs and recommended sequencing
- [260901_nl-bucketing-runtime-tax-single-system-production](research/260901_nl-bucketing-runtime-tax-single-system-production.md) — [draft] Size-bucketing (meant to share compiled programs across differently-shaped systems) inflates neighbor-list capacity K by ~2.1x based on bucket padding, imposing a permanent ~2.7x per-step runtime tax on single-protein production trajectories that have no other shape to share a compile with.

## dhfr_divergence_parity
- [260904_overnight-decisions](daily/260904_overnight-decisions.md) — [draft] Decisions taken without a human gate during the L5 autonomous run on

## epic-audit_xtrax-rewire
- [260710_xtrax-rewire_audit_spec](specs/260710_xtrax-rewire_audit_spec.md) — [draft] Epic audit — XR-EPIC / 260709_xtrax_rewire closeout

## harness-fleet-audit
- [261016_harness-state-snapshot](handoffs/261016_harness-state-snapshot.md) — [active] Verbatim relocation of the sprint-status, epic phase-plan and backlog-priority blocks from the retired root GEMINI.md; a dated snapshot, not a ledger.

## hp4_s71_close
- [260601_hp4-s71-campaign-close](handoffs/260601_hp4-s71-campaign-close.md) — [draft] HP4 §7.1 campaign close

## jax-profiling-optimization-workflow
- [260817_jax-profiling-optimization-workflow](specs/260817_jax-profiling-optimization-workflow.md) — [draft] Layered split (jax-profiling skill for judgment, authored cross-repo in xtrax/agent_assets/skills/ + prolix-local scripts/profiling/ primitives + machine-checked stage/scale validity contract), with bathos scoped to the confirmation loop and the xtrax CODE upstream still deferred behind a named trigger; plus an ordered CPU-first implementation plan ending in one small-system H200 probe and one cross-repo skill-authoring step

## kernel_bottleneck_sprint
- [260901_named-scope-attribution-limits](reference/260901_named-scope-attribution-limits.md) — [draft] Why some prolix named_scope labels never resolve under XLA fusion, preserved from scripts/profiling/trace.py before the xtrax.profiling migration

## p0_parallel_tracks
- [260601_p0-parallel-close](handoffs/260601_p0-parallel-close.md) — [draft] P0 closed: LFMiddle FALSIFIED, NPT KE fix confirmed (b6e5bb9)

## p1a-1d-bonded-analytical-forces
- [260526_p1a-1d-bonded-analytical-forces](specs/260526_p1a-1d-bonded-analytical-forces.md) — [draft] Fixer-executable spec for 5 bonded analytical force functions
- [260526_p1a-1d-bonded-analytical-forces](plans/260526_p1a-1d-bonded-analytical-forces.md) — [draft] expand analytical_forces.py with 5 bonded force functions

## p1a_molecular_bundle
- [260601_p1a-close](handoffs/260601_p1a-close.md) — [complete] P1a MolecularBundle closed + NPT confirmed; next: P2b cross-val harness or Phase 5 thermostat

## p2a-openmm-parity-bonded
- [260526_p2a-openmm-parity-bonded](specs/260526_p2a-openmm-parity-bonded.md) — [draft] Fixer-executable spec with task decomposition and gates
- [260526_p2a-openmm-parity-bonded](plans/260526_p2a-openmm-parity-bonded.md) — [draft] OpenMM parity harness for bonded-only terms on alanine dipeptide
- [260526_p2a-bonded-field-audit](audits/260526_p2a-bonded-field-audit.md) — [complete] PhysicsSystem field-access audit for bonded energy path; extended for P2b nonbonded fields (260527)

## p2b-nonbonded-comparator
- [260527_p2b-nonbonded-comparator](specs/260527_p2b-nonbonded-comparator.md) — [draft]
- [260527_p2b-nonbonded-comparator](plans/260527_p2b-nonbonded-comparator.md) — [draft]
- [260527_p2b-sprint-handoff](handoffs/260527_p2b-sprint-handoff.md) — [complete] P2b sprint handoff

## p2b_crossval_harness
- [260601_p2b-crossval-harness](specs/260601_p2b-crossval-harness.md) — [draft] P2b nonbonded parity leg (f1–f7, already implemented); scope + forward pointers
- [260601_p2b-dynamics-tests](specs/260601_p2b-dynamics-tests.md) — [draft] P2b remaining 5 tasks: NVE/NVT/NPT/shim/kUPS cross-validation (fixer-executable, t1–t5)

## s5_paper_gate
- [260528_sprint5-paper-gate-close](handoffs/260528_sprint5-paper-gate-close.md) — [draft] Sprint 5 paper gate close

## s71_close_complete
- [260601_s71-close-complete](handoffs/260601_s71-close-complete.md) — [draft] S71 campaign close; LFMiddle next

## sprint114_bathos_synthesis
- [260831_stage-2-profiling-sweep-synthesis-full-md-path-matrix-p7-stage2-full-md-production-defaults](research/260831_stage-2-profiling-sweep-synthesis-full-md-path-matrix-p7-stage2-full-md-production-defaults.md) — [draft] Synthesizes 3 open bathos campaigns (#4326): NL vs flash vs dense harness quality + preliminary ranking, a sidecar-schema-mismatch bug that made every p7-stage2 flash-vs-dense sweep run gate-fail regardless of content, and confirmation that full-md-production-defaults was pre-registered but never executed.

## sprint37_paper_preground
- [260614_xtrax-tiling-integration](superpowers/specs/260614_xtrax-tiling-integration.md) — [draft] xtrax.tiling Integration for prolix

## sprint4_p2b_close_plus_71
- [260527_s71-external-comparator-plan](plans/260527_s71-external-comparator-plan.md) — [draft] Sprint 4 Track C: §7.1 external comparator figure decomposition (C1–C7) with user decisions locked

## xtrax-entrypoint-cli-mcp
- [261123_prolix-cli-mcp](specs/261123_prolix-cli-mcp.md) — [complete] Implementation spec for debt #3555: a cisternal-wired prolix CLI and MCP server (src/prolix/agent) exposing seconds-scale operations in-process on CPU and rendering or submitting long runs through myxcel; built on xtrax.agent.

## xtrax_pathc
- [260706_b1-core-md-path-fix](specs/260706_b1-core-md-path-fix.md) — [draft] Prolix core MD-path fix — make MolecularBundle run real proteins (B1 unblock)

## xtrax_rewire
- [260709_xtrax-rewire-epic](specs/260709_xtrax-rewire-epic.md) — [draft] Prolix × xtrax 0.4 rewire epic
