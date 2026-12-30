---
title: Master Backlog DAG, Critical Path & Publication Roadmap — Prolix Lever 4 Sub-80µs, Governance & Multi-Engine Release
description: Coalesced execution DAG across Waves 0–4 unifying anti-gaming validation (Spec 1), KnobSurface/API behavioral validation (Spec 2), dual-track CUDA FFI + Pallas optimization (#4018–#4022, baoab_fltflt_cuda.cu, Blackwell sm_120, #7219 kill), bathos confirmatory campaigns, PyPI/RTD release, and maraxiom publication panels 1–4, with a complete machine-ready Praxia filing manifest.
status: final
date: '261211'
sources: '.praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md; .praxia/docs/specs/261211_api-control-knobs-and-behavioral-validation-spec.md; .praxia/docs/specs/261211_dual-track-kernels-and-remaining-gaps-spec.md; .praxia/docs/specs/261210_decoupled-rc-elec-water-h-tiles-4018.md; .praxia/docs/specs/261210_track-b4-multistream-cuda-overlap-4021.md; .praxia/docs/research/261210_acemd-engine-audit.md; tests/physics/test_applied_force_sin2_parity.py; pyproject.toml; .github/workflows/publish.yml; .readthedocs.yaml; .gitmodules; scripts/slurm/_bth_env.sh; scripts/slurm/run_kernel_opt_loop.slurm'
---

# Prolix Master Backlog DAG & Publication Roadmap (`final`)

## 1. Executive Overview & Coalescence Principles

This master specification synthesizes **Spec 1** (Anti-Gaming Parity, Tiers A–D, Multi-Engine Protocol, & `bathos`/`maraxiom` Governance), **Spec 2** (Unified `KnobSurface`, Configurable Cutoffs/Precision/Fail-Closed Dispatch, & Behavioral Validation), **Spec 3** (Dual-Track CUDA FFI + Pallas/JAX Architecture & Remaining Gaps), **`#4018`** (Decoupled `rc_elec < rc_lj`, Water-H Tiles, & 3-Class Predictive Skin), and **`#4021`** (Track B4 Multi-Stream `Direct || SPME || Bonded` + Guarded Device Rebuilds) into one dependency-ordered execution graph across **Waves 0–4**.

### 1.1 Coalescence Principles

1. **Zero-Approximation Hamiltonian First**: Waves 0–1 lock exact constants (`COULOMB_CONSTANT = 332.06371329919216`, CODATA `BAR_PER_AKMA_PRESSURE = 69476.95457`), preserve `cutoff_lj = 9.0 Å` (`cutoff_angstrom: float | None = None`, `switch_width = 0.0`), root-cause the **`-0.10 kcal/(mol·ns·dof)`** NVE drain, fix per-step `_rm_cmm` (`ensemble_plan.py:2184-2201`), and split Tier A0 (`<= 5e-4`) vs Tier A1 (`ord3`/coarse) before any sub-80 µs kernel tuning lands.
2. **Contract-Synchronized API & `redsox` Governance**: Wave 1 promotes `ProlixOpenMMConfig.use_pallas`/`use_pallas_pme` to `bool | None = None` (`44 -> 49` fields), deprecates `_DefaultFloat`, wires `backend` + `accumulator_mode` + `cutoff_elec` fail-closed across `EnsemblePlan`, `ProlixContext`, `ProlixBatchSimulation`, and `prolix.export` (`make_energy_fn_pure`), and executes the atomic 6-file `redsox` U1/U5 remediation + behavioral sensitivity matrix (`NC-KB-1..5`) so AST reachability matches runtime reality.
3. **Dual-Track Kernel Parity (`CUDA FFI` || `Pallas/JAX`)**: Wave 2 lands `#4018` and `#4021` on both tracks without duplicating Hamiltonian math — `WarpCoulombOnlyTilePairsKernel` + `prolix_explicit_forces_fused_f32` + `bonded_cuda.cu` + 18-buffer/dual-offset `skin_rebuild_cuda.cu` + `CachedSpmePlan` LRU eviction + `--ftz=false` `baoab_fltflt_cuda.cu` on Track A, paired with `@jax.custom_vjp` `nondiff_argnums=range(15, 45)` + `in_export_context()` `CHUNK_MASK_HAS_LJ` + StableHLO portability on Track B.
4. **Falsification Before Complexity, Serialized on Engaging 1-GPU Slots**: Every Engaging GPU wave obeys `--nice=5000`, 1-GPU serialization (`--gres=gpu:*:1` + `CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"`), command-buffer `XLA_FLAGS`, and `openmm_cuda_guard.py`. `#7219` (MTT sparse far-field) is closed as a **Stage 0A Hard Kill** in Wave 0; P2 spikes `#4019` and `#4020` execute only in Wave 3 after `#4018` + `#4021` establish the post-overlap baseline.
5. **Pre-Registered `bathos` Campaigns to `maraxiom` Publication Bundle**: Every benchmark and validation script runs through hardened `.bth.toml` DuckDB SQL gates (`--mode confirmatory` in Waves 3–4, `C+1..C+2` and `C-1..C-8` controls active), feeding verified `artifact_sha256` digests and `BaselineParityDeclaration` records into `maraxiom` Panels 1–4 alongside Python `3.13` PyPI/CUDA wheel and `sphinx-build -W` RTD releases.

### 1.2 Explicit Reconciliation of Existing Praxia Items (14 Open Debts + 1 Kill)

| Existing ID | Priority | Wave | Disposition | Coalesced Scope in Master DAG |
| :--- | :---: | :---: | :--- | :--- |
| **`#7219`** | `P2` | Wave 0 | `resolve_or_kill` | **Hard Kill (`falsified_all_sparse`)** per job `32554135` (`outputs/experiments/mtt_stage0a/mtt_stage0a_results.json`, `any_mtt_passed_stage0a=false`); halt sparse MD electrostatics and redirect `mtt_logdet.py` to `idea-103` QEq/allosteric graphs. |
| **`#4022`** | `P2` | Wave 0 | `update_existing` | Fix `rmsd_12 = 2.90e-2` Velocity-Verlet vs OpenMM `VerletIntegrator` Leapfrog time-dependent `F_ext` phase offset (job `32657790` passed 5/6) and extend `tests/physics/test_applied_force_sin2_parity.py:721` from CPU `Reference` + `use_pallas=False` to `openmm_cuda_guard`, `EnsemblePlan`, `ProlixContext`, and `backend="cuda_ffi"`. |
| **`#2799`** | `P2` | Wave 0 | `resolve_or_kill` | Close as superseded after `git rm third_party/euclidean_fast_attention` (clearing `.gitmodules` + `13.5m` `cisternal` NFS hashing) + CI uninitialized-submodule gate + `uv tool install 'prolix @ git+...'` smoke test. |
| **`#3153`** | `P2` | Wave 0 | `update_existing` | Unblock PyPI/packaging dependencies (`pyproject.toml` non-prerelease `proxide>=0.1.0`, `xtrax`, PyPI `openmmtools`, `publish.yml` Python `3.13` & CUDA wheel strategy). |
| **`#3279`** | `P2` | Wave 0 | `update_existing` | Complete `XR-KILL-FORK` repository/fork cleanup and merge-boundary hygiene ahead of `feat/lever4-sub80us -> main`. |
| **`#3972`** | `P2` | Wave 0 | `update_existing` | Reconcile open `P2` debt from live Praxia tracker during Wave 0 triage before `feat/lever4-sub80us` merge gate (details not present in pre-Dec-10 `.jsonl` snapshot; verify title/scope in live `praxia_core` at filing). |
| **`#3601`** | `P3` | Wave 0 | `update_existing` | Reconcile open `P3` debt from live Praxia tracker during Wave 0 triage / Wave 4 docs-release polish (verify title/scope in live `praxia_core` at filing). |
| **`#1170`** | `P3` | Wave 1 | `update_existing` | Pad `cmap_energy_grids` to `mb` (not `cb`), unify 5/8-col CMAP layout in `src/prolix/physics/system.py:1203-1230, 1393-1404`, and validate `solvate_protein_to_bundle(1UAO)` OpenMM CMAP parity. |
| **`#4018`** | `P1` | Wave 2 | `update_existing` | Implement decoupled `cutoff_elec < cutoff_lj`, 2-bucket `eps == 0` bit-30 spatial sort + `CHUNK_MASK_HAS_LJ`, low-register `WarpCoulombOnlyTilePairsKernel`, host `compute_openmm_pme_params`/`compute_prolate_p1_grid_dims` recalibration, and 3-class predictive skin (`k_safe`, `chunk_k_max=40`). |
| **`#4021`** | `P1` | Wave 2 | `update_existing` | Implement Track B4 `prolix_explicit_forces_fused_f32` (`Direct || SPME || Bonded`), `bonded_cuda.cu`, header-only `cuda_kernels.cuh`, `d_e_spme`/`d_e_bnd` zeroing, and `prolix_morton_skin_rebuild_guarded_f32` (18-buffer alias + dual `d_begin_offsets[B]`/`d_end_offsets[B]` CUB sort). |
| **`#4019`** | `P2` | Wave 3 | `update_existing` | Execute gated Stage 0 falsification (`lever4-4019-stage0`) for BCC 2-coset mesh + subwarp FFT inside `#4021` `stream_spme` (`G1` `<= 5e-4` & NPT `±0.5%`, `G2` `>113 Å`, `G3` `>= 1.25x` SPME & `>= 5%` E2E, else KILL). |
| **`#4020`** | `P2` | Wave 3 | `update_existing` | Execute gated Stage 0 falsification (`lever4-4020-stage0`) for `sm_80+` FP16 Tensor-Core tile screening (`G1` `0` FN incl. adversarial corner-AABB `r_cut + skin - 1e-4`, `G2` `<= 1.05x` FP, `G3` `>= 1.5 µs/step`, else KILL). |
| **`#567`** | `P3` | Wave 3 | `update_existing` | Wire `dispatch_n_atoms` (`src/prolix/api/ensemble_dispatch.py:157`) to multi-axis `N_REPLICAS`/`N_TEMPERATURES` or explicitly scope it to `FittingPlan` without dead dispatch code. |
| **`#832`** | `P3` | Wave 3 | `update_existing` | Verify `pme.py` `_spme_bwd` `jax_enable_x64=True` cotangent dtype fix holds end-to-end once `#835` closes. |
| **`#835`** | `P3` | Wave 3 | `update_existing` | Propagate `work_dtype = positions.dtype` across all `float32`-hardcoded sites in `src/prolix/physics/flash_explicit.py:148-415` and gate with an `x64` VJP parity test. |

---

## 2. Master Mermaid DAG (`flowchart TD`)

All wave transitions, the **`feat/lever4-sub80us -> main` merge gate**, and the **Engaging 1-GPU serialization lane** (`--nice=5000`, `--gres=gpu:*:1`, `CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"`) are represented below with quoted labels so Mermaid renders without syntax errors.

```mermaid
flowchart TD
    subgraph W0["Wave 0 — Branch Wrap-Up, Kill Record & Infra Unblocks"]
        w0_7219["EXIST-7219: Kill MTT Stage 0A (#7219, job 32554135)"]
        w0_2799["EXIST-2799: Remove euclidean_fast_attention gitlink (#2799)"]
        w0_4022["EXIST-4022: Fix sin^2 Leapfrog/Verlet phase + GPU parity (#4022)"]
        w0_triage["EXIST-3153/3279/3972/3601: Triage & Packaging Pins"]
        w0_slurm["W0-SLURM-HYGIENE: Engaging --nice=5000 + 1-GPU + XLA_FLAGS"]
        w0_bth["W0-BATHOS-SIDECARS: Harden 5+3 .bth.toml SQL gates + git_sha"]
        w0_ci["W0-CI-RTD-PUBLISH: publish.yml Py3.13 + .readthedocs.yaml + sphinx -W"]
        w0_merge["W0-BRANCH-MERGE: Quarantine Legacy JSONs & Merge feat/lever4-sub80us -> main"]

        w0_7219 --> w0_merge
        w0_2799 --> w0_merge
        w0_4022 --> w0_merge
        w0_triage --> w0_merge
        w0_slurm --> w0_merge
        w0_bth --> w0_merge
        w0_ci --> w0_merge
    end

    subgraph W1["Wave 1 — Physics Correctness, Cutoffs & Knob Governance"]
        w1_coul["W1-COULOMB-CUTOFF-FIX: Fix _coulomb_energy_masked PME cutoff"]
        w1_nve["W1-NVE-DRAIN-FIX: Fix -0.10 NVE drain + per-step _rm_cmm + 9a_ewald_60"]
        w1_knobs["W1-KNOB-DEFAULTS-UNITS: bool|None, cutoff None, sw=0, no _DefaultFloat, 69476.95457"]
        w1_dispatch["W1-FAILCLOSED-DISPATCH: Wire backend, accumulator_mode, cutoff_elec, Ctx/BatchSim"]
        w1_export["W1-EXPORT-PURE-PARITY: Fix make_energy_fn_pure + export_langevin_step + num_stages=1"]
        w1_redsox["W1-REDSOX-BEHAVIORAL: Atomic 6-file redsox sync + NC-KB-1..5 sensitivity matrix"]
        w1_tiera["W1-TIER-A-DECOMP: 2-Context OpenMM per-term + Tier A0/A1 + #4027 + C-1..C-7"]
        w1_ablation["W1-PALLAS-ABLATION: 2x2x2 Pure-Pallas +0.026 ms/rep ablation (GPU Slot)"]
        w1_assets["W1-PROXIDE-ASSETS & EXIST-1170: Fix 12 proxide paths + CMAP mb padding (#1170)"]

        w0_merge --> w1_coul
        w0_merge --> w1_nve
        w0_merge --> w1_knobs
        w0_merge --> w1_assets
        w1_knobs --> w1_dispatch
        w1_coul --> w1_export
        w1_knobs --> w1_export
        w1_dispatch --> w1_redsox
        w1_export --> w1_redsox
        w1_nve --> w1_tiera
        w1_dispatch --> w1_tiera
        w1_nve --> w1_ablation
    end

    subgraph W2["Wave 2 — Dual-Track Core Speed (#4018, #4021, fltflt CUDA, Blackwell)"]
        w2_cache["W2-FFI-CACHE-HYGIENE: CachedSpmePlan LRU + prolix_ffi_release_caches"]
        w2_4018["EXIST-4018: rc_elec < rc_lj + WarpCoulombOnly + 3-class skin (#4018)"]
        w2_4018_vjp["W2-4018-PALLAS-VJP-EXPORT: nondiff_argnums + in_export_context + k_safe Pallas"]
        w2_4021["EXIST-4021: Direct||SPME||Bonded + bonded_cuda + 18-buf CUB rebuild (#4021)"]
        w2_fltflt["W2-BAOAB-FLTFLT-CUDA: baoab_fltflt_cuda --ftz=false + TwoSum control"]
        w2_bw["W2-BLACKWELL-SM120: Blackwell sm_120 46 MB/rep VRAM & B=32 root-cause"]

        w1_redsox --> w2_cache
        w1_tiera --> w2_4018
        w1_ablation --> w2_4018
        w1_export --> w2_4018_vjp
        w2_4018 --> w2_4018_vjp
        w2_cache --> w2_4021
        w2_4018 --> w2_4021
        w1_nve --> w2_fltflt
        w2_4021 --> w2_fltflt
        w2_4021 --> w2_bw
        w2_fltflt --> w2_bw
    end

    subgraph W3["Wave 3 — Gated P2 Spikes & Confirmatory Physics Battery"]
        w3_4019["EXIST-4019: BCC mesh + subwarp FFT Stage 0 falsification (#4019)"]
        w3_4020["EXIST-4020: FP16 Tensor-Core screening Stage 0 falsification (#4020)"]
        w3_p3["EXIST-567/832/835: dispatch_n_atoms + flash_explicit x64 VJP"]
        w3_tierb["W3-TIER-B-NVE: >=100 ps 1/2 fs NVE (mixed/f64 & mixed/fltflt <= 0.001)"]
        w3_tierc["W3-TIER-C-MULTINS: N_eff/bootstrap + MIC eps_0 + Ala2 PMF + DHFR/Holo"]
        w3_tierd["W3-TIER-D-OOD: 8-regime OOD fast-path activation + TIP4P-Ew COM + resume"]

        w2_4021 --> w3_4019
        w2_4018_vjp --> w3_4019
        w2_4021 --> w3_4020
        w1_export --> w3_p3
        w2_fltflt --> w3_tierb
        w2_4018_vjp --> w3_tierb
        w3_tierb --> w3_tierc
        w3_tierb --> w3_tierd
        w3_p3 --> w3_tierd
    end

    subgraph W4["Wave 4 — Publication Benchmarks, Release & Maraxiom Bundle"]
        w4_bench["W4-PUB-BENCHMARKS: OpenMM MPS + acemd + JAX-MD + gated cuPotential Panels 1-4"]
        w4_bth["W4-BATHOS-ATTESTATION: Confirmatory claim tiers & bth sync engaging --pull"]
        w4_rel["W4-DOCS-WHEEL-RELEASE: sphinx-build -W + PyPI Py3.13/CUDA wheel + NOTICE"]
        w4_mar["W4-MARAXIOM-BUNDLE: Maraxiom figure/table manifest bundle (Panels 1-4)"]

        w3_4019 --> w4_bench
        w3_4020 --> w4_bench
        w3_bw --> w4_bench
        w3_tierc --> w4_bench
        w3_tierd --> w4_bench
        w4_bench --> w4_bth
        w3_tierc --> w4_bth
        w3_tierd --> w4_bth
        w0_ci --> w4_rel
        w2_fltflt --> w4_rel
        w4_bth --> w4_mar
        w4_rel --> w4_mar
    end

    subgraph GPU["Engaging 1-GPU Serialization Lane (--nice=5000, --gres=gpu:*:1)"]
        g1["Slot 1: W1 NVE Drain + Tier A + W1 Pallas Ablation"]
        g2["Slot 2: W2 #4018/#4021 Composition + baoab_fltflt_cuda"]
        g3["Slot 3: W2 Blackwell sm_120 + W3 #4019/#4020 Stage 0"]
        g4["Slot 4: W3 Tier B (>=100ps) -> Tier C (multi-ns) -> Tier D"]
        g5["Slot 5: W4 Multi-Engine Panels 1-4 (L40S/H200/Blackwell/A100)"]
        g1 --> g2 --> g3 --> g4 --> g5
    end
```

---

## 3. Wave-by-Wave Engineering & Engaging Critical Path

### 3.1 Wave 0 — Branch Wrap-Up, Kill Record & Infra Unblocks

Wave 0 establishes a clean, reproducible repository and provenance floor before any Wave 1 physics fixes or Wave 2 CUDA kernels land on `main`:

1. **`feat/lever4-sub80us` Merge Gate & Quarantine Records (`W0-BRANCH-MERGE`)**:
   - **Branch wrap-up**: Consolidates the current `feat/lever4-sub80us` stack (`#4027` margin-burn ratchets in `src/prolix/profiling/parity.py`/`loop.py`, `#4022` CPU parity tests, Lever 2+4 `src/prolix/ffi/`, `openmm_cuda_guard.py`, `run_kernel_opt_probe`, and Stage-0A MTT artifacts) behind CPU static gates (`scripts/ci/import_graph.py`, `ruff check src/`, `ty check`, `pytest -m "not slow"`).
   - **Exact quarantine policy (`C2B-01`)**: Quarantine **strictly** (i) legacy `outputs/profiling/l40s/lever4_e2e/l40s_ensemble_nve_mps.json` (`32x`/`1024x`-inflated `ns/day = 1653.98 / 52927.38`) and (ii) the NVE/parity block of `outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_ffi_nve_mps.json:1287-1313` (pre-fix `51,544.9` OpenMM exclusions, superseded by `l40s_tracks_abc_ffi_nve_only.json`). Do **NOT** modify `bench_lever4_ensemble_nve_and_mps.py:216-217, 475-476` (arithmetic verified exact for `65.45 / 2,094.5 ns/day` and `32.95 / 1,054.45 ns/day`), and do **NOT** quarantine `l40s_tracks_abc_pallas_nve.json`.
2. **Stage 0A Hard Kill Record (`#7219`)**:
   - Record **HARD KILL (`falsified_all_sparse`)** for `#7219` (MTT / sparse far-field electrostatics) grounded in Slurm/Bathos job **`32554135`** (`outputs/experiments/mtt_stage0a/mtt_stage0a_results.json`: `any_mtt_passed_stage0a = false`, `any_sparse_survivor_for_stage1 = false`, `best_survivor_name = "none"`; synthetic controls `p1_control_passed = true` / `n3_control_passed = true` passed, while all four kill gates G0.1–G0.4 failed with `budget_theft_ratio = 12.70x`, `atom_neyman = 97,093.8 K`, `beta = 1.370–1.528`). Halt sparse MD electrostatics and redirect `mtt_logdet.py` strictly to `idea-103` low-conductance QEq/allosteric graphs.
3. **`#4022` Leapfrog/Verlet Phase Fix & GPU Parity Follow-Up (`#4022`)**:
   - Fix the remaining `rmsd_12 = 2.90e-2` failure in `32657790` (5/6 passed) caused by the half-step time-dependent external force $F_{\text{ext}}(n) = A_g \sin^2(\pi n / 12)$ phase offset between Velocity-Verlet (`prolix`) and OpenMM `VerletIntegrator` (Leapfrog).
   - Extend `tests/physics/test_applied_force_sin2_parity.py:721` (currently CPU `Reference` + `use_pallas=False`) to GPU `openmm_cuda_guard` (`CUDA` `double`/`mixed`), `EnsemblePlan`, `ProlixContext`, and `backend="cuda_ffi"` (`C2B-06`, `C-2` stale-NL negative control active).
4. **Orphan Submodule Removal (`#2799`), Packaging/Triage (`#3153`, `#3279`, `#3972`, `#3601`), & CI/RTD (`W0-CI-RTD-PUBLISH`)**:
   - Close `#2799` as superseded after `git rm third_party/euclidean_fast_attention` (clearing `.gitmodules` + eliminating `~13.5m` `cisternal` NFS hashing), adding a CI check that rejects uninitialized/orphan gitlinks (`160000` entries), and verifying `uv tool install 'prolix @ git+...'`.
   - Reconcile `#3153` (alpha/beta `proxide>=0.1.0a8`, `xtrax>=0.4.1b11,<0.5`, git `openmmtools` in `pyproject.toml`), `#3279` (`XR-KILL-FORK` branch/fork hygiene), and live-tracker `#3972` (`P2`) & `#3601` (`P3`) at Wave 0 triage.
   - Bump `.github/workflows/publish.yml:30` from Python `"3.12"` to `"3.13"` (matching `pyproject.toml:14` `>=3.13,<3.14`), update `.readthedocs.yaml:13,17` to PyPI `openmmtools` + `fail_on_warning: true`, and wire `sphinx-build -W --keep-going -b html docs/source docs/_build/html` into `.github/workflows/ci.yml`.
5. **Engaging Slurm & `bathos` Sidecar Hardening (`W0-SLURM-HYGIENE`, `W0-BATHOS-SIDECARS`)**:
   - Enforce mandatory Engaging Slurm headers/guards across `scripts/slurm/`: `--nice=5000`, `--gres=gpu:*:1` + `export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"`, `XLA_FLAGS="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,WHILE"`, Blackwell `--xla_gpu_shard_autotuning=false`, worktree-safe `rsync`, and `source scripts/slurm/_bth_env.sh` without pinning `BTH_CATALOG_DIR`.
   - Harden all 5 legacy `total_wall_s > 0` `.bth.toml` sidecars (`bench_lever4_ensemble_nve_and_mps`, `validate_release_physics_and_observables`, `bench_v35_release_ladder`, `bench_v36_cupotential_ab`, `bench_v39_triclinic_alchem_prolate`) and add 3 missing `.bth.toml` sidecars (`bench_v34_system_ladder`, `bench_e2e_ensemble_buckets`, `bench_v33_diverse_panel`) with flat SQL columns (`cpu_smoke = false`, `openmm_platform = 'CUDA'`, `git_sha != 'unknown'`, `git_dirty = false`, `all_finite = true`, `controls_held = true`, `max_margin_burn <= 1.0`, `margin_burn_delta <= 0.05`, single `is_residual = true`). Fix `git rev-parse HEAD` fallback & `xla_flags` capture in `bench_lever4_ensemble_nve_and_mps.py:1314` and `bench_v34_system_ladder.py:1644` (removing hardcoded `/orcd/pool/007/maarxaru/...` checkpoint path) and compact `.bth/log/`.

---

### 3.2 Wave 1 — Physics Correctness, Configurable Cutoffs & Knob Governance

Wave 1 fixes every silent physical discrepancy and API/governance blind spot before high-speed Wave 2 kernels are benchmarked:

1. **NVE Drain Root-Cause, Per-Step COM Removal, & Direct Cutoff Fixes (`W1-NVE-DRAIN-FIX`, `W1-COULOMB-CUTOFF-FIX`)**:
   - Root-cause and eliminate the **`-0.10 kcal/(mol·ns·dof)`** NVE energy drain (`l40s_tracks_abc_ffi_nve_only.json:76-148`, `590x` worse than OpenMM `mixed`'s `+0.000163`): bisect `use_hybrid_f32_math=True` (`settle.py:6747-6752` via `PROLIX_BAOAB_F64_INTERNAL=1`), `f32` coord/constraint casts (`bench_lever4_ensemble_nve_and_mps.py:752,799`), and FFI `f32` force rounding.
   - Move `_rm_cmm` (`ensemble_plan.py:2184-2201`) inside `_inner_step` whenever `(step_next // cmm_freq) > (step_i // cmm_freq)` so `cmm_frequency=1` holds on every step (not once per `chunk_k = 20..40`), forward `cmm_frequency` in `simulation.py:3037-3054` (`_per_replica_plans`), and remove the `if name != "9a_ewald_60":` skip at `bench_lever4_ensemble_nve_and_mps.py:1059`.
   - Fix `_coulomb_energy_masked` (`src/prolix/batched_energy.py:334`) from `method == "cutoff"` to `method in ("cutoff", "pme", "ewald")` so direct `erfc(alpha*r)/r` truncates at `cutoff`, verified against `pallas_morton_tile_pairs_energy`.
2. **Unified Defaults, Units, Precision Matrix & Fail-Closed Dispatch (`W1-KNOB-DEFAULTS-UNITS`, `W1-FAILCLOSED-DISPATCH`, `W1-EXPORT-PURE-PARITY`)**:
   - Promote `ProlixOpenMMConfig.use_pallas` & `use_pallas_pme` from `bool = False` to `bool | None = None` (`C2C-01`, `config.py:92-93`); set `NonbondedControls.cutoff_angstrom: float | None = None` (fallback `9.0` at bundle/OpenMM, `C2C-05`), `PallasControls.nl_update_every: int | None = None` (preserving `EnsemblePlan.run` `20` default), `switch_width_angstrom = 0.0` / `lj_switch_width = 0.0` (`AK-02`), `pme_alpha: float | None = None`, and `lj_combining_rule: str | None = None`.
   - Deprecate `_DefaultFloat` (`config.py:71`, `AK-04`); unify `BAR_PER_AKMA_PRESSURE` (`openmm/units.py:104`) and `KCAL_MOL_PER_A3_TO_BAR` (`api/observables.py:18`) to CODATA **`69476.95457`** (`AK-10`).
   - Fail closed (`ValueError`) on `("single", "fltflt")`, `("single", "f64")`, and `("double", "f32" | "fltflt")`; fix `_resolve_baoab_accumulator_mode` (`settle.py:2944-2958`) to read `PROLIX_BAOAB_ACCUMULATOR` for `mode in (None, "", "auto")` (`AK-01`).
   - Enforce orthogonal `backend in {"auto", "cuda_ffi", "pallas", "jax"}` + `nonbonded_engine in {"auto", "morton_tile_pairs", "ragged_tile_pairs", "neighbor_list", "gbsa_tile", "flash", "dense"}` (`44 -> 49` OpenMM fields, `92 -> 99` `KnobSurface` leaves) with fail-closed validation across `converter.py` (`getPMEParameters()` vs `cutoff_elec < cutoff_lj`), `ProlixContext` (`ffi_spme_fused_f32`, `accumulator_mode`, explicit `lj_combining_rule`, removing invalid `self._nonbonded_engine = "pallas"` at `L5109-5110`), `ProlixBatchSimulation` (`_build_knob_surface` all sub-surfaces, `_per_replica_plans`, no silent fallback in `step()` at `L3080-3114`), `EnsemblePlan` (`from_openmm_systems` unconditional `eff_ks`, `compute_openmm_pme_params` & `compute_prolate_p1_grid_dims` replacing `compute_pme_grid_dims` at `L1593`, no silent fallback in `_run_single_inference`), and `src/prolix/ffi/` (`backend="cuda_ffi"` raises `RuntimeError`, never warns).
   - Remediate `make_energy_fn_pure` (`src/prolix/physics/system.py:527, 686-702`: exact `COULOMB_CONSTANT`, `params.pme_alpha`, `_lj_sw` when `neighbor is None`, configurable `pme_order`, combining rule, RF/Prolate/LJ-PME/exceptions), update `tests/test_export_roundtrip.py:64-67` for `export_langevin_step`, and unify `num_stages=1` in `src/prolix/export.py:92-102`.
3. **Atomic 6-File `redsox` Sync, Behavioral Sensitivity Matrix & Tier A Decomposition (`W1-REDSOX-BEHAVIORAL`, `W1-TIER-A-DECOMP`)**:
   - Split `lower_knob_surface` into `src/prolix/api/knob_lowering.py` (added to `DEFAULT_EXCLUDED_DECLARATION_MODULES`), define `UNIMPLEMENTED_FAIL_CLOSED_KNOBS` in `pending_knobs.py`, update `ReachabilityResult.passed` (`redsox_adapter.py:317-322`) and `test_knob_superset_parity.py:351-356`, fix broken `SUPERSET_ALIAS_MAP` collapses (`switching_distance*`, water-template constants, `use_cpu_pme`, `remove_cm_motion`), sync `redsox.toml` + `test_redsox_openmm_knob_governance.py` (`49` / `99` counts), update `knob_parity_matrix.bth.toml`, `knob-governance-matrix.claim.toml`, and `docs/source/guides/knob_governance.md`, and land `tests/governance/test_knob_behavioral_sensitivity.py` with `NC-KB-1..5`.
   - Implement 2-context OpenMM per-term decomposition (`lj`, `coulomb_direct`, `coulomb_recip`, `exceptions_14`, `bonded`), Tier A0 (`<= 5e-4`, `solute_max_abs <= 0.15`) vs Tier A1 (`9a_ord3_60 <= 1.0e-3`, `7a_ord3_54 <= 3.0e-3`, `solute_max_abs <= 0.30`) ceilings, `#4027` margin-burn ratchets (`delta <= +0.05`), and controls `C-1..C-7`.
4. **Pure-Pallas Ablation, Asset Hygiene & `#1170` CMAP (`W1-PALLAS-ABLATION`, `W1-PROXIDE-ASSETS`, `#1170`)**:
   - Execute 2×2×2 factorial ablation (`lever4-pallas-ablation` on L40S 1-GPU slot) for the `+0.0263 ms/rep` Pure-Pallas regression (`0.1639 -> 0.1902 ms/rep` @ `B=32`), then fuse RATTLE into BAOAB or bisect `3538cb0` back to `<= 0.160 ms/rep`.
   - Fix all **12** hardcoded `proxide/src/proxide/assets/...` paths (`11` scripts + `tests/test_zz_sweep_1_5.py:33`) and resolve `#1170` (`system.py:1203-1230, 1393-1404` CMAP `mb` padding + 5/8-col layout + `1UAO` OpenMM parity).

---

### 3.3 Wave 2 — Dual-Track Core Speed (`#4018`, `#4021`, `baoab_fltflt_cuda`, Blackwell `sm_120`)

Wave 2 executes the sub-80 µs/rep CUDA FFI and Pallas/Export kernel overhaul on Engaging 1-GPU slots under campaign **`lever4-4018-4021-composition`**:

1. **Decoupled `rc_elec < rc_lj`, Water-H Tiles & 3-Class Predictive Skin (`#4018` + `W2-4018-PALLAS-VJP-EXPORT`)**:
   - **CUDA FFI & Host (`#4018`)**: Clamp `_serpentine_grid2d_encode_jax` (`nx * ny <= 2048`) to 30 bits; pack `eps == 0` Coulomb-only bucket in bit 30 (`0x40000000`) and `CHUNK_MASK_HAS_LJ = 1 << 5`; deploy low-register `WarpCoulombOnlyTilePairsKernel` (`warp_nonbonded.cu`, avoiding 64-instantiation register bloat); enforce `cutoff_lj` preservation in `lj_dispersion_tail_energy`, NPT `c_tail`, `lj_switch_width`, and `lj_pme`, and retain `kKeepExcl && (is_full || is_14)` up to `cut_lj_sq`; precompute `atom_skin_class` in `build_baoab_soa_static_plan` (`settle.py`) and run zero-host-sync `k_safe` (`chunk_k_max = 40`, $\delta_{\text{hys}} = 0.05\text{ Å}$).
   - **Pallas / VJP / StableHLO Twin (`W2-4018-PALLAS-VJP-EXPORT`)**: Propagate `cutoff_elec` & `pair_chunk_mask` through `_pallas_bonded_and_tile_pairs_energy_diff` (`nondiff_argnums=tuple(range(15, 45))`, shifted from `44` at `pallas_tile_pairs.py:4752`), `_fwd`/`_bwd` (`L5066-5098`), `pallas_tile_pairs_param_grads` (`L4282-4341`), and `pallas_morton_tile_pairs_forces` JVP (`L5550-5621`); fix `in_export_context()` `else:` branch (`L2019-2030`) to emit `CHUNK_MASK_HAS_LJ`; adopt `k_safe` & batched sparse rebuild in Pallas `EnsemblePlan` and verify `tests/test_stablehlo_export_guardrails.py`.
2. **Track B4 Multi-Stream Overlap, 18-Buffer Guarded Rebuild & Cache Hygiene (`#4021` + `W2-FFI-CACHE-HYGIENE`)**:
   - **Cache hygiene first (`W2-FFI-CACHE-HYGIENE`)**: Bound `CachedSpmePlan` (`spme_cuda.cu:98-102`) with max-4/device LRU eviction and wire `prolix_ffi_release_caches` into `_clear_caches(clear_jax=True)` (`bench_lever4_ensemble_nve_and_mps.py:345`, `bench_v34_system_ladder.py:95`).
   - **Overlap & guarded rebuild (`#4021`)**: Implement `src/prolix/ffi/cuda_kernels.cuh` (header-only `__device__` / host wrappers, no `-rdc=true`), `bonded_cuda.cu` (6-group `FusedBondedBuffers`), `explicit_forces.cu` (`prolix_explicit_forces_fused_f32` `{kCmdBufferCompatible}`, `ZeroForceAndEnergyKernel` zeroing **`d_e_spme` & `d_e_bnd`**, disjoint `d_f_spme` & `d_f_bnd`, `cudaEventDisableTiming`), `skin_rebuild_cuda.cu` (`prolix_morton_skin_rebuild_guarded_f32`) aliasing **all 18** buffers (15 `MortonTilePairState` children incl. `sig_half_m`/`sq_eps_m` + 3 force arrays) and using **dual length-`B` arrays `d_begin_offsets[B]` + `d_end_offsets[B]`** for `cub::DeviceSegmentedRadixSort`, plus zero-`prolix.*` `src/prolix/ffi/explicit_forces.py`. Target `DHFR_24k` `B=32`: `< 0.080 ms/rep` hard gate (goal `<= 0.065 ms/rep` subject to `80^3`/`90^3` SPME overlap).
3. **Native IEEE Non-FTZ CUDA Integrator (`W2-BAOAB-FLTFLT-CUDA`)**:
   - Implement `baoab_cuda.cu` + `baoab_fltflt_cuda.cu` behind zero-`prolix.*` leaf `src/prolix/ffi/integrator.py` (failing closed under `in_export_context()`). Compile `baoab_fltflt_cuda.cu` as a **separate object with `--ftz=false`** (NO `--use_fast_math`), verify against the mandatory `--ftz=true` vs `--ftz=false` `TwoSum` subnormal control (`lever4-fltflt-cuda`), eliminate the `15m+` Triton compile wall & `78.1 µs` `B=1` Pallas BAOAB tax, and hit `B=1` E2E `< 0.145 ms` and `mixed/fltflt <= +5%` vs `single`.
4. **Blackwell `sm_120` Investigation (`W2-BLACKWELL-SM120`)**:
   - Under `lever4-blackwell-sm120` (`--xla_gpu_shard_autotuning=false`), root-cause why `blackwell_ensemble_mps.json` reports **`46.4 MB/rep`** live VRAM (vs `21.6 MB/rep` on L40S) and **`0.0738 ms/rep`** (`1.54x` slower than OpenMM MPS `0.0478 ms/rep`) at `B=32`.

---

### 3.4 Wave 3 — Gated P2 Spikes & Confirmatory Multi-ns Physics Battery

Wave 3 runs strictly **after** Wave 2 locks the `#4018` + `#4021` + `baoab_fltflt_cuda` baseline:

1. **Gated P2 Kernel Spikes (`#4019`, `#4020`) & P3 Tech Debts (`#567`, `#832`, `#835`)**:
   - **`#4019` (`lever4-4019-stage0`)**: Prototype BCC 2-coset mesh + subwarp FFT inside `#4021` `stream_spme` with analytic Madelung (+1) and un-re-tuned $k$ / `N > K_subwarp_max` (-1) controls. Hard kill unless `G1` (`elec_rel_rms <= 5e-4`, NPT `±0.5%`), `G2` (NPT & `>113 Å`), and `G3` (`>= 1.25x` SPME speedup AND `>= 5%` E2E reduction on `dhfr_24k`) all pass.
   - **`#4020` (`lever4-4020-stage0`)**: Prototype `sm_80+` FP16 Tensor-Core tile screening with exact FP32 AABB (+1) and adversarial corner-AABB `r_cut + skin - 1e-4` / under-padded FP16 (-1) controls. Hard kill unless `G1` (`0` FN across 100 perturbed + corner-AABB + 10k MD + 12-step $\sin^2$), `G2` (`<= 1.05x` FP inflation), and `G3` (`>= 1.5 µs/step` / `>= 2%` E2E amortized over `k_safe`) all pass.
   - **`#835` / `#832` & `#567`**: Propagate `work_dtype = positions.dtype` in `flash_explicit.py:148-415` (`x64` VJP parity closing `#835` + `#832`), and wire `dispatch_n_atoms` (`ensemble_dispatch.py:157`) to `N_REPLICAS`/`N_TEMPERATURES` or scope it to `FittingPlan` (`#567`).
2. **Confirmatory Multi-ns Physics Battery (`W3-TIER-B-NVE`, `W3-TIER-C-MULTINS`, `W3-TIER-D-OOD`)**:
   - **Tier B (`prolix-tier-ab-nve-fltflt`)**: `>= 100 ps` (`100k x 1 fs`, `50k x 2 fs`) NVE on `DHFR_24k` across `single`, `mixed/fltflt`, `mixed/f64` vs OpenMM `CUDA mixed` (`|dE/dt| <= 0.001 kcal/(mol*ns*dof)`, `etot_to_pe_std_ratio <= 0.02`, `|drift(fltflt) - drift(f64)| <= 0.0005`).
   - **Tier C (`prolix-tier-c-multi-ns`)**: Implement `tau_int`/`N_eff` subsampling + 95% block-bootstrap CIs (`_release_observables_helpers.py`) and `compute_water_static_dielectric` whole-water MIC unwrapping + `C-8` negative control; run `TIP3P` (`>= 5 ns`, `rho`, `g_OO`, `D`, `kappa_T`, `eps_0`), `ACE-ALA-NME` (`>= 5 ns`, `B=16`, JS `<= 0.02`, `|ΔF| <= 0.3`), and `DHFR_PME` / `Holo_DHFR` (`>= 1 ns`) calibrated against `OMM-A vs OMM-B` & `Prolix-A vs Prolix-B` (`C+1`).
   - **Tier D (`prolix-tier-d-ood`)**: Run the 8-regime OOD fast-path activation suite (`NPT`, triclinic fast path (D-18), `TIP4P-Ew` verifying `m_M == 0` COM zero-NaN, CMAP `first_is_psi=False`, restraints, `>113 Å` box, softcore $\lambda \neq 1$, checkpoint/state resume force RMSE within the measured noise floor (D-16) + 100-step continuity), emitting `fast_path_activation_manifest`.

---

### 3.5 Wave 4 — Multi-Engine Publication Benchmarks, Wheel/Docs Release & `maraxiom` Bundle

1. **Multi-Engine Publication Panels (`W4-PUB-BENCHMARKS`, campaign `prolix-pub-panels`)**:
   - Benchmark `Prolix CUDA FFI`, `Prolix Pallas`, `OpenMM CUDA + MPS` (`single` & `mixed`, `require_openmm_cuda_context`), `acemd-engine` (matched & stock annotated), `JAX-MD`, and NVIDIA `cuPotential` (**strictly gated on logged written NVIDIA sign-off per `LICENSE-cupo.txt §§2.7/2.11/2.12`**) across `1UAO_2k`, `DHFR_24k`, `1AKE_45k`, `ApoA1_92k` (`B=1..128`) on `L40S`, `H200`, `Blackwell sm_120`, and `A100`, reporting `ms/step/rep`, `ns/day` agg, `T_compile + T_MD`, `VRAM/rep` (accurately labeling `OpenMM MPS B=64` `120s` `mp.Barrier` cliff), and `BaselineParityDeclaration`.
2. **`bathos` Confirmatory Attestation & Release (`W4-BATHOS-ATTESTATION`, `W4-DOCS-WHEEL-RELEASE`)**:
   - Promote all campaigns (`lever4-pallas-ablation`, `lever4-4018-4021-composition`, `lever4-fltflt-cuda`, `lever4-blackwell-sm120`, `lever4-4019-stage0`, `lever4-4020-stage0`, `prolix-tier-ab-nve-fltflt`, `prolix-tier-c-multi-ns`, `prolix-tier-d-ood`, `prolix-pub-panels`) to `confirmatory` / `publication_locked` (`bth sync engaging --pull`, clean `git_sha`, `C+1..C+2` and `C-1..C-8` `controls_held = true`).
   - Ship `docs/source/ffi.md`, sync `docs/source/installation.md:101` (`num_stages=1`), pass `sphinx-build -W` locally and on ReadTheDocs, verify BSD-3/MIT `NOTICE`, and publish Python `3.13` PyPI + CUDA wheel artifacts.
3. **`maraxiom` Figure & Table Bundle (`W4-MARAXIOM-BUNDLE`)**:
   - Implement `maraxiom` manifest validator tooling and emit publication-locked JSON/TOML figure manifests for Panels 1–4, Spec 2 knob-governance matrix, and Spec 3 ablation/Stage-0 tables bound by `bathos_campaign_id`, `bathos_run_ids`, `bth sql` tag queries, `artifact_sha256`, `openmm_cuda_guard` block counts, and `negative_controls_verified: true`.

---

## 4. Complete Filable Backlog & Debt Manifest

### 4.1 Summary Manifest Table (15 Existing + 24 New = 39 Items)

| `local_id` | `existing_id` | `action_type` | Wave | `category` | `priority` | `difficulty` | `depends_on` | `bathos_campaign_or_sidecar` | `publication_deliverable` |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| `EXIST-7219` | `#7219` | `resolve_or_kill` | W0 | `research` | `P2` | `quick` | `—` | `outputs/experiments/mtt_stage0a/` (`32554135`) | Stage 0A falsification record (`Spec 3` §3.4) |
| `EXIST-2799` | `#2799` | `resolve_or_kill` | W0 | `infrastructure` | `P2` | `quick` | `—` | `—` | Clean repo / `cisternal` <1m sync |
| `EXIST-4022` | `#4022` | `update_existing` | W0 | `testing` | `P2` | `standard` | `—` | `run_kernel_opt_probe.bth.toml` (`C-2`) | Tier A `#4022` GPU parity & Panel 3 |
| `EXIST-3153` | `#3153` | `update_existing` | W0 | `infrastructure` | `P2` | `standard` | `—` | `—` | PyPI non-prerelease dep pins |
| `EXIST-3279` | `#3279` | `update_existing` | W0 | `architecture` | `P2` | `quick` | `—` | `—` | Clean branch/fork state |
| `EXIST-3972` | `#3972` | `update_existing` | W0 | `infrastructure` | `P2` | `quick` | `—` | `—` | Wave 0 live-tracker reconciliation |
| `EXIST-3601` | `#3601` | `update_existing` | W0 | `tooling` | `P3` | `quick` | `—` | `—` | Wave 0 live-tracker reconciliation |
| `W0-SLURM-HYGIENE` | `null` | `debt.add` | W0 | `infrastructure` | `P1` | `quick` | `—` | `scripts/slurm/_bth_env.sh` & `*.slurm` | Engaging 1-GPU reproducible provenance |
| `W0-BATHOS-SIDECARS` | `null` | `debt.add` | W0 | `tooling` | `P1` | `standard` | `—` | `bench_*.bth.toml` (5+3 sidecars) | Confirmatory SQL provenance gates |
| `W0-CI-RTD-PUBLISH` | `null` | `debt.add` | W0 | `ci` | `P2` | `quick` | `EXIST-3153` | `—` | `publish.yml` Py3.13 + RTD `fail_on_warning` |
| `W0-BRANCH-MERGE` | `null` | `backlog.add` | W0 | `infrastructure` | `P1` | `standard` | `EXIST-7219, EXIST-2799, EXIST-4022, EXIST-3153, EXIST-3279, EXIST-3972, EXIST-3601, W0-SLURM-HYGIENE, W0-BATHOS-SIDECARS, W0-CI-RTD-PUBLISH` | Quarantined legacy JSON ledger | Clean `feat/lever4-sub80us -> main` merge |
| `W1-COULOMB-CUTOFF-FIX` | `null` | `debt.add` | W1 | `bug` | `P1` | `quick` | `W0-BRANCH-MERGE` | `—` | Exact PME/Ewald direct cutoff in `batched_energy` |
| `W1-NVE-DRAIN-FIX` | `null` | `debt.add` | W1 | `bug` | `P1` | `extended` | `W0-BRANCH-MERGE` | `prolix-tier-ab-nve-fltflt` | Eliminates `-0.10` NVE drain & chunk COM bug |
| `W1-KNOB-DEFAULTS-UNITS` | `null` | `debt.add` | W1 | `correctness` | `P1` | `standard` | `W0-BRANCH-MERGE` | `knob_parity_matrix.bth.toml` | Unified defaults, CODATA `69476.95457`, no `_DefaultFloat` |
| `W1-PROXIDE-ASSETS` | `null` | `debt.add` | W1 | `tooling` | `P2` | `quick` | `W0-BRANCH-MERGE` | `—` | 12 functional scripts/tests |
| `EXIST-1170` | `#1170` | `update_existing` | W1 | `bug` | `P3` | `quick` | `W0-BRANCH-MERGE` | `—` | `1UAO` CMAP `mb`-padding OpenMM parity |
| `W1-FAILCLOSED-DISPATCH` | `null` | `debt.add` | W1 | `reliability` | `P1` | `standard` | `W1-KNOB-DEFAULTS-UNITS` | `knob_parity_matrix.bth.toml` | Orthogonal `backend` + `cutoff_elec` fail-closed |
| `W1-EXPORT-PURE-PARITY` | `null` | `debt.add` | W1 | `correctness` | `P2` | `standard` | `W1-COULOMB-CUTOFF-FIX, W1-KNOB-DEFAULTS-UNITS` | `—` | Panel 4 `make_energy_fn_pure` & `export_langevin_step` |
| `W1-REDSOX-BEHAVIORAL` | `null` | `backlog.add` | W1 | `testing` | `P1` | `standard` | `W1-FAILCLOSED-DISPATCH, W1-EXPORT-PURE-PARITY` | `knob-governance-matrix.claim.toml` | Spec 2 U1/U5 behavioral sensitivity matrix |
| `W1-TIER-A-DECOMP` | `null` | `backlog.add` | W1 | `testing` | `P1` | `standard` | `W1-NVE-DRAIN-FIX, W1-FAILCLOSED-DISPATCH` | `run_kernel_opt_probe.bth.toml` | Panel 3 Tier A0/A1 per-term + `#4027` + `C-1..C-7` |
| `W1-PALLAS-ABLATION` | `null` | `debt.add` | W1 | `performance` | `P1` | `standard` | `W1-NVE-DRAIN-FIX` | `lever4-pallas-ablation` | Spec 3 Pallas `+0.026 ms/rep` ablation table |
| `W2-FFI-CACHE-HYGIENE` | `null` | `debt.add` | W2 | `reliability` | `P1` | `quick` | `W1-REDSOX-BEHAVIORAL` | `bench_lever4_ensemble_nve_and_mps.bth.toml` | Bounded VRAM across multi-grid sweeps |
| `EXIST-4018` | `#4018` | `update_existing` | W2 | `performance` | `P1` | `extended` | `W1-TIER-A-DECOMP, W1-PALLAS-ABLATION` | `lever4-4018-4021-composition` | Panel 1/2 `rc_elec < rc_lj` + water-H + `k_safe` |
| `W2-4018-PALLAS-VJP-EXPORT` | `null` | `backlog.add` | W2 | `feature` | `P1` | `standard` | `EXIST-4018, W1-EXPORT-PURE-PARITY` | `lever4-4018-4021-composition` | Panel 4 `custom_vjp` + StableHLO `#4018` parity |
| `EXIST-4021` | `#4021` | `update_existing` | W2 | `performance` | `P1` | `extended` | `W2-FFI-CACHE-HYGIENE, EXIST-4018` | `lever4-4018-4021-composition` | Panel 1/2 sub-80 µs/rep L40S multi-stream FFI |
| `W2-BAOAB-FLTFLT-CUDA` | `null` | `backlog.add` | W2 | `performance` | `P1` | `extended` | `W1-NVE-DRAIN-FIX, EXIST-4021` | `lever4-fltflt-cuda` | Panel 1/3 `B=1` `<0.145 ms` & `fltflt <= +5%` |
| `W2-BLACKWELL-SM120` | `null` | `debt.add` | W2 | `performance` | `P2` | `standard` | `EXIST-4021, W2-BAOAB-FLTFLT-CUDA` | `lever4-blackwell-sm120` | Panel 1 Blackwell `sm_120` VRAM & `B=32` fix |
| `EXIST-4019` | `#4019` | `update_existing` | W3 | `research` | `P2` | `extended` | `EXIST-4021, W2-4018-PALLAS-VJP-EXPORT` | `lever4-4019-stage0` | Spec 3 BCC Stage-0 go/kill table |
| `EXIST-4020` | `#4020` | `update_existing` | W3 | `research` | `P2` | `extended` | `EXIST-4021` | `lever4-4020-stage0` | Spec 3 FP16 TC Stage-0 go/kill table |
| `EXIST-835` | `#835` | `update_existing` | W3 | `correctness` | `P3` | `standard` | `W1-EXPORT-PURE-PARITY` | `—` | `flash_explicit.py` `x64` VJP parity |
| `EXIST-832` | `#832` | `update_existing` | W3 | `correctness` | `P3` | `quick` | `EXIST-835` | `—` | End-to-end `x64` SPME/flash gradient parity |
| `EXIST-567` | `#567` | `update_existing` | W3 | `architecture` | `P3` | `quick` | `W1-FAILCLOSED-DISPATCH` | `—` | Multi-axis `dispatch_n_atoms` resolution |
| `W3-TIER-B-NVE` | `null` | `backlog.add` | W3 | `testing` | `P1` | `standard` | `W2-BAOAB-FLTFLT-CUDA, W2-4018-PALLAS-VJP-EXPORT` | `prolix-tier-ab-nve-fltflt` | Panel 3 `>=100 ps` `1/2 fs` NVE conservation |
| `W3-TIER-C-MULTINS` | `null` | `backlog.add` | W3 | `testing` | `P1` | `extended` | `W3-TIER-B-NVE` | `prolix-tier-c-multi-ns` | Panel 3 multi-ns TIP3P/Ala2/DHFR/Holo + `C-8` |
| `W3-TIER-D-OOD` | `null` | `backlog.add` | W3 | `testing` | `P1` | `standard` | `W3-TIER-B-NVE, EXIST-832, EXIST-567` | `prolix-tier-d-ood` | 8-regime OOD `fast_path_activation_manifest` |
| `W4-PUB-BENCHMARKS` | `null` | `backlog.add` | W4 | `research` | `P1` | `extended` | `W2-BLACKWELL-SM120, EXIST-4019, EXIST-4020, W3-TIER-C-MULTINS, W3-TIER-D-OOD` | `prolix-pub-panels` | Panels 1–4 multi-engine benchmark dataset |
| `W4-BATHOS-ATTESTATION` | `null` | `backlog.add` | W4 | `tooling` | `P1` | `quick` | `W4-PUB-BENCHMARKS, W3-TIER-C-MULTINS, W3-TIER-D-OOD` | All `prolix-*` & `lever4-*` campaigns | Confirmatory `publication_locked` catalog |
| `W4-DOCS-WHEEL-RELEASE` | `null` | `backlog.add` | W4 | `documentation` | `P2` | `standard` | `W0-CI-RTD-PUBLISH, W1-PROXIDE-ASSETS, EXIST-1170, W2-BAOAB-FLTFLT-CUDA` | `—` | RTD docs + PyPI Py3.13/CUDA wheel + `NOTICE` |
| `W4-MARAXIOM-BUNDLE` | `null` | `backlog.add` | W4 | `tooling` | `P1` | `standard` | `W4-BATHOS-ATTESTATION, W4-DOCS-WHEEL-RELEASE` | `prolix-pub-panels` + `knob-governance-matrix` | Final `maraxiom` Panels 1–4 figure manifest bundle |

---

### 4.2 Machine-Ready `praxia_core` Filing Manifest (YAML)

```yaml
manifest_version: "261211.1"
worktree: "feat/lever4-sub80us"
target_branch: "main"
filing_policy:
  do_not_auto_file: true
  requires_user_approval: true
  allowed_categories:
    - bug
    - correctness
    - reliability
    - performance
    - infrastructure
    - tooling
    - testing
    - ci
    - architecture
    - documentation
    - research
    - feature
items:
  - local_id: "EXIST-7219"
    existing_id: "#7219"
    action_type: "resolve_or_kill"
    title: "Stage 0A Hard Kill: MTT / sparse far-field electrostatics falsified (job 32554135)"
    category: "research"
    priority: "P2"
    difficulty: "quick"
    depends_on: []
    spec_ref: "Spec 3 §3.4; outputs/experiments/mtt_stage0a/mtt_stage0a_results.json"
    acceptance_criteria:
      - "Close #7219 as falsified_all_sparse (any_mtt_passed_stage0a=false, any_sparse_survivor_for_stage1=false)."
      - "Document synthetic positive controls passing (p1=1550.5x, n3=6.13e-4) and G0.1-G0.4 failures (budget_theft=12.70x, atom_neyman=97093.8 K, beta=1.37-1.53)."
      - "Redirect mtt_logdet.py strictly to idea-103 low-conductance QEq/allosteric residue-network graphs."
    bathos_campaign_or_sidecar: "scripts/experiments/mtt_sparse_electrostatics_stage0a.bth.toml (Slurm 32554135)"
    publication_deliverable: "Spec 3 §3.4 Stage-0A falsification record"

  - local_id: "EXIST-2799"
    existing_id: "#2799"
    action_type: "resolve_or_kill"
    title: "Close superseded orphan-submodule debt after removing third_party/euclidean_fast_attention"
    category: "infrastructure"
    priority: "P2"
    difficulty: "quick"
    depends_on: []
    spec_ref: "Spec 3 §3.3; .gitmodules"
    acceptance_criteria:
      - "Execute git rm third_party/euclidean_fast_attention and remove stale .gitmodules entry."
      - "Add CI guard rejecting uninitialized 160000 gitlink entries and verify cisternal NFS hashing drops from ~13.5m to <1m."
      - "Verify uv tool install 'prolix @ git+...' smoke test succeeds and close #2799 as superseded."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Clean source tarball & fast cluster sync"

  - local_id: "EXIST-4022"
    existing_id: "#4022"
    action_type: "update_existing"
    title: "Fix #4022 Leapfrog/Verlet sin^2(pi*n/12) phase offset and extend applied-force parity to GPU FFI/Pallas"
    category: "testing"
    priority: "P2"
    difficulty: "standard"
    depends_on: []
    spec_ref: "Spec 1 §3.1, §5.2 (C-2); Spec 3 §3.2; tests/physics/test_applied_force_sin2_parity.py:721"
    acceptance_criteria:
      - "Resolve Velocity-Verlet vs OpenMM VerletIntegrator Leapfrog half-step F_ext phase offset causing rmsd_12=2.90e-2 in job 32657790."
      - "Extend test_applied_force_sin2_parity.py:721 from CPU Reference + use_pallas=False to require_openmm_cuda_context, EnsemblePlan, ProlixContext, and backend='cuda_ffi'."
      - "Assert constraint geometry < 1e-4 A, max_abs_force_diff <= 1e-4 (f32), and negative control C-2 fails on stale un-rebuilt NL."
    bathos_campaign_or_sidecar: "scripts/benchmarks/run_kernel_opt_probe.bth.toml (C-2)"
    publication_deliverable: "Panel 3 / Tier A anti-dilution & rebuild-boundary parity"

  - local_id: "EXIST-3153"
    existing_id: "#3153"
    action_type: "update_existing"
    title: "Unblock PyPI dependency pins (non-prerelease proxide/xtrax and PyPI openmmtools)"
    category: "infrastructure"
    priority: "P2"
    difficulty: "standard"
    depends_on: []
    spec_ref: "Spec 3 §3.3; pyproject.toml:19,32,34,63"
    acceptance_criteria:
      - "Publish/pin non-prerelease proxide>=0.1.0 and xtrax releases compatible with prolix==1.0.0."
      - "Replace git-URL openmmtools references with PyPI openmmtools pin."
      - "Define PyPI wheel vs CUDA FFI build artifact strategy (prolix-cuda or actionable error)."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "PyPI release readiness"

  - local_id: "EXIST-3279"
    existing_id: "#3279"
    action_type: "update_existing"
    title: "Finalize XR-KILL-FORK repository/branch hygiene ahead of feat/lever4-sub80us merge"
    category: "architecture"
    priority: "P2"
    difficulty: "quick"
    depends_on: []
    spec_ref: ".praxia/docs/specs/260709_xr-kill-fork.md"
    acceptance_criteria:
      - "Verify no stale fork references remain in pyproject.toml, uv.lock, or CI before merging feat/lever4-sub80us."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Clean dependency graph for v1.0 release"

  - local_id: "EXIST-3972"
    existing_id: "#3972"
    action_type: "update_existing"
    title: "Reconcile open P2 debt #3972 from live Praxia tracker during Wave 0 triage"
    category: "infrastructure"
    priority: "P2"
    difficulty: "quick"
    depends_on: []
    spec_ref: "Coordinator wave-0 triage list (#3972 not mirrored in pre-Dec-10 .jsonl snapshot)"
    acceptance_criteria:
      - "Inspect live praxia_core debt #3972 at Wave 0 filing/triage and either resolve on feat/lever4-sub80us or link explicit Wave 1-3 dependency."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Zero orphaned open P2 debts"

  - local_id: "EXIST-3601"
    existing_id: "#3601"
    action_type: "update_existing"
    title: "Reconcile open P3 debt #3601 from live Praxia tracker during Wave 0 triage"
    category: "tooling"
    priority: "P3"
    difficulty: "quick"
    depends_on: []
    spec_ref: "Coordinator wave-0 triage list (#3601 not mirrored in pre-Dec-10 .jsonl snapshot)"
    acceptance_criteria:
      - "Inspect live praxia_core debt #3601 at Wave 0 filing/triage and schedule resolution before Wave 4 publication lock."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Zero orphaned open P3 debts"

  - local_id: "W0-SLURM-HYGIENE"
    existing_id: null
    action_type: "debt.add"
    title: "Enforce Engaging Slurm --nice=5000, 1-GPU guard, command-buffer XLA_FLAGS, and Blackwell autotune disable"
    category: "infrastructure"
    priority: "P1"
    difficulty: "quick"
    depends_on: []
    spec_ref: "Spec 1 §4.1 (C2B-02); Spec 2 §3.3; Spec 3 §3.3; scripts/slurm/"
    acceptance_criteria:
      - "Every GPU Slurm script sets --nice=5000, --gres=gpu:*:1, and export CUDA_VISIBLE_DEVICES=\"${CUDA_VISIBLE_DEVICES%%,*}\"."
      - "Set --xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,WHILE everywhere and --xla_gpu_shard_autotuning=false on Blackwell."
      - "Source scripts/slurm/_bth_env.sh without pinning BTH_CATALOG_DIR and enforce worktree-safe rsync."
    bathos_campaign_or_sidecar: "scripts/slurm/_bth_env.sh, scripts/slurm/run_kernel_opt_loop.slurm"
    publication_deliverable: "Reproducible cluster provenance across all Engaging GPUs"

  - local_id: "W0-BATHOS-SIDECARS"
    existing_id: null
    action_type: "debt.add"
    title: "Harden 5 legacy .bth.toml sidecars, add 3 missing sidecars, and fix bench_lever4/bench_v34 git_sha & checkpoint path"
    category: "tooling"
    priority: "P1"
    difficulty: "standard"
    depends_on: []
    spec_ref: "Spec 1 §5.1 (PB-02, C2B-03); Spec 3 §3.2, §3.3"
    acceptance_criteria:
      - "Harden bench_lever4_ensemble_nve_and_mps, validate_release_physics_and_observables, bench_v35, bench_v36, and bench_v39 .bth.toml sidecars; create bench_v34_system_ladder.bth.toml, bench_e2e_ensemble_buckets.bth.toml, and bench_v33_diverse_panel.bth.toml."
      - "Require flat SQL columns (cpu_smoke=false, openmm_platform='CUDA', git_sha!='unknown', git_dirty=false, all_finite=true, controls_held=true, max_margin_burn<=1.0, margin_burn_delta<=0.05) and exactly one is_residual=true."
      - "Fix git rev-parse HEAD fallback and xla_flags in bench_lever4_ensemble_nve_and_mps.py:1314 and bench_v34_system_ladder.py; remove hardcoded /orcd/pool/007/maarxaru/... at bench_v34_system_ladder.py:1644; compact .bth/log/."
    bathos_campaign_or_sidecar: "All 8 benchmark/validation .bth.toml sidecars + run_kernel_opt_probe.bth.toml"
    publication_deliverable: "Confirmatory bathos SQL gating across all experiments"

  - local_id: "W0-CI-RTD-PUBLISH"
    existing_id: null
    action_type: "debt.add"
    title: "Update publish.yml to Python 3.13, .readthedocs.yaml to PyPI openmmtools + fail_on_warning=true, and add sphinx-build -W to CI"
    category: "ci"
    priority: "P2"
    difficulty: "quick"
    depends_on: ["EXIST-3153"]
    spec_ref: "Spec 1 §5.3 (PP-05, C2B-05); Spec 3 §3.3; .github/workflows/publish.yml:30; .readthedocs.yaml:13,17"
    acceptance_criteria:
      - "Update publish.yml python-version to '3.13' matching pyproject.toml:14."
      - "Update .readthedocs.yaml to install PyPI openmmtools and set fail_on_warning: true."
      - "Add sphinx-build -W --keep-going -b html docs/source docs/_build/html to .github/workflows/ci.yml."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Automated docs & Python 3.13 wheel release pipeline"

  - local_id: "W0-BRANCH-MERGE"
    existing_id: null
    action_type: "backlog.add"
    title: "Quarantine legacy L40S NVE/MPS JSON blocks and execute feat/lever4-sub80us -> main merge gate"
    category: "infrastructure"
    priority: "P1"
    difficulty: "standard"
    depends_on:
      - "EXIST-7219"
      - "EXIST-2799"
      - "EXIST-4022"
      - "EXIST-3153"
      - "EXIST-3279"
      - "EXIST-3972"
      - "EXIST-3601"
      - "W0-SLURM-HYGIENE"
      - "W0-BATHOS-SIDECARS"
      - "W0-CI-RTD-PUBLISH"
    spec_ref: "Spec 1 §4.1 (C2B-01); Spec 3 §1.1, §4"
    acceptance_criteria:
      - "Quarantine ONLY l40s_ensemble_nve_mps.json (32x/1024x ns/day) and l40s_tracks_abc_ffi_nve_mps.json:1287-1313 NVE section; preserve bench_lever4_ensemble_nve_and_mps.py:216-217,475-476 and l40s_tracks_abc_pallas_nve.json."
      - "Pass python3 scripts/ci/import_graph.py, ruff check src/, ty check, and pytest -m 'not slow'."
      - "Merge feat/lever4-sub80us cleanly to main."
    bathos_campaign_or_sidecar: "outputs/profiling/l40s/lever4_e2e/ provenance ledger"
    publication_deliverable: "Clean main baseline for Waves 1-4"

  - local_id: "W1-COULOMB-CUTOFF-FIX"
    existing_id: null
    action_type: "debt.add"
    title: "Fix _coulomb_energy_masked to enforce cutoff for method in ('cutoff', 'pme', 'ewald')"
    category: "bug"
    priority: "P1"
    difficulty: "quick"
    depends_on: ["W0-BRANCH-MERGE"]
    spec_ref: "Spec 3 §3.2; src/prolix/batched_energy.py:334"
    acceptance_criteria:
      - "Change batched_energy.py:334 condition to if method in ('cutoff', 'pme', 'ewald') and cutoff is not None and cutoff > 0.0."
      - "Add unit parity test comparing _coulomb_energy_masked against pallas_morton_tile_pairs_energy(..., cutoff=6.0)."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Exact reference cutoff truncation in pure-JAX batched energy"

  - local_id: "W1-NVE-DRAIN-FIX"
    existing_id: null
    action_type: "debt.add"
    title: "Root-cause and fix -0.10 kcal/(mol*ns*dof) NVE drain, move _rm_cmm into _inner_step, and re-enable 9a_ewald_60 NVE"
    category: "bug"
    priority: "P1"
    difficulty: "extended"
    depends_on: ["W0-BRANCH-MERGE"]
    spec_ref: "Spec 1 §2.1, §3.2 (PB-01, PP-03b); Spec 2 §1.3 (item 4), §3.4; Spec 3 §2.2, §3.1.1"
    acceptance_criteria:
      - "Bisect and eliminate -0.10 kcal/(mol*ns*dof) NVE drain (use_hybrid_f32_math=True at settle.py:6747, f32 casts at bench_lever4:752/799, FFI f32 force rounding)."
      - "Execute _rm_cmm inside _inner_step whenever (step_next // cmm_freq) > (step_i // cmm_freq) (ensemble_plan.py:2184-2201) and forward cmm_frequency in simulation.py:3037-3054."
      - "Remove if name != '9a_ewald_60': NVE skip (bench_lever4:1059) and assert |dE/dt| <= 0.001 kcal/(mol*ns*dof) and ||P_COM(t)|| < 1e-6 every step."
    bathos_campaign_or_sidecar: "prolix-tier-ab-nve-fltflt (bench_lever4_ensemble_nve_and_mps.bth.toml)"
    publication_deliverable: "Panel 3 NVE conservation parity with OpenMM CUDA mixed"

  - local_id: "W1-KNOB-DEFAULTS-UNITS"
    existing_id: null
    action_type: "debt.add"
    title: "Promote use_pallas/cutoff_angstrom/nl_update_every/switch_width defaults, remove _DefaultFloat, align 69476.95457, and fail-closed ('single','fltflt')"
    category: "correctness"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W0-BRANCH-MERGE"]
    spec_ref: "Spec 1 §2.1; Spec 2 §1.2, §1.3, §1.4, §2.1-2.3 (AK-01/02/04/10, C2C-01/05)"
    acceptance_criteria:
      - "Promote ProlixOpenMMConfig.use_pallas/use_pallas_pme to bool | None = None; set NonbondedControls.cutoff_angstrom: float | None = None, PallasControls.nl_update_every: int | None = None (preserving EnsemblePlan 20 default), switch_width=0.0, pme_alpha=None, lj_combining_rule=None."
      - "Deprecate _DefaultFloat (config.py:71) and align BAR_PER_AKMA_PRESSURE (units.py:104) & KCAL_MOL_PER_A3_TO_BAR (observables.py:18) to 69476.95457."
      - "Fail closed (ValueError) on ('single','fltflt'), ('single','f64'), ('double','f32'|'fltflt'); read PROLIX_BAOAB_ACCUMULATOR in _resolve_baoab_accumulator_mode for mode in (None,'','auto')."
    bathos_campaign_or_sidecar: "scripts/experiments/knob_parity_matrix.bth.toml"
    publication_deliverable: "Consistent zero-approximation knob & unit contract across all frontends"

  - local_id: "W1-PROXIDE-ASSETS"
    existing_id: null
    action_type: "debt.add"
    title: "Migrate all 12 hardcoded proxide/src/proxide/assets paths to tests/_proxide_assets.py / proxide.assets"
    category: "tooling"
    priority: "P2"
    difficulty: "quick"
    depends_on: ["W0-BRANCH-MERGE"]
    spec_ref: "Spec 3 §3.3 (C2B-04, PP-11)"
    acceptance_criteria:
      - "Migrate all 11 scripts (simulate_1uao_implicit, validate_explicit_l2, simulate_explicit_rust, diagnose_simulation, diagnose_min_convergence, diagnose_fire_nan, benchmark_gb_forces, profile_run_simulation, compare_minimizers, profile_step, simulate_1uao_settle) plus tests/test_zz_sweep_1_5.py:33."
      - "Verify zero occurrences of hardcoded proxide/src/proxide/assets remain across scripts/ and tests/."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Clean installed-wheel script execution"

  - local_id: "EXIST-1170"
    existing_id: "#1170"
    action_type: "update_existing"
    title: "Fix CMAP padding to mb (not cb) and unify 5/8-col CMAP layout in system.py for 1UAO parity"
    category: "bug"
    priority: "P3"
    difficulty: "quick"
    depends_on: ["W0-BRANCH-MERGE"]
    spec_ref: "Spec 3 §3.3; src/prolix/physics/system.py:1203-1230, 1393-1404"
    acceptance_criteria:
      - "Pad cmap_energy_grids to mb instead of cb and normalize 5/8-column CMAP parsing."
      - "Verify solvate_protein_to_bundle(1UAO) matches OpenMM CMAP energy < 1e-4 kcal/mol."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Clean 1UAO_2k & CHARMM36 CMAP parity (Tier D4)"

  - local_id: "W1-FAILCLOSED-DISPATCH"
    existing_id: null
    action_type: "debt.add"
    title: "Wire orthogonal backend, accumulator_mode, cutoff_elec, and fail-closed guards across ProlixContext, ProlixBatchSimulation, converter, EnsemblePlan, and ffi"
    category: "reliability"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W1-KNOB-DEFAULTS-UNITS"]
    spec_ref: "Spec 2 §1.3, §2.1-2.4 (AK-05/06/07, PB-03); Spec 3 §1.1, §3.2"
    acceptance_criteria:
      - "Expand ProlixOpenMMConfig (44->49) and KnobSurface (92->99) with backend, accumulator_mode, cutoff_elec_angstrom, split_coulomb_only_tiles, predictive_skin, skin_angstrom, and nl_update_every."
      - "Wire ffi_spme_fused_f32, accumulator_mode, lj_combining_rule, and non-'pallas' _nonbonded_engine in ProlixContext; populate all sub-surfaces in ProlixBatchSimulation._build_knob_surface and forbid silent downgrade in step()."
      - "Validate cutoff_elec <= cutoff_lj and getPMEParameters() in converter.py; wire compute_openmm_pme_params / compute_prolate_p1_grid_dims and unconditional eff_ks in EnsemblePlan; fail closed in src/prolix/ffi/ when backend=='cuda_ffi'."
    bathos_campaign_or_sidecar: "scripts/experiments/knob_parity_matrix.bth.toml"
    publication_deliverable: "Zero-silent-downgrade orthogonal dispatch across all entry points"

  - local_id: "W1-EXPORT-PURE-PARITY"
    existing_id: null
    action_type: "debt.add"
    title: "Remediate make_energy_fn_pure parity gaps, update test_export_roundtrip.py for export_langevin_step, and unify num_stages=1 in export.py"
    category: "correctness"
    priority: "P2"
    difficulty: "standard"
    depends_on: ["W1-COULOMB-CUTOFF-FIX", "W1-KNOB-DEFAULTS-UNITS"]
    spec_ref: "Spec 2 §1.3 (item 5, AK-03, AK-09); Spec 3 §1.2; src/prolix/physics/system.py:527,686-702; src/prolix/export.py:92-102"
    acceptance_criteria:
      - "Replace truncated 332.0637 with prolix.constants.COULOMB_CONSTANT, thread params.pme_alpha into SPME/NL, forward _lj_sw when neighbor is None, and support pme_order/combining/RF/Prolate/LJ-PME/exceptions in make_energy_fn_pure."
      - "Update tests/test_export_roundtrip.py:64-67 to verify export_langevin_step roundtrip StableHLO lowering (<50 MiB, zero forbidden custom_call targets)."
      - "Unify num_stages=1 in export.py:92-102 where pointer-loop register spilling occurs."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Panel 4 StableHLO/WASM portable export parity"

  - local_id: "W1-REDSOX-BEHAVIORAL"
    existing_id: null
    action_type: "backlog.add"
    title: "Execute atomic 6-file redsox U1/U5 remediation, sync knob_governance docs/claims, and land behavioral sensitivity + NC-KB-1..5 matrix"
    category: "testing"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W1-FAILCLOSED-DISPATCH", "W1-EXPORT-PURE-PARITY"]
    spec_ref: "Spec 2 §3.1-3.4 (AK-08, C2C-04, C2B-03/05)"
    acceptance_criteria:
      - "Split lower_knob_surface into knob_lowering.py, introduce UNIMPLEMENTED_FAIL_CLOSED_KNOBS in pending_knobs.py, update ReachabilityResult.passed (redsox_adapter.py:317-322) + SUPERSET_ALIAS_MAP, redsox.toml, test_knob_superset_parity.py, and test_redsox_openmm_knob_governance.py atomically."
      - "Update knob_parity_matrix.bth.toml, .bth/claims/knob-governance-matrix.claim.toml (99/49 counts + SQL gates), and docs/source/guides/knob_governance.md."
      - "Pass tests/governance/test_knob_behavioral_sensitivity.py across all 9 sub-surfaces and fail-closed controls NC-KB-1..5."
    bathos_campaign_or_sidecar: "scripts/experiments/knob_parity_matrix.bth.toml + .bth/claims/knob-governance-matrix.claim.toml"
    publication_deliverable: "Spec 2 behavioral governance table bound to maraxiom"

  - local_id: "W1-TIER-A-DECOMP"
    existing_id: null
    action_type: "backlog.add"
    title: "Implement 2-context OpenMM per-term force isolation, Tier A0/A1 bounds, #4027 margin-burn ratchets, and C-1..C-7 controls"
    category: "testing"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W1-NVE-DRAIN-FIX", "W1-FAILCLOSED-DISPATCH"]
    spec_ref: "Spec 1 §3.1, §5.2 (PB-03, PB-06, C2C-07)"
    acceptance_criteria:
      - "Decompose OpenMM group 5 using two auxiliary double contexts (lj, coulomb_direct, coulomb_recip, exceptions_14, bonded) into compute_subgroup_force_parity."
      - "Enforce Tier A0 (force_rel_l2 <= 5e-4, solute_max_abs <= 0.15) separate from Tier A1 (9a_ord3_60 <= 1.0e-3, 7a_ord3_54 <= 3.0e-3, solute_max_abs <= 0.30) and #4027 margin_burn_delta <= +0.05."
      - "Verify synthetic controls C-1..C-7 and C+2 pass automated CI/probe checks."
    bathos_campaign_or_sidecar: "scripts/benchmarks/run_kernel_opt_probe.bth.toml"
    publication_deliverable: "Panel 3 per-term & margin-burn anti-gaming bars"

  - local_id: "W1-PALLAS-ABLATION"
    existing_id: null
    action_type: "debt.add"
    title: "Run 2x2x2 Pure-Pallas +0.0263 ms/rep factorial ablation on L40S and close regression back to <= 0.160 ms/rep"
    category: "performance"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W1-NVE-DRAIN-FIX"]
    spec_ref: "Spec 3 §3.1.2 (C2B-03)"
    acceptance_criteria:
      - "Run 2x2x2 factorial ablation (solute_constraints in {0, 1221} x PROLIX_TILE_SORT_ORDER x git_sha in {064ba54d, 3538cb0}) on L40S 7a_ord3_54 (B in {1, 16, 32}) with n_trials >= 5 and 95% CIs."
      - "Fuse solute RATTLE into BAOAB blocks or remediate 3538cb0 regression to achieve <= 0.160 ms/rep at B=32."
    bathos_campaign_or_sidecar: "lever4-pallas-ablation"
    publication_deliverable: "Spec 3 Track B Pallas ablation table in maraxiom"

  - local_id: "W2-FFI-CACHE-HYGIENE"
    existing_id: null
    action_type: "debt.add"
    title: "Add bounded max-4/device LRU eviction in CachedSpmePlan and wire prolix_ffi_release_caches into _clear_caches"
    category: "reliability"
    priority: "P1"
    difficulty: "quick"
    depends_on: ["W1-REDSOX-BEHAVIORAL"]
    spec_ref: "Spec 1 §4.1; Spec 3 §2.2, §3.2 (PP-08, C2B-06); src/prolix/ffi/spme_cuda.cu:98-102"
    acceptance_criteria:
      - "Enforce max 4 CachedSpmePlan entries per device with LRU eviction in spme_cuda.cu."
      - "Expose prolix_ffi_release_caches and invoke it inside _clear_caches(clear_jax=True) in bench_lever4_ensemble_nve_and_mps.py:345 and bench_v34_system_ladder.py:95."
    bathos_campaign_or_sidecar: "bench_lever4_ensemble_nve_and_mps.bth.toml & bench_v34_system_ladder.bth.toml"
    publication_deliverable: "Clean multi-grid/multi-B VRAM measurements for Panel 1"

  - local_id: "EXIST-4018"
    existing_id: "#4018"
    action_type: "update_existing"
    title: "Implement decoupled rc_elec < rc_lj, 30-bit bit-30 water-H sort, WarpCoulombOnlyTilePairsKernel, and 3-class predictive skin"
    category: "performance"
    priority: "P1"
    difficulty: "extended"
    depends_on: ["W1-TIER-A-DECOMP", "W1-PALLAS-ABLATION"]
    spec_ref: "#4018 Spec §2-5; Spec 3 §2.1"
    acceptance_criteria:
      - "Clamp _serpentine_grid2d_encode_jax (nx*ny<=2048), pack bit-30 eps==0 bucket and CHUNK_MASK_HAS_LJ = 1<<5, and dispatch low-register WarpCoulombOnlyTilePairsKernel in warp_nonbonded.cu."
      - "Preserve cutoff_lj in lj_dispersion_tail_energy, NPT c_tail, lj_switch_width, and lj_pme; keep kKeepExcl && (is_full||is_14) to cut_lj_sq."
      - "Precompute atom_skin_class in settle.py and run zero-host-sync k_safe (chunk_k_max=40) with 0 missed pairs in #4022 12-step sin^2."
    bathos_campaign_or_sidecar: "lever4-4018-4021-composition"
    publication_deliverable: "Panel 1/2 sub-80 us/rep L40S direct kernel speedup"

  - local_id: "W2-4018-PALLAS-VJP-EXPORT"
    existing_id: null
    action_type: "backlog.add"
    title: "Propagate #4018 cutoff_elec & CHUNK_MASK_HAS_LJ across Pallas @jax.custom_vjp (nondiff_argnums=15..44) and StableHLO export_context()"
    category: "feature"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["EXIST-4018", "W1-EXPORT-PURE-PARITY"]
    spec_ref: "Spec 2 §1.3 (AK-03); Spec 3 §2.1; #4018 Spec §6"
    acceptance_criteria:
      - "Shift nondiff_argnums to range(15, 45) on _pallas_bonded_and_tile_pairs_energy_diff and thread cutoff_elec + pair_chunk_mask through _fwd/_bwd, pallas_tile_pairs_param_grads, and pallas_morton_tile_pairs_forces JVP."
      - "Fix in_export_context() else branch (pallas_tile_pairs.py:2019-2030) to set CHUNK_MASK_HAS_LJ identically to GPU discovery."
      - "Add decoupled cutoff_elec + split_coulomb_only_tiles=True energy & jax.grad tests to tests/test_stablehlo_export_guardrails.py."
    bathos_campaign_or_sidecar: "lever4-4018-4021-composition"
    publication_deliverable: "Panel 4 Track B differentiable & WASM-portable #4018 parity"

  - local_id: "EXIST-4021"
    existing_id: "#4021"
    action_type: "update_existing"
    title: "Implement Track B4 multi-stream Direct||SPME||Bonded (explicit_forces_fused_f32), bonded_cuda.cu, and 18-buffer/dual-offset CUB skin rebuild"
    category: "performance"
    priority: "P1"
    difficulty: "extended"
    depends_on: ["W2-FFI-CACHE-HYGIENE", "EXIST-4018"]
    spec_ref: "#4021 Spec §3-8; Spec 3 §2.2 (PP-04, C2C-02)"
    acceptance_criteria:
      - "Implement header-only cuda_kernels.cuh, bonded_cuda.cu, explicit_forces.cu (prolix_explicit_forces_fused_f32 zeroing d_e_spme & d_e_bnd, disjoint d_f_spme/d_f_bnd, cudaEventDisableTiming), and zero-prolix.* explicit_forces.py."
      - "Implement skin_rebuild_cuda.cu (prolix_morton_skin_rebuild_guarded_f32) aliasing all 18 buffers (incl. sig_half_m & sq_eps_m) and using dual length-B d_begin_offsets[B] + d_end_offsets[B] for CUB DeviceSegmentedRadixSort."
      - "Pass 2,000-step CUDA Graph capture soak and hit DHFR_24k B=32 < 0.080 ms/rep hard gate (target <= 0.065 ms/rep) on L40S."
    bathos_campaign_or_sidecar: "lever4-4018-4021-composition"
    publication_deliverable: "Panel 1/2 sub-80 us/rep L40S steady-state engine"

  - local_id: "W2-BAOAB-FLTFLT-CUDA"
    existing_id: null
    action_type: "backlog.add"
    title: "Implement baoab_cuda.cu & --ftz=false baoab_fltflt_cuda.cu behind zero-prolix.* prolix.ffi.integrator with TwoSum control"
    category: "performance"
    priority: "P1"
    difficulty: "extended"
    depends_on: ["W1-NVE-DRAIN-FIX", "EXIST-4021"]
    spec_ref: "Spec 2 §1.1 (AK-09); Spec 3 §2.2, §3.1.3 (PP-03/04a/09, C2B-07)"
    acceptance_criteria:
      - "Compile baoab_fltflt_cuda.cu as a separate TU with --ftz=false (NO --use_fast_math) and register zero-prolix.* src/prolix/ffi/integrator.py (failing closed in export_context())."
      - "Pass mandatory --ftz=true vs --ftz=false TwoSum subnormal cancellation negative control."
      - "Eliminate >15m Triton fltflt compile wall and achieve DHFR_24k B=1 E2E < 0.145 ms and B=32 mixed/fltflt <= +5% of single."
    bathos_campaign_or_sidecar: "lever4-fltflt-cuda"
    publication_deliverable: "Panel 1 B=1 latency & Panel 3 fast fltflt NVE"

  - local_id: "W2-BLACKWELL-SM120"
    existing_id: null
    action_type: "debt.add"
    title: "Root-cause Blackwell sm_120 46.4 MB/rep VRAM inflation and B=32 0.0738 vs 0.0478 ms/rep OpenMM MPS gap"
    category: "performance"
    priority: "P2"
    difficulty: "standard"
    depends_on: ["EXIST-4021", "W2-BAOAB-FLTFLT-CUDA"]
    spec_ref: "Spec 1 §4.1; Spec 3 §1.1 (PP-06)"
    acceptance_criteria:
      - "Profile RTX PRO 6000 (sm_120) with --xla_gpu_shard_autotuning=false and isolate 46.4 vs 21.6 MB/rep VRAM delta and kernel bottleneck vs OpenMM MPS."
      - "Land targeted fix or documented Blackwell architectural attribution in maraxiom manifest."
    bathos_campaign_or_sidecar: "lever4-blackwell-sm120"
    publication_deliverable: "Panel 1 Blackwell sm_120 throughput & VRAM Pareto"

  - local_id: "EXIST-4019"
    existing_id: "#4019"
    action_type: "update_existing"
    title: "Execute gated Stage 0 falsification for BCC 2-coset Ewald mesh + subwarp FFT inside #4021 stream_spme"
    category: "research"
    priority: "P2"
    difficulty: "extended"
    depends_on: ["EXIST-4021", "W2-4018-PALLAS-VJP-EXPORT"]
    spec_ref: "Spec 3 §2.3; #4018 / #4021 follow-on"
    acceptance_criteria:
      - "Verify synthetic controls (+1 analytic Madelung; -1 un-re-tuned k-vectors / N > K_subwarp_max bypass)."
      - "Pass ALL of G1 (elec_rel_rms <= 5e-4, NPT <rho>/P_recip +/-0.5%), G2 (NPT & >113 A coverage), and G3 (>= 1.25x SPME speedup AND >= 5% E2E reduction inside #4021) on dhfr_24k, else KILL."
    bathos_campaign_or_sidecar: "lever4-4019-stage0"
    publication_deliverable: "Spec 3 §2.3 BCC Stage-0 go/kill attestation"

  - local_id: "EXIST-4020"
    existing_id: "#4020"
    action_type: "update_existing"
    title: "Execute gated Stage 0 falsification for sm_80+ FP16 Tensor-Core conservative tile screening"
    category: "research"
    priority: "P2"
    difficulty: "extended"
    depends_on: ["EXIST-4021"]
    spec_ref: "Spec 3 §2.3 (PB-06)"
    acceptance_criteria:
      - "Pass G1 (0 FN across 100 perturbed frames + adversarial corner-AABB r_cut+skin-1e-4 + 10k MD + #4022 sin^2 + under-padded -1 control), G2 (<= 1.05x FP inflation vs FP32 AABB), and G3 (>= 1.5 us/step or >= 2% E2E amortized over k_safe), else KILL."
    bathos_campaign_or_sidecar: "lever4-4020-stage0"
    publication_deliverable: "Spec 3 §2.3 FP16 TC Stage-0 go/kill attestation"

  - local_id: "EXIST-835"
    existing_id: "#835"
    action_type: "update_existing"
    title: "Propagate work_dtype = positions.dtype across flash_explicit.py for full float64 VJP support"
    category: "correctness"
    priority: "P3"
    difficulty: "standard"
    depends_on: ["W1-EXPORT-PURE-PARITY"]
    spec_ref: "Spec 3 §3.3; src/prolix/physics/flash_explicit.py:148-415"
    acceptance_criteria:
      - "Replace all hardcoded float32 casts in flash_explicit.py chunked kernels with work_dtype = positions.dtype."
      - "Pass eqx.filter_grad / jax.grad parity test under jax_enable_x64=True."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Clean float64 differentiable reference path"

  - local_id: "EXIST-832"
    existing_id: "#832"
    action_type: "update_existing"
    title: "Verify end-to-end jax_enable_x64=True SPME + flash gradient accumulation parity once #835 closes"
    category: "correctness"
    priority: "P3"
    difficulty: "quick"
    depends_on: ["EXIST-835"]
    spec_ref: "Spec 3 §3.3; .praxia/docs/decisions/260717_b1-connect-existing-engines-scope.md"
    acceptance_criteria:
      - "Run full force_fn_from_bundle + SPME x64 gradient test without autouse x64-disable workaround and confirm zero dtype TypeError."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Clean double-precision gradient test coverage"

  - local_id: "EXIST-567"
    existing_id: "#567"
    action_type: "update_existing"
    title: "Resolve dispatch_n_atoms multi-axis N_REPLICAS/N_TEMPERATURES wiring or scope to FittingPlan"
    category: "architecture"
    priority: "P3"
    difficulty: "quick"
    depends_on: ["W1-FAILCLOSED-DISPATCH"]
    spec_ref: "Spec 3 §3.3; src/prolix/api/ensemble_dispatch.py:157"
    acceptance_criteria:
      - "Either wire dispatch_n_atoms into EnsemblePlan multi-axis N_REPLICAS/N_TEMPERATURES dispatch or explicitly scope/document it for FittingPlan."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Clean multi-axis ensemble dispatch API"

  - local_id: "W3-TIER-B-NVE"
    existing_id: null
    action_type: "backlog.add"
    title: "Execute confirmatory Tier B >= 100 ps (1 fs & 2 fs) NVE conservation suite across single, mixed/fltflt, and mixed/f64"
    category: "testing"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W2-BAOAB-FLTFLT-CUDA", "W2-4018-PALLAS-VJP-EXPORT"]
    spec_ref: "Spec 1 §3.2; Spec 3 §3.1.1"
    acceptance_criteria:
      - "Run >= 100 ps (100,000 x 1 fs and 50,000 x 2 fs with HBonds+SETTLE) on DHFR_24k across single, mixed/fltflt, and mixed/f64 vs OpenMM CUDA mixed."
      - "Pass |dE/dt| <= 0.001 kcal/(mol*ns*dof), etot_to_pe_std_ratio <= 0.02, and |drift(fltflt)-drift(f64)| <= 0.0005 under --mode confirmatory."
    bathos_campaign_or_sidecar: "prolix-tier-ab-nve-fltflt (bench_lever4_ensemble_nve_and_mps.bth.toml)"
    publication_deliverable: "Panel 3 confirmatory NVE drift & fltflt parity data"

  - local_id: "W3-TIER-C-MULTINS"
    existing_id: null
    action_type: "backlog.add"
    title: "Implement tau_int/N_eff + whole-water MIC eps_0 (with C-8 control) and execute confirmatory Tier C multi-ns battery"
    category: "testing"
    priority: "P1"
    difficulty: "extended"
    depends_on: ["W3-TIER-B-NVE"]
    spec_ref: "Spec 1 §3.3, §5.2 (PB-04, PB-08, C+1, C-8)"
    acceptance_criteria:
      - "Implement tau_int/N_eff subsampling + 95% block-bootstrap CIs and compute_water_static_dielectric whole-water MIC unwrapping in _release_observables_helpers.py, verifying C-8 atom-wrapping control trips parity."
      - "Run >= 5 ns TIP3P (<rho> within 0.005 g/cm^3, g_OO, D_PBC/D_inf, kappa_T, eps_0), >= 5 ns B=16 ACE-ALA-NME PMF (JS <= 0.02, |Delta F| <= 0.3 kcal/mol), and >= 1 ns DHFR_PME & Holo_DHFR vs OMM-A/B & Prolix-A/B (C+1)."
    bathos_campaign_or_sidecar: "prolix-tier-c-multi-ns (validate_release_physics_and_observables.bth.toml)"
    publication_deliverable: "Panel 3 multi-ns thermodynamic & structural parity (replaces audit Tables 7.3b/c)"

  - local_id: "W3-TIER-D-OOD"
    existing_id: null
    action_type: "backlog.add"
    title: "Build and execute 8-regime Tier D held-out/OOD fast-path activation suite emitting fast_path_activation_manifest"
    category: "testing"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W3-TIER-B-NVE", "EXIST-832", "EXIST-567"]
    spec_ref: "Spec 1 §3.4 (PB-08)"
    acceptance_criteria:
      - "Verify all 8 OOD regimes: NPT barostat, triclinic fast path (D-18), TIP4P-Ew (asserting zero NaN in COM removal for m_M==0), CHARMM CMAP (first_is_psi=False), positional/flat-bottom restraints, >113 A box, softcore lambda!=1, and checkpoint resume (force RMSE within the measured noise floor, D-16 + 100-step continuity)."
      - "Emit complete fast_path_activation_manifest under --mode confirmatory."
    bathos_campaign_or_sidecar: "prolix-tier-d-ood (validate_tier_d_ood.bth.toml)"
    publication_deliverable: "OOD fast-path activation table & negative-control proof"

  - local_id: "W4-PUB-BENCHMARKS"
    existing_id: null
    action_type: "backlog.add"
    title: "Execute confirmatory multi-engine publication benchmarks (OpenMM MPS, acemd-engine, JAX-MD, gated cuPotential) across Panels 1-4"
    category: "research"
    priority: "P1"
    difficulty: "extended"
    depends_on: ["W2-BLACKWELL-SM120", "EXIST-4019", "EXIST-4020", "W3-TIER-C-MULTINS", "W3-TIER-D-OOD"]
    spec_ref: "Spec 1 §4.1, §4.2, §5.1"
    acceptance_criteria:
      - "Run 1UAO_2k, DHFR_24k, 1AKE_45k, ApoA1_92k (B=1..128) on L40S, H200, Blackwell sm_120, and A100 reporting ms/step/rep, ns/day agg, T_compile + T_MD, VRAM/rep, and BaselineParityDeclaration."
      - "Enforce require_openmm_cuda_context, matched single & mixed OpenMM MPS, annotated matched+stock acemd-engine, and written NVIDIA sign-off per LICENSE-cupo.txt §§2.7/2.11/2.12 before any cuPotential numbers."
    bathos_campaign_or_sidecar: "prolix-pub-panels (bench_v33/v34/v35/v36/v39/e2e_buckets .bth.toml)"
    publication_deliverable: "Panels 1-4 primary multi-engine throughput, VRAM, & AD datasets"

  - local_id: "W4-BATHOS-ATTESTATION"
    existing_id: null
    action_type: "backlog.add"
    title: "Promote confirmatory bathos campaigns to publication_locked claim tier and sync cluster logs"
    category: "tooling"
    priority: "P1"
    difficulty: "quick"
    depends_on: ["W4-PUB-BENCHMARKS", "W3-TIER-C-MULTINS", "W3-TIER-D-OOD"]
    spec_ref: "Spec 1 §5.3"
    acceptance_criteria:
      - "Pull all Engaging runs via bth sync engaging --pull and verify clean git_sha, git_dirty=false, n_algedonic_signals=0, and controls_held=true across C+1..C+2 & C-1..C-8."
      - "Promote all publication campaigns to claim_tier='publication_locked'."
    bathos_campaign_or_sidecar: "All prolix-* and lever4-* confirmatory campaigns"
    publication_deliverable: "Auditable confirmatory bathos provenance catalog"

  - local_id: "W4-DOCS-WHEEL-RELEASE"
    existing_id: null
    action_type: "backlog.add"
    title: "Complete Sphinx ffi.md/installation.md docs, RTD sphinx-build -W gate, NOTICE file, and PyPI Python 3.13 + CUDA wheel release"
    category: "documentation"
    priority: "P2"
    difficulty: "standard"
    depends_on: ["W0-CI-RTD-PUBLISH", "W1-PROXIDE-ASSETS", "EXIST-1170", "W2-BAOAB-FLTFLT-CUDA"]
    spec_ref: "Spec 1 §5.3; Spec 3 §3.3 (PP-05, C2B-05)"
    acceptance_criteria:
      - "Create docs/source/ffi.md, update docs/source/installation.md:101 (num_stages=1), pass sphinx-build -W --keep-going -b html docs/source docs/_build/html locally and on ReadTheDocs."
      - "Verify BSD-3/MIT NOTICE file and publish Python 3.13 sdist/wheels + CUDA wheel artifact."
    bathos_campaign_or_sidecar: "none"
    publication_deliverable: "Public v1.0 PyPI/CUDA release & ReadTheDocs documentation"

  - local_id: "W4-MARAXIOM-BUNDLE"
    existing_id: null
    action_type: "backlog.add"
    title: "Build maraxiom manifest validator and generate publication-locked figure/table manifest bundle for Panels 1-4"
    category: "tooling"
    priority: "P1"
    difficulty: "standard"
    depends_on: ["W4-BATHOS-ATTESTATION", "W4-DOCS-WHEEL-RELEASE"]
    spec_ref: "Spec 1 §5.3 (PP-10); Spec 2 §3.3; Spec 3 §3.3, §4"
    acceptance_criteria:
      - "Implement maraxiom figure-manifest validator verifying claim_tier >= 'confirmatory', bathos_run_ids, bth sql tag queries, artifact_sha256 digests, BaselineParityDeclaration hash, openmm_cuda_guard counts, and negative_controls_verified=true."
      - "Emit final maraxiom manifests covering Panels 1-4, Spec 2 knob-governance matrix, and Spec 3 ablation/Stage-0 tables."
    bathos_campaign_or_sidecar: "prolix-pub-panels + knob-governance-matrix.claim.toml"
    publication_deliverable: "Publication-locked maraxiom figure & reproducibility bundle"
```
