# NVIDIA L40S Closed-Loop Kernel Optimization Baseline & Triage Report

**Date**: 2026-11-30  
**Target Hardware**: NVIDIA L40S (`46068 MiB` VRAM, `sm_89` Ada Lovelace, 1:64 FP64:FP32 throughput ratio)  
**Branch / Worktree**: `feat/kernel-opt-loop-harness` (`/home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix`)  
**Software Stack**: `jax==0.10.2`, `jaxlib==0.10.2`, `xtrax==0.4.1b11`, `ptxas` from `nvidia-cuda-nvcc-cu12` (`PTXAS` resolved on cluster)  
**Bathos Campaign**: `a5e20901-6504-47c2-a771-8fa8385d15f3`

---

## 1. Executive Summary

We completed closed-loop GPU baseline profiling and verification across all **7 Prolix Pallas kernels (21 Stage-2 cells)** on Engaging NVIDIA L40S nodes (`node3406`, `node3005`, `node3302`), plus Pass A/B/C instrumentation, `ptxas` register/spill capture, StableHLO export guardrails, negative/corruption/work-drop controls, and self-noise checks:

1. **Controls & Instrumentation Validated (Jobs `31096491`, `31117929`, `31141852`)**:
   - `controls_held = true`, `work_drop_rejected = true`, `self_noise_ok = true`, `n_algedonic_signals = 0`.
   - Negative controls cleanly separated host-loop overhead from `jax.vmap` on L40S (`B=4`: `3.25` vs `0.25` `exec_per_element`, `2.508 ms` vs `0.0649 ms/unit`; `B=16`: `3.0625` vs `0.0625` `exec_per_element`, `2.576 ms` vs `0.0574 ms/unit`).
   - All 21 `.diag.json` files contain non-empty Pass B scopes (`0` empty), and all 21 cells captured PTX resource usage directly from `ptxas` (`ptx_spill_source = "ptxas"`).
2. **21 / 21 Baseline Cells Currently Pass Parity, Controls, VJP, and StableHLO Export**:
   - Job 2 (`31117929`, SHA `5c841b98`) passed **19 / 21** cells across all 7 kernels (`0` OOMs) and surfaced **2 probe-contract calibration gaps** in `bonded_all_fused` VJP (`box` PBC straddling) and `baoab_interstep` single-precision SETTLE momentum (`float32` `(r_con - r_unc)/(dt/2)` ULP cancellation).
   - After fixing both probe calibrations in commit `94bbf73b` and verifying locally (`31/31` profiling tests + CPU `dhfr_24k` parity), Job 3 (`31141852`, SHA `94bbf73b`) passed **4 / 4** re-verified cells across `bonded_all_fused` (`vjp_parity_status = "pass"`, `parity_vjp_rel_err <= 2.32e-7`) and `baoab_interstep` (`non_degeneracy_status = "pass"`), bringing the on-disk L40S Stage-2 baseline corpus to **21 / 21 passing cells**.
3. **Top L40S Hardware Bottlenecks Identified for Tier-3 Optimization**:
   - **Priority 1 (`spme_spread_gather` / `e2e_explicit_step`) — 255-Register Ceiling & 4 KB Local-Memory Spill**: Both standalone SPME cells hit `ptxas_regs_max = 255` and spill `4092 B` (`ptx_vregs_max = 9831`, `ptx_lmem_bytes_max = 28 B`). All 8 `e2e_explicit_step` cells inherit this same SPME ceiling (`255` regs, `4088–4092 B` spill). Addressed on prepared branch `feat/opt-spme-pallas` (`f6c235ec`).
   - **Priority 2 (`baoab_interstep` / `e2e_explicit_step`) — 6.5× Device / 3.46× Wall Mixed-vs-Single Slowdown**: Switching `baoab_interstep` (`dhfr_24k B=1`) from `single` to `mixed` increases device time from `0.0781 ms` to `0.5057 ms` (**6.47×**, step `0.1742 ms` -> `0.6028 ms`, **3.46×**; registers `151` -> `232`), explaining `+0.4276 ms` (**94.6%**) of the `+0.4519 ms` `e2e_explicit_step` `dhfr_24k B=1` device jump (`0.5878 ms` -> `1.0396 ms`, ratio `1.626×` total step). Partially targeted by `feat/opt-settle-bonded` (`71346539`) and Ada `1:64` FP64 pipe limits (with mixed FP32 math / compensated accumulators as follow-up).
   - **Priority 3 (`morton_tile_pairs` / `e2e_explicit_step`) — `dhfr_24k B=16` Dominant Compute Kernel & `B=1 -> 16` Sublinear Scaling on Small Boxes**: At `dhfr_24k B=16` (`single`), `morton_tile_pairs` takes `8.1452 ms` device (`8.1684 ms` step, `1019.01 MB` VRAM) out of `8.9991 ms` e2e device (**90.5%**), with `0 B` spill (`225–233` regs). Conversely, on `1uao_2k`, `morton_tile_pairs` `B=1 -> 16` scales poorly (`eta_rep = 3.612`), and e2e `1uao_2k` shows `eta_rep = 6.124` (`single`) and `7.852` (`mixed`) with `29.5%–65.6%` host overhead share.
   - **Priority 4 (`ragged_tile_pairs` & `gbsa_tile`) — Ragged Water Dispatch & GBSA Tile Kernel Efficiency**: `ragged_tile_pairs` (`triclinic_water`, `B=1 -> 4`) has `eta_rep = 2.771` (`0.1327 ms` -> `0.1916 ms`, host share `119.5%`) and `168` regs (`0 B` spill); `gbsa_tile` (`gbsa_5dfr B=1`) takes `0.2419 ms` step / `0.1685 ms` device at `192` regs (`0 B` spill). Addressed on prepared branches `feat/opt-ragged-tile-pairs` (`a8048280`) and `feat/opt-gbsa-tile` (`ba4694d2`).

---

## 2. Engaging Cluster Provenance

| Run | Mode / Scope | Slurm Job ID | `myxcel` Job ID | Node & GPU | Git SHA | Bathos Run ID | Outcome |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| Job 1 | `controls` (negative, work-drop, corruption, `morton_tile_pairs.dhfr_24k.B1.single`) | `31096491` | `261130-9f985f` | `node3406`, NVIDIA L40S (`46068 MiB`) | `371c8ceb370588fa3c24d5433be6fc8a4367f1dc` | `98246659-e646-4f6e-9068-8daf0b114ce8` | `COMPLETED` (`exit_code=0`), wall `67.22 s`, `controls_held=true` |
| Job 2 | `baseline` (all 7 kernels, 21 Stage-2 cells) | `31117929` | `261130-d9785d` | `node3005`, NVIDIA L40S (`46068 MiB`) | `5c841b98619ca7e969008a1642a52deb9be81fb2` | `f41cbe76-e022-4be3-84b6-6d3d74aa455d` | 19/21 cells passed, wall `2577.70 s` (`exit_code=1` due to 2 probe-calibration failures) |
| Job 3 | `baseline` re-verification (`bonded_all_fused`, `baoab_interstep` — 4 cells) | `31141852` | `261130-f24b5e` | `node3302`, NVIDIA L40S (`46068 MiB`) | `94bbf73bf3ed25b5293db5e932c33a6ce8b699b5` | `f0238f9c-db25-4ad1-ad0c-0cc64c12ca09` | `COMPLETED` (`exit_code=0`, `gpu_baseline_complete`), wall `569.84 s`, `4/4` passed |

- **Artifact directory**: [outputs/profiling/l40s/](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/outputs/profiling/l40s/)
  - Controls summary: [l40s_controls_summary.json](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/outputs/profiling/l40s/l40s_controls_summary.json)
  - Full 21-cell baseline summary (Job 2): [l40s_baseline_summary.json](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/outputs/profiling/l40s/l40s_baseline_summary.json)
  - Targeted 4-cell re-verification summary (Job 3): [l40s_reverify_summary.json](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/outputs/profiling/l40s/l40s_reverify_summary.json)
  - Bathos local catalog synced via `bth sync engaging --pull` (`0` quarantined events).

---

## 3. Complete 21-Cell Stage-2 L40S Baseline Table

All values below reflect the current pulled [baselines/*.prod.json](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/outputs/profiling/l40s/baselines/) and [diagnostics/*.diag.json](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/outputs/profiling/l40s/diagnostics/) records (`17` cells at `5c841b98` from Job 2 + `4` re-verified `bonded_all_fused` / `baoab_interstep` cells at `94bbf73b` from Job 3). Every cell has `non_degeneracy_status=pass`, `corruption_control_status=pass`, `export_guardrail_status=pass`, `ptx_spill_source=ptxas`, and non-empty Pass B scopes.

| Probe ID | SHA | Parity / VJP | Step (ms) | Device (ms) | Host (ms) | VRAM (MB) | Parity Rel Err | `ptxas` Regs | `ptxas` Spill (B) | Top Pass B Scopes (Diag) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `morton_tile_pairs.1uao_2k.B1.single` | `5c841b98` | PASS / `-` | 0.1074 | 0.0392 | 0.1692 | 71.49 | 1.47e-06 | 225 | 0 | `pallas_call.5` (`0.0343 ms`), `loop_select_slice_fusion` (`0.0013 ms`), `morton_tile_pairs_direct` (`0.0012 ms`) |
| `morton_tile_pairs.1uao_2k.B16.single` | `5c841b98` | PASS / `-` | 0.4756 | 0.4098 | 0.2201 | 71.49 | 2.41e-06 | 233 | 0 | `pallas_call.5` (`0.4029 ms`), `morton_tile_pairs_direct` (`0.0029 ms` ×6) |
| `morton_tile_pairs.dhfr_24k.B1.single` | `5c841b98` | PASS / `-` | 0.4885 | 0.4230 | 0.2361 | 71.49 | 2.22e-06 | 225 | 0 | `pallas_call.5` (`0.4167 ms`), `morton_tile_pairs_direct` (`0.0016 ms`) |
| `morton_tile_pairs.dhfr_24k.B16.single` | `5c841b98` | PASS / `-` | 8.1684 | 8.1452 | 0.2450 | 1019.01 | 2.26e-06 | 231 | 0 | `pallas_call.5` (`8.1153 ms`), `morton_tile_pairs_direct` (`0.0090 ms` ×6) |
| `spme_spread_gather.1uao_2k.B1.single` | `5c841b98` | PASS / `-` | 0.1265 | 0.0451 | 0.3199 | 71.49 | 4.47e-08 | **255** | **4092** | `pallas_call.6` (`0.0146 ms`), `fft.0.0` (`0.0066 ms` ×9), `pallas_call.7` (`0.0062 ms`) |
| `spme_spread_gather.dhfr_24k.B1.single` | `5c841b98` | PASS / `-` | 0.1543 | 0.0746 | 0.2848 | 71.49 | 5.22e-08 | **255** | **4092** | `pallas_call.6` (`0.0389 ms`), `pallas_call.7` (`0.0088 ms`), `fft.0.0` (`0.0068 ms` ×9) |
| `bonded_all_fused.1uao_2k.B1.single` | `94bbf73b` | PASS / PASS (`2.32e-07`) | 0.1102 | 0.0412 | 0.3061 | 71.49 | 0.00e+00 | 64 | 0 | `pallas_call.5` (`0.0074 ms`), `wrapped_slice.2` (`0.0011 ms`), `loop_reduce_fusion` (`0.0011 ms`) |
| `bonded_all_fused.dhfr_24k.B1.single` | `94bbf73b` | PASS / PASS (`1.73e-07`) | 0.1145 | 0.0507 | 0.3629 | 71.49 | 0.00e+00 | 64 | 0 | `pallas_call.5` (`0.0075 ms`), `wrapped_slice.2` (`0.0011 ms`), `wrapped_slice` (`0.0011 ms`) |
| `gbsa_tile.gbsa_5dfr.B1.single` | `5c841b98` | PASS / `-` | 0.2419 | 0.1685 | 0.2052 | 71.49 | 5.15e-07 | 192 | 0 | `pallas_call.25` (`0.0673 ms`), `pallas_call.32` (`0.0616 ms`), `pallas_call.18` (`0.0268 ms`) |
| `ragged_tile_pairs.triclinic_water.B1.single` | `5c841b98` | PASS / `-` | 0.1327 | 0.0658 | 0.2197 | 71.49 | 2.43e-06 | 168 | 0 | `pallas_call.5` (`0.0579 ms`), `loop_select_fusion` (`0.0011 ms`), `loop_concatenate_fusion` (`0.0011 ms`) |
| `ragged_tile_pairs.triclinic_water.B4.single` | `5c841b98` | PASS / `-` | 0.1916 | 0.1332 | 0.2289 | 71.82 | 1.39e-06 | 168 | 0 | `pallas_call.5` (`0.1247 ms`) |
| `baoab_interstep.dhfr_24k.B1.single` | `94bbf73b` | PASS / `-` | 0.1742 | 0.0781 | 0.3233 | 71.49 | 9.88e-03 | 151 | 0 | `fusion` (`0.0154 ms` ×6), `fusion.1` (`0.0144 ms`), `pallas_call.35` (`0.0090 ms`) |
| `baoab_interstep.dhfr_24k.B1.mixed` | `94bbf73b` | PASS / `-` | 0.6028 | 0.5057 | 0.2881 | 71.57 | 1.55e-11 | 232 | 0 | `pallas_call.28` (`0.2399 ms`), `pallas_call.35` (`0.1940 ms`), `fusion` (`0.0156 ms` ×6) |
| `e2e_explicit_step.1uao_2k.B1.single` | `5c841b98` | PASS / `-` | 0.2698 | 0.1456 | 0.4435 | 71.49 | 1.59e-03 | **255** | **4092** | `pallas_call.69` (`0.0347 ms`), `pallas_call.79` (`0.0146 ms`), `pallas_call.62` (`0.0087 ms`) |
| `e2e_explicit_step.1uao_2k.B16.single` | `5c841b98` | PASS / `-` | 0.7050 | 0.5677 | 0.4624 | 71.49 | 1.41e-03 | **255** | **4088** | `pallas_call.69` (`0.4042 ms`), `pallas_call.79` (`0.0333 ms`), `pallas_call.80` (`0.0111 ms`) |
| `e2e_explicit_step.1uao_2k.B1.mixed` | `5c841b98` | PASS / `-` | 0.6153 | 0.4824 | 0.3845 | 71.57 | 3.33e-06 | **255** | **4092** | `pallas_call.62` (`0.1626 ms`), `pallas_call.55` (`0.1170 ms`), `pallas_call.92` (`0.0558 ms`) |
| `e2e_explicit_step.1uao_2k.B16.mixed` | `5c841b98` | PASS / `-` | 1.2539 | 1.1201 | 0.3701 | 71.57 | 3.70e-06 | **255** | **4088** | `pallas_call.69` (`0.4039 ms`), `pallas_call.55` (`0.2967 ms`), `pallas_call.62` (`0.1620 ms`) |
| `e2e_explicit_step.dhfr_24k.B1.single` | `5c841b98` | PASS / `-` | 0.7174 | 0.5878 | 0.4227 | 71.49 | 4.80e-04 | **255** | **4092** | `pallas_call.69` (`0.4180 ms`), `pallas_call.79` (`0.0379 ms`), `fusion` (`0.0155 ms` ×6) |
| `e2e_explicit_step.dhfr_24k.B16.single` | `5c841b98` | PASS / `-` | 9.1256 | 8.9991 | 0.4008 | 1030.74 | 1.71e-03 | **255** | **4088** | `pallas_call.69` (`8.1460 ms`), `pallas_call.79` (`0.3616 ms`), `morton_bonded_groups` (`0.0118 ms`) |
| `e2e_explicit_step.dhfr_24k.B1.mixed` | `5c841b98` | PASS / `-` | 1.1665 | 1.0396 | 0.3449 | 71.57 | 1.86e-06 | **255** | **4092** | `pallas_call.69` (`0.4166 ms`), `pallas_call.55` (`0.2052 ms`), `pallas_call.62` (`0.1625 ms`) |
| `e2e_explicit_step.dhfr_24k.B16.mixed` | `5c841b98` | PASS / `-` | 12.9380 | 12.5992 | 0.5713 | 1045.42 | 4.40e-06 | **255** | **4088** | `pallas_call.69` (`8.1523 ms`), `pallas_call.55` (`2.2828 ms`), `pallas_call.62` (`0.6750 ms`) |

*Note on Job 2 vs Job 3 for the 4 re-verified cells*: On Job 2 (`5c841b98`), `bonded_all_fused` timed at `0.1003 ms` (`1uao_2k`) and `0.1127 ms` (`dhfr_24k`), and `baoab_interstep.dhfr_24k.B1` timed at `0.1724 ms` (`single`) and `0.5934 ms` (`mixed`, `mixed/single = 3.441`). Job 3 (`94bbf73b`) changed no kernel physics and measured within `1.6%` on `bonded_all_fused.dhfr_24k.B1.single` (`0.1145 ms`, `+1.59%`), `baoab_interstep.dhfr_24k.B1.single` (`0.1742 ms`, `+1.04%`), and `baoab_interstep.dhfr_24k.B1.mixed` (`0.6028 ms`, `+1.59%`, `mixed/single = 3.460`), and `+9.88%` (`+0.0099 ms`) on short `0.10 ms` `bonded_all_fused.1uao_2k.B1.single` (`0.1102 ms`).

---

## 4. Precision-Pair & Batch-Scaling Triage Findings

### 4.1 Precision Pairs (`mixed` / `single` Ratio)

| Kernel | System | Batch | `mixed/single` Step Ratio | Flagged Categories (Severity) | Notes |
| :--- | :--- | :---: | ---: | :--- | :--- |
| `baoab_interstep` | `dhfr_24k` | 1 | **3.460×** (Job 3) / **3.441×** (Job 2) | `host_boundary_sync` (`high`), `fp64_pipe_saturation` (`high`), `register_spill_pressure` (`high`) | Device time jumps `6.47×` (`0.0781 ms` -> `0.5057 ms`); `232` regs, `0 B` spill |
| `e2e_explicit_step` | `1uao_2k` | 1 | **2.280×** | `host_boundary_sync` (`high`), `fp64_pipe_saturation` (`high`), `register_spill_pressure` (`high`) | Driven by mixed BAOAB (`pallas_call.62`, `55`, `92`) |
| `e2e_explicit_step` | `1uao_2k` | 16 | **1.779×** | `host_boundary_sync` (`high`), `fp64_pipe_saturation` (`high`), `register_spill_pressure` (`high`) | Device time `+0.5524 ms` (`0.5677` -> `1.1201 ms`) |
| `e2e_explicit_step` | `dhfr_24k` | 1 | **1.626×** | `host_boundary_sync` (`high`), `fp64_pipe_saturation` (`high`), `register_spill_pressure` (`high`) | Device time `+0.4519 ms` (`0.5878` -> `1.0396 ms`) |
| `e2e_explicit_step` | `dhfr_24k` | 16 | **1.418×** | `fp64_pipe_saturation` (`high`), `register_spill_pressure` (`high`) | Device time `+3.6001 ms` (`8.9991` -> `12.5992 ms`), e.g. `pallas_call.55` = `2.2828 ms` |

*Note on Pass B `ptx_filter_status` & `target_kernel`*: All 21 diagnostic runs reported `ptx_filter_status = "no_filter_names"` and `ptx_f64_vregs_max = 0.0` (while `ptxas_regs_max` / `ptxas_spill_bytes_max` came directly from `ptxas`). Because of `no_filter_names`, Pass B attributes the executable-wide max `ptxas` regs/spill to the slowest `pallas_call.*` scope in `e2e_explicit_step` (e.g., `pallas_call.69 = 8.1523 ms`, which corresponds to `morton_tile_pairs_direct` at `231` regs / `0 B` spill in isolation), whereas standalone `spme_spread_gather` proves the `255` regs / `4092 B` spill originates in SPME (`pallas_call.6` / `pallas_call.7`).

### 4.2 Batch-Scaling Pairs (`B=1 -> B_hi`, `eta_rep`)

| Kernel | System | Precision | Batch Pair | `eta_rep` | Flagged Categories (Severity) |
| :--- | :--- | :--- | :---: | ---: | :--- |
| `e2e_explicit_step` | `1uao_2k` | `mixed` | `1 -> 16` | **7.852** | `host_boundary_sync` (`high`), `register_spill_pressure` (`high`) |
| `e2e_explicit_step` | `1uao_2k` | `single` | `1 -> 16` | **6.124** | `host_boundary_sync` (`high`), `register_spill_pressure` (`high`) |
| `morton_tile_pairs` | `1uao_2k` | `single` | `1 -> 16` | **3.612** | `host_boundary_sync` (`high`, `host_share=46.3%`), `register_spill_pressure` (`high`) |
| `ragged_tile_pairs` | `triclinic_water` | `single` | `1 -> 4` | **2.771** | `host_boundary_sync` (`high`, `host_share=119.5%`), `register_spill_pressure` (`high`) |
| `e2e_explicit_step` | `dhfr_24k` | `mixed` | `1 -> 16` | **1.443** | `register_spill_pressure` (`high`) |
| `e2e_explicit_step` | `dhfr_24k` | `single` | `1 -> 16` | **1.258** | `register_spill_pressure` (`high`) |
| `morton_tile_pairs` | `dhfr_24k` | `single` | `1 -> 16` | **0.957** | `register_spill_pressure` (`high`) |

---

## 5. Probe-Contract Calibrations Resolved Between Job 2 and Job 3

Investigation of the two Job 2 (`31117929`) parity failures confirmed that **neither** was a forward Pallas physics bug on L40S; both were probe-harness contract mismatches reproduced identically on CPU and resolved cleanly in commit `94bbf73b`:

1. **`bonded_all_fused.dhfr_24k.B1.single` (`parity_vjp_rel_err`: `1.0` -> `1.73e-7`)**:
   - On `dhfr_24k`, `10 / 11` inexact inputs (coordinates and all 9 bonded/1-4/CMAP/softcore parameters) already matched `jax.vjp(_reference_bonded_all_fused)` to `<= 9.15e-7`; only arg 22 (`box6`, shape `(1, 6)`) differed (`rel_l2 = 1.0`).
   - `_pallas_bonded_all_fused_bwd` in [pallas_bonded.py](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/src/prolix/physics/pallas_bonded.py#L5665-L5693) intentionally returns zeros (`z(22)`) for periodic `box`. On `1uao_2k`, `0 / 137` bonds and `0 / 135` 1-4 pairs straddle PBC (`dE/dbox == 0`). On `dhfr_24k`, `113 / 2488` bonds and `49 / 2486` 1-4 pairs straddle PBC (`round(dx / box) != 0`), causing JAX AD through `_min_image` to emit non-zero `box` derivatives.
   - Fix in [specs.py](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/src/prolix/profiling/specs.py#L1251-L1266): wrapped `args[22]` (`box`) in `jax.lax.stop_gradient` inside `_reference_bonded_all_fused`. Job 3 verified `vjp_parity_status = "pass"` on both `1uao_2k` (`2.32e-7`) and `dhfr_24k` (`1.73e-7`).

2. **`baoab_interstep.dhfr_24k.B1.single` (`parity_rel_err`: `9.88e-3` vs `3e-3` -> `pass` under `1.5e-2`)**:
   - CPU breakdown on `dhfr_24k.B1.single` showed unconstrained solute atoms agree to `0.0` position / `2.98e-8` momentum and RATTLE atoms to `7.63e-6 A` / `1.85e-3` momentum, while SETTLE water positions differ by `3.05e-5 A` (~4 `float32` ULPs at `~62 A` box coordinates, `pos_rel = 1.17e-7`). The SETTLE momentum impulse `m_O * (r_con - r_unc) / (dt / 2)` amplifies `3.05e-5 A` by `m_O / (dt / 2) ≈ 800x` (`15.999 / 0.02 = 799.95`) into `0.01248` momentum rounding noise (`4.89e-3` CPU, `9.88e-3` GPU).
   - Evaluated against a **`float64` oracle**, `pallas_baoab_interstep` (`float32`) is slightly *closer* to exact `float64` than the pure-JAX `float32` reference (`pos_rel = 9.29e-8`, `mom_rel = 3.63e-3`, `mom_max = 8.27e-3` vs `1.15e-7`, `4.81e-3`, `1.18e-2`), and `mixed` precision passes at **`1.55e-11`**.
   - Fix in [specs.py](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/src/prolix/profiling/specs.py#L186-L195) and [parity.py](file:///home/marielle/projects/prolix/.claude/worktrees/kernel-opt-loop-prolix/src/prolix/profiling/parity.py#L157): added precision-aware `max_rel_err_for_scale` (`baoab_interstep`: `1.5e-2` single / `1e-5` mixed; `e2e_explicit_step`: `3e-3` single / `1e-4` mixed) and scaled `_corrupt_pos_mom` cleanly (`p0 * 1.05 + 1.0`, giving `corruption_rel_err = 0.0663` at `62 A`).

---

## 6. Ranked Tier-3 Optimization Triage -> Prepared Branches

All 4 isolated optimization branches are currently branched off `371c8ceb` and must be rebased onto `94bbf73b` (after landing this harness + baseline PR) to inherit the `ptxas`, `lax.map` parity-reference VRAM, and probe-calibration fixes before L40S `--mode compare` ratification:

| Priority | Triage Target & L40S Evidence | Prepared Worktree / Branch (Commit) | Key Changes Implemented |
| :---: | :--- | :--- | :--- |
| **1** | **`spme_spread_gather` & `e2e_explicit_step` (`255` regs, `4088–4092 B` LMEM spill)** | [pme_pallas.py](file:///home/marielle/projects/prolix/.claude/worktrees/opt-spme-pallas/src/prolix/physics/pme_pallas.py) (`feat/opt-spme-pallas` @ `f6c235ec`) | Power-of-2 bitmask grid wrap (`remsi` `21->2` spread, `8->2` gather on `64^3`), empty X-plane skip in `_brick_spread`, trimmed live `(32, 16)` registers in `_gather_kernel` |
| **2** | **`baoab_interstep` mixed FP64 saturation (`6.47×` device / `3.46×` step slowdown, `232` regs) & `bonded_all_fused` host/launch efficiency** | [settle.py](file:///home/marielle/projects/prolix/.claude/worktrees/opt-settle-bonded/src/prolix/physics/settle.py) & [pallas_bonded.py](file:///home/marielle/projects/prolix/.claude/worktrees/opt-settle-bonded/src/prolix/physics/pallas_bonded.py) (`feat/opt-settle-bonded` @ `71346539`) | `kT == 0` Box-Muller skip, compact unconstrained `solute_idx` in `build_baoab_soa_static_plan` / `_pre_solute*`, hoisted `_load_box_b()`, `jax.vmap` param-grad BWD *(plus candidate follow-up: compensated/FP32-assisted SETTLE path for ADA `1:64` GPUs)* |
| **3** | **`ragged_tile_pairs` host-heavy scaling (`eta_rep = 2.771`, `host_share = 119.5%`) & tile load redundancy** | [pallas_ragged_queue.py](file:///home/marielle/projects/prolix/.claude/worktrees/opt-ragged-tile-pairs/src/prolix/physics/pallas_ragged_queue.py) (`feat/opt-ragged-tile-pairs` @ `a8048280`) | `i`-tile caching/flush across sorted CTAs, per-CTA energy partials (`segment_sum`), guarded `tp_i`/`tp_j` loads, unpadded GPU path |
| **4** | **`gbsa_tile` implicit-solvent kernel throughput (`0.2419 ms` step / `0.1685 ms` device, `192` regs)** | [pallas_gbsa_tile.py](file:///home/marielle/projects/prolix/.claude/worktrees/opt-gbsa-tile/src/prolix/physics/pallas_gbsa_tile.py) & [generalized_born.py](file:///home/marielle/projects/prolix/.claude/worktrees/opt-gbsa-tile/src/prolix/physics/generalized_born.py) (`feat/opt-gbsa-tile` @ `ba4694d2`) | Empty-tile `lax.cond` skips, per-CTA energy partials, deduplicated force products, reciprocal mults |

*(Additional high-impact finding outside the initial 4 branches: `morton_tile_pairs.dhfr_24k.B16.single` consumes `8.1452 ms` / `90.5%` of `e2e_explicit_step` `B=16` single device time (`1019.01 MB` VRAM) and `1uao_2k` shows `eta_rep = 3.612`, nominating `pallas_tile_pairs.py` as the next Tier-3 candidate target.)*
