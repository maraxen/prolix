---
title: Track B4 Implementation Spec — Multi-Stream Direct || SPME || Bonded CUDA Overlap & Guarded Device-Side Skin Rebuilds
description: Architecture and implementation specification for Prolix Debt #4021, replacing single-stream XLA FFI serialization and host-synced JAX lax.cond skin rebuilds with a single CUDA-Graph-capturable multi-stream fork/join FFI node and device-predicated Morton tile-pair rebuilds targeting sub-80 us/rep on L40S across B=1..64.
status: active
date: '261210'
confidence: high
sources: '.praxia/docs/research/261210_acemd-engine-audit.md; src/prolix/ffi/warp_nonbonded.cu; src/prolix/ffi/spme_cuda.cu; src/prolix/ffi/nonbonded.py; src/prolix/ffi/spme.py; src/prolix/physics/pallas_tile_pairs.py; src/prolix/api/ensemble_plan.py; src/prolix/knob_surface.py; docs/benchmarks/261130_l40s_kernel_opt_loop_baseline_report.md; docs/benchmarks/261110_pallas_v34_cuda_mps_ladder_report.md'
---

# Track B4 Spec: Multi-Stream `Direct || SPME || Bonded` CUDA Overlap & Guarded Device-Side Rebuild (#4021)

## 1. Objective & Scope

Close **Prolix Debt `#4021`** (`P1`, adapted cleanly from MIT-licensed `acellera/acemd-engine` `src/simulation.cu:1712-1886` insights) inside `EnsemblePlan`'s explicit-solvent Morton SoA steady-state loop (`_build_morton_soa_runner` in `src/prolix/api/ensemble_plan.py`) to drive `DHFR_24k` (23,558 real atoms) into the **sub-80 µs/rep** regime on NVIDIA L40S (`sm_89`, 142 SMs) and close the `B=1..16` small-batch latency gap against OpenMM CUDA + `CUDA MPS`.

- **In scope:**
  1. Unified CUDA-Graph-capturable XLA FFI force node (`prolix_explicit_forces_fused_f32`) overlapping **Direct nonbonded || SPME reciprocal || Bonded (6 groups)** via `cudaEventRecord` / `cudaStreamWaitEvent` (`cudaEventDisableTiming`).
  2. CUDA C++ port of `morton_bonded_groups` (`src/prolix/ffi/bonded_cuda.cu`) so all three force families execute inside one `{ffi::Traits::kCmdBufferCompatible}` FFI boundary without XLA buffer-aliasing serialization.
  3. Guarded device-side Morton skin rebuild (`prolix_morton_skin_rebuild_guarded_f32`) using device-resident `d_needs_rebuild[B]` and predicated CUDA kernels, eliminating per-chunk `jax.lax.cond` / `jax.lax.switch` D2H predicate stalls and per-replica `lax.while_loop` slicing.
  4. Exact StableHLO export fallback (`in_export_context()`), zero-cycle leaf-import compliance (`scripts/ci/import_graph.py`), and `redsox` U1/U5 knob-governance reuse of `PallasControls.disable_pme_stream`.
- **Out of scope:**
  - Non-orthorhombic/triclinic boxes, LJ-PME, LJ switching functions, non-unit softcore $\lambda \neq 1$, and `deterministic_forces=True` (all cleanly fall back to existing Pallas/JAX paths).
  - Differentiable `jax.grad` parameter-VJP path (`pallas_bonded_and_tile_pairs_fused` / `xtrax.op` `VjpKernel` stays unchanged for AD).
  - BCC Ewald (`#4019`), FP16 Tensor-Core screening (`#4020`), and decoupled `rc_elec < rc_lj` (`#4018`).

---

## 2. Current Serialization & Host-Sync Bottlenecks

### 2.1 Single-Stream XLA FFI Serialization in `_eval_morton_forces`

In `src/prolix/api/ensemble_plan.py:1746-1880` and `src/prolix/physics/pallas_tile_pairs.py:3751-3799`, every MD step executes three separate HLO custom calls serialized onto XLA's single `PlatformStream<cudaStream_t>`:

1. **Direct Nonbonded (`ffi_nonbonded_tile_pairs_fwd` -> `prolix_warp_nonbonded_fwd_f32`, `src/prolix/ffi/warp_nonbonded.cu:852-1109`)**:
   - Launches `ZeroNonbondedOutputsKernel` followed by `WarpNonbondedTilePairsKernel` on `stream`, producing `(e_nb, fx_nb, fy_nb, fz_nb)`.
2. **Bonded 6-Group Pallas Kernel (`_run_bonded_groups` -> `morton_bonded_groups`, `src/prolix/physics/pallas_tile_pairs.py:3696-3728`)**:
   - Aliases `(fx_nb, fy_nb, fz_nb)` via `input_output_aliases={46 + k: 1 + k}` (`_BLOCK_B = 64` across active groups: bonds, angles, torsions, impropers, 1-4 exceptions, CMAP).
   - Even though bonded topology terms only read `(px_m, py_m, pz_m, box_flat, inv_perm_flat)` and are physically independent of Direct nonbonded, the alias creates a strict HLO RAW/WAW edge forcing XLA to wait for `WarpNonbondedTilePairsKernel` to finish and incur a Pallas/Triton launch boundary.
3. **SPME Reciprocal (`ffi_spme_fused_f32` -> `prolix_spme_fused_f32`, `src/prolix/ffi/spme_cuda.cu:660-875`)**:
   - Aliases `(fx_tot, fy_tot, fz_tot)` via `input_output_aliases={7: 1, 8: 2, 9: 3}` and runs `cudaMemsetAsync(mesh_buf)`, `cudaMemsetAsync(e_out)`, `SpmeSpreadKernel`, `cufftExecR2C`, `SpmeKSpaceMulKernel`, `cufftExecC2R`, and `SpmeGatherKernel` sequentially on `stream`.
   - `SpmeGatherKernel` (`spme_cuda.cu:624-629`) performs a non-atomic read-modify-write (`fx_out[pos_idx] = fx_in[pos_idx] + f_rec_x`), which further prevents concurrent execution with Direct or Bonded on a shared force buffer.

On NVIDIA L40S (`sm_89`, 142 SMs / 6,816 max warps), single-replica (`B=1`) and small-batch (`B=4..16`) launches leave most of the chip idle during individual phases (`SpmeSpreadKernel` for `DHFR_24k` at `B=1` launches only $\lceil 23558 / 256 \rceil = 93$ CTAs; `morton_bonded_groups` runs `0.0507 ms` device; `spme_spread_gather` runs `0.0746 ms` device; `60^3`/`64^3` cuFFT stages are launch- and barrier-latency bound). Serializing `Direct -> Bonded -> SPME` pays the full sum `T_direct + T_bonded + T_spme` plus two extra XLA launch/alias boundaries.

### 2.2 Host-Synced `jax.lax.cond` / `jax.lax.switch` Skin Rebuilds

In `src/prolix/api/ensemble_plan.py:2041-2090`, every `chunk_k = nl_update_every` (default `20`) steps, `_chunk_body` enters `jax.lax.cond(step_i > 0, _check_and_rebuild, _keep_reb, ...)`:

- `_check_and_rebuild` computes max squared MIC displacement across `(B, n_act)`, reduces `reb_mask_b` and `n_dirty`, and branches via `jax.lax.cond` (`B=1`) or 3-way `jax.lax.switch` (`B>1`: `_keep_reb`, `_do_sparse_rebuild`, `_do_full_rebuild`).
- **Host boundary stall:** Evaluating a data-dependent `lax.cond`/`lax.switch` predicate on XLA GPU triggers a device-to-host scalar copy and stream sync every `chunk_k` steps (and splits outer CUDA Graph capture across chunks), even though >95% of checks require no rebuild (`skin = 1.5–2.0 Å`, half-skin `0.75–1.0 Å`).
- **Sparse loop tax (`B > 1`):** When `1 <= n_dirty <= sparse_rebuild_max` (`min(4, max(1, B // 4))`), `_do_sparse_rebuild` executes a `jax.lax.while_loop` calling `pallas_build_morton_tile_pairs_gpu` at `B_sub=1` with `dynamic_slice` / `dynamic_update_slice` across every PyTree field of `MortonTilePairState`.

---

## 3. Multi-Stream `Direct || SPME || Bonded` Architecture

### 3.1 Single Fused CUDA-Graph-Safe FFI Node (`prolix_explicit_forces_fused_f32`)

Rather than attempting to share raw `cudaStream_t` or `cudaEvent_t` handles across separate XLA `ffi_call`s (which breaks XLA's buffer liveness and CUDA Graph capture invariants), **all three force terms execute inside a single XLA FFI target** (`prolix_explicit_forces_fused_f32`) registered with `{ffi::Traits::kCmdBufferCompatible}` and paired `Instantiate` / `Execute` handlers:

```
XLA caller `stream` (captured by XLA CommandBuffer / CUDA Graph)
  │
  ├──► ZeroForceAndEnergyKernel(stream)          // zeros e_out[B], f_dir[3*B*N], d_f_bnd[3*B*N]
  ├──► cudaEventRecord(ev_fork, stream)
  │       │
  │       ├──► [stream_spme, greatest priority]
  │       │      cudaStreamWaitEvent(stream_spme, ev_fork, 0)
  │       │      cudaMemsetAsync(mesh_buf, 0, ..., stream_spme)
  │       │      SpmeSpreadKernel(..., stream_spme)
  │       │      cufftExecR2C(r2c_plan, mesh_buf, qhat_buf)    // bound to stream_spme
  │       │      SpmeKSpaceMulKernel(..., stream_spme)
  │       │      cufftExecC2R(c2r_plan, qhat_buf, mesh_buf)    // bound to stream_spme
  │       │      SpmeGatherStoreKernel(..., d_f_spme, stream_spme) // pure store (zero atomics, zero RMW)
  │       │      cudaEventRecord(ev_spme_done, stream_spme)
  │       │
  │       ├──► [stream_bonded, non-blocking]
  │       │      cudaStreamWaitEvent(stream_bonded, ev_fork, 0)
  │       │      BondedAllGroupsKernel(..., d_f_bnd, d_e_bnd, stream_bonded)
  │       │      cudaEventRecord(ev_bnd_done, stream_bonded)
  │       │
  │       └──► [XLA caller `stream` — zero fork event wait needed]
  │              WarpNonbondedTilePairsKernel(..., fx_out, fy_out, fz_out, e_out, stream)
  │
  ├──► cudaStreamWaitEvent(stream, ev_spme_done, 0)
  ├──► cudaStreamWaitEvent(stream, ev_bnd_done, 0)
  └──► JoinSumForcesAndEnergyKernel(stream)      // f_out += d_f_spme + d_f_bnd; e_out += d_e_spme + d_e_bnd
```

When `PallasControls.disable_pme_stream` is `True` (or `PROLIX_FFI_MULTISTREAM=0`), the exact same `Execute` handler routes SPME and Bonded onto `stream` directly (omitting `ev_fork`, `ev_spme_done`, and `ev_bnd_done` waits) while still using the isolated `d_f_spme` / `d_f_bnd` + `JoinSumForcesAndEnergyKernel` path for deterministic A/B benchmarking.

### 3.2 Eliminating Races, Atomic Contention, and Non-Determinism

1. **Disjoint per-stream force targets:**
   - Direct writes `(fx_out, fy_out, fz_out)` and `e_out`.
   - SPME writes persistent workspace `(d_f_spme_x, d_f_spme_y, d_f_spme_z)` and `d_e_spme` via `SpmeGatherStoreKernel` (direct store without reading `fx_in`; masked/zero-$q$ atoms store `0.0f` so `d_f_spme` needs **no** `cudaMemsetAsync` per step).
   - Bonded writes persistent workspace `(d_f_bnd_x, d_f_bnd_y, d_f_bnd_z)` and `d_e_bnd`.
   - **Benefit 1 (Zero data race):** Fixes `SpmeGatherKernel`'s non-atomic RMW race when running concurrently with Direct/Bonded.
   - **Benefit 2 (Zero cross-term atomic contention):** Direct (`WarpNonbondedTilePairsKernel`) and Bonded (`BondedAllGroupsKernel`) never contend on the same L2 cache lines via `atomicAdd`.
   - **Benefit 3 (Bitwise parity between single-stream and multi-stream):** Because `JoinSumForcesAndEnergyKernel` sums `f_out[i] + d_f_spme[i] + d_f_bnd[i]` in fixed order on `stream`, `disable_pme_stream=False` vs `True` produces identical SPME outputs and zero cross-kernel floating-point drift (only intra-kernel atomic ordering inside Direct/Bonded can vary).
   - **Memory & bandwidth cost:** `d_f_spme` + `d_f_bnd` take `6 * B * n_act_pad * 4` bytes (`~0.57 MB` at `B=1`, `~9.1 MB` at `B=16`, `~36.6 MB` at `B=64` for `DHFR_24k`). `JoinSumForcesAndEnergyKernel` reads `3 * 3` planes and writes `3` planes (`~1.14 MB` total traffic at `B=1`, ~1.5 µs on L40S's `864 GB/s` HBM).

### 3.3 Strict CUDA Graph Capture & `ACEMD_GRAPH_DEPTH` Safety Contract

Inside `ProlixExplicitForcesInstantiateF32` (runs once per `(device_ordinal, B, n_act_pad, kx, ky, kz)` outside stream capture):
1. Query stream priority bounds via `cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri)` and create:
   - `stream_spme` with `cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest_pri)` so cuFFT / SPME dispatches preempt long Direct CTAs on free SMs.
   - `stream_bonded` with `cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, 0)` (or `greatest_pri` when `total_bonded_blocks <= 256`).
2. Create `ev_fork`, `ev_spme_done`, `ev_bnd_done` using **`cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)`** (avoids driver timestamp allocation and capture invalidation).
3. Allocate persistent workspace buffers (`d_f_spme`, `d_f_bnd`, `d_e_spme`, `d_e_bnd`) and create dedicated `CachedSpmePlan` bound to `stream_spme` (`cufftSetAutoAllocation(plan, 0)`, pre-allocated `work_area`, `mesh_buf`, `qhat_buf`).

Inside `ProlixExplicitForcesExecuteF32`:
- **Strictly forbidden:** `cudaDeviceSynchronize`, `cudaStreamSynchronize`, `cudaEventSynchronize`, `cudaMalloc`/`cudaFree`, `cudaStreamCreate`/`Destroy`, `cudaEventCreate`/`Destroy`, or `dlopen`.
- **Fail-closed capture guard:** If `CachedExplicitForceState` is missing while `cudaStreamIsCapturing(stream, &cap_status)` is active (`cap_status != cudaStreamCaptureStatusNone`), return `ffi::Error(ffi::ErrorCode::kFailedPrecondition, ...)` (mirroring `spme_cuda.cu:722-728`).
- **Avoiding `acemd-engine`'s `graphDepth >= 3` illegal-address failure (`261210_acemd-engine-audit.md:48`):** Multi-step graph pipelining (`graphDepth >= 3`) crashes with `cudaErrorIllegalAddress` if step $t+1$ starts writing shared scratch (`mesh_buf`, `work_area`, `d_f_spme`, `d_f_bnd`) before step $t$'s join finishes. Because `ev_spme_done` and `ev_bnd_done` join back onto XLA's `stream` before `JoinSumForcesAndEnergyKernel` completes and before `Execute` returns, every consecutive XLA step (or unrolled `fori_loop` inside an XLA CommandBuffer) has a strict CUDA Graph edge from step $t$'s `JoinSumForcesAndEnergyKernel` to step $t+1$'s `ZeroForceAndEnergyKernel` / `ev_fork`, making overlapping scratch corruption structurally impossible.

### 3.4 CUDA C++ Bonded 6-Group Kernel (`src/prolix/ffi/bonded_cuda.cu`)

Port `_eval_bonded_cta` (`src/prolix/physics/pallas_tile_pairs.py:3344-3682`, `_BLOCK_B = 64`) into a clean-room CUDA kernel `BondedAllGroupsKernel` (256 threads/CTA or 64 threads/CTA matching 1 term per thread, grid `(total_bonded_blocks, B)`):
- Evaluates the exact same 6 term families with identical `FusedBondedBuffers` MK-64 stride-0/stride-$K$ deduplication (`s_bi`, `s_bp`, `s_bm`, etc.), Morton `inv_perm` remapping, minimum-image PBC (`box_flat`), and regularization conventions:
  1. Harmonic bonds (`0.5 * k * (r - r0)^2`, `dist_eps=1e-10`)
  2. Harmonic angles (supporting both `regularized_cos` with `den = d_ji * d_jk + 1e-8f`, `clim = 0.999999f` and `openmm_cross` `atan2`)
  3. Periodic dihedrals (`k * (1 + cos(n * phi - phi0))`, plane-normal Bekker projection matching `b0_is_ji=True`)
  4. Harmonic (`k * dphi^2`, `IMPROPER_K_OMM_TO_AKMA` convention already baked into `h_kval`) and periodic impropers (static `improper_is_harmonic` attr)
  5. 1-4 exceptions (`LJ + Coulomb`, `softcore_alpha`, `softcore_exponent`, unit-$\lambda$ fast path)
  6. CMAP 2D bicubic spline (Horner 4-tuple evaluation, `G_cmap`, `N_maps`, `cmap_first_is_psi=True`)
- Uses `atomicAdd` into `(d_f_bnd_x, d_f_bnd_y, d_f_bnd_z)` (plus warp-shuffle reduction for `d_e_bnd` when `kComputeEnergy=true`, saving global atomics on energies).
- **Important optimization vs Pallas `morton_bonded_groups`:** Pallas `morton_bonded_groups` dispatches 6 term branches inside a single Triton kernel where `CMAP` forces register count across unused CTAs if present; in CUDA C++, launch either 6 small specialized kernels back-to-back on `stream_bonded` (skipped on host when `*_real == 0`, zero register bloat on bond/angle/torsion CTAs!) OR a template-specialized `BondedAllGroupsKernel<HasCmap>` with `__launch_bounds__(128)`. Launching only active term kernels on `stream_bonded` eliminates cross-term register inflation and keeps bonds/angles/torsions at $\le 40$ registers/thread.

---

## 4. Guarded Device-Side Skin Rebuild (`prolix_morton_skin_rebuild_guarded_f32`)

### 4.1 Design: Zero-D2H Device-Predicated Rebuild Inside CUDA Graphs

Replace the host-evaluated `jax.lax.cond` / `jax.lax.switch` + `_do_sparse_rebuild` `while_loop` (`src/prolix/api/ensemble_plan.py:2041-2090`) with a single XLA FFI call (`prolix_morton_skin_rebuild_guarded_f32`, `{ffi::Traits::kCmdBufferCompatible}`) that aliases `MortonTilePairState` arrays and `(fx_m, fy_m, fz_m)` in place via `input_output_aliases`:

1. **`CheckSkinDisplacementKernel<<<(ceil(n_act/256), B), 256, 0, stream>>>`:**
   - Computes per-replica max squared MIC displacement $\max_{i \in [0, n_{\text{act}})} \|\text{MIC}(\mathbf{r}_{b,i} - \mathbf{r}^{\text{ref}}_{b,i})\|^2$ via warp shuffle + shared-memory block reduction + `atomicMax` (encoded as non-negative `float`-to-`uint32` ordered key, since squared distance $\ge 0$ preserves IEEE-754 order under `__float_as_uint`!).
   - Thread 0 of block `(0, b)` sets `d_needs_rebuild[b] = (max_dr2 > thresh_sq) ? 1 : 0` (also gated by `step_i > 0` passed as a kernel arg or `step_i == 0` skipped).
2. **Device-predicated per-replica rebuild pipeline on `stream`:**
   Every downstream rebuild kernel checks `if (d_needs_rebuild[b] == 0) return;` at entry (1 global cached L2 read per CTA, retiring immediately in `~1–2 µs` when clean, while naturally executing **only** on dirty replicas `b` when `1 <= n_dirty < B` — replacing both `_do_sparse_rebuild`'s `while_loop` and `_do_full_rebuild`!):
   - `QuantizeMortonKeysKernel`: 30-bit 3D Morton (or Hilbert) keys for `(B, n_act_pad)` atoms (`0x7FFFFFFF` for masked/ghost atoms).
   - `SegmentedSortKeysKernel` (CUB `DeviceSegmentedRadixSort` with pre-allocated `d_cub_temp` in `Instantiate`, or block-level radix sort for `n_act_pad <= 32768`): sorts `perm[b]` and builds `inv_perm[b]` for replicas where `d_needs_rebuild[b] == 1`. *(Note: CUB `DeviceSegmentedRadixSort` with fixed segment offsets and pre-allocated temp storage is 100% CUDA-Graph-capture-safe; for selective per-replica skip, `n_act_pad <= 32768` can use a single-CTA/multi-CTA predicated sort or predicated segment lengths `end_offset = d_needs_rebuild[b] ? n_act_pad : 0` so clean replicas have 0-length segments!)*
   - `PermutePropsAndForcesKernel`: permutes `q_m`, `sig_half_m`, `sq_eps_m`, `mask_m`, and remaps `fx_m, fy_m, fz_m` using `inv_perm_old[perm_new[i]]` (`input_output_aliases`), and updates `ref_positions[b] = pos_cur[b]`.
   - `ComputeTileAABBsKernel`: computes tile `[center, half_ext]` and quarter `[q_center, q_half_ext]` AABBs (`MK-10`, `MK-17` safe).
   - `DiscoverTilePairsCountEmitKernel`: ports `_discover_pairs_gpu` (cell grid + 27-neighbor stencil + AABB + sub-tile refinement + `pair_chunk_mask` quarters), using `row_len` -> in-block/device scan `row_start` -> emit `(pair_ti, pair_tj, pair_chunk_mask)` and `n_valid_pairs[b]`. If `row_end > max_pairs`, sets device `d_overflow_flag[b] = 1` (checked asynchronously at chunk/trajectory end, never per-step!).
   - `StampExclBitmasksKernel`: binary searches sorted `pair_tj` rows for deduplicated `(full_u, full_v)` and `(excl14_u, excl14_v)` edges and atomic-ORs `excl_full_bits`, `excl_14_bits`, and `CHUNK_MASK_HAS_EXCL`.
3. **Optional Tier-2 CUDA 12.4+ Conditional Graph Nodes (`cudaGraphConditionalHandle`):**
   - Because Engaging drivers (`590.48.01`) and CUDA 12.4+ support `cudaGraphConditionalHandle`, a follow-up optimization can wrap steps (2a)–(2f) in a `cudaGraphNodeTypeConditional` gated by `d_any_rebuild` if the `~6–10 µs` predicated launch floor every `nl_update_every=20` steps (`0.3–0.5 µs/step` amortized) becomes measurable. Tier 1 (device-predicated kernels) requires zero XLA capture-graph introspection APIs and is the primary deliverable.

---

## 5. Expected Speedup Budget on NVIDIA L40S (`sm_89`, `B=1..64`)

### 5.1 Observed L40S Baselines (`docs/benchmarks/`)

- **Isolated Pallas Kernels (`261130_l40s_kernel_opt_loop_baseline_report.md`, `single`):**
  - `1uao_2k` (`B=1`): `morton_tile_pairs` `39.2 µs` device (`107.4 µs` step), `spme_spread_gather` `45.1 µs` device (`126.5 µs` step), `bonded_all_fused` `41.2 µs` device (`110.2 µs` step); `e2e_explicit_step` `145.6 µs` device (`269.8 µs` step). At `B=16`: `e2e_explicit_step` `567.7 µs` device / `705.0 µs` step (`35.5 / 44.1 µs/rep`).
  - `dhfr_24k` (`B=1`): `morton_tile_pairs` `423.0 µs` device, `spme_spread_gather` `74.6 µs` device, `bonded_all_fused` `50.7 µs` device, `baoab_interstep` `78.1 µs` device; `e2e_explicit_step` `587.8 µs` device (`717.4 µs` step). At `B=16`: `e2e_explicit_step` `8,999.1 µs` device (`562.4 µs/rep`).
- **v3.4 `EnsemblePlan` End-to-End vs OpenMM CUDA (`261110_pallas_v34_cuda_mps_ladder_report.md`, `dt=2.0 fs`, `nl_update_every=20`):**
  - `DHFR_24k_pme_openmm_grid` (`60^3`): Prolix v3.4 `B=1`: `404.1 µs`, `B=4`: `159.6 µs/rep`, `B=8`: `159.2 µs/rep`, `B=16`: `142.6 µs/rep`, `B=32`: `140.1 µs/rep` vs OpenMM CUDA `single B=1`: `151.5 µs`, OpenMM `CUDA MPS B=8`: `82.1 µs/rep`.
  - `1UAO_solvated_2k` (`32^3`): Prolix v3.4 `B=1`: `167.7 µs`, `B=4`: `88.9 µs/rep`, `B=8`: `64.9 µs/rep`, `B=16`: `49.8 µs/rep`, `B=32`: `46.4 µs/rep`.

### 5.2 Projected Track B4 Speedup & Latency-Hiding Budget (Modeled on Lever 2+4 FFI Stack)

*(Values below are analytical Amdahl / SM-occupancy projections over Lever 2 `warp_nonbonded.cu` + Lever 4 `spme_cuda.cu` + `C2OSpline<3>` on L40S `sm_89`, to be ratified by `bench_lever4_ensemble_nve_and_mps.py`.)*

| Batch `B` (`DHFR_24k`, L40S) | Serialized FFI+Pallas Force Budget | Track B4 Overlapped + Guarded Rebuild Budget | Primary Mechanism | Projected Force / E2E Speedup |
| :---: | :--- | :--- | :--- | :--- |
| **`B = 1`** | `~70–110 µs` Direct + `~51 µs` Bonded (Pallas) + `~40–55 µs` SPME + `~15 µs/step` `lax.cond` sync $\approx$ **`175–230 µs`** force+NL | `max(Direct, SPME, Bonded)` + `~6 µs` fork/join + `~0.5 µs/step` predicated check $\approx$ **`85–125 µs`** force+NL | **100% Bonded & ~80–100% SPME hidden** in idle SMs (~100–200 Direct CTAs across 142 SMs) + **zero `lax.cond` D2H stall** | **1.6×–1.9×** force+NL (**~1.35×–1.65×** E2E w/ BAOAB) |
| **`B = 4..8`** | `~55–75 µs/rep` Direct + `~15–20 µs/rep` Bonded + `~20–30 µs/rep` SPME + `~5 µs/rep` `lax.cond` $\approx$ **`95–130 µs/rep`** | `~65–85 µs/rep` force+NL (incl. `~1.5 µs/rep` fork/join) | **60–85% SPME+Bonded hidden** inside cuFFT launch/barrier gaps & memory/ALU pipe complementarity | **1.35×–1.55×** force+NL (crosses into **sub-80 µs/rep** range w/ Lever 1 `7a_ord3_54`) |
| **`B = 16`** | `~48–60 µs/rep` Direct + `~8–12 µs/rep` Bonded + `~15–22 µs/rep` SPME $\approx$ **`72–95 µs/rep`** | `~55–72 µs/rep` force+NL | Remaining cuFFT gap hiding + removal of `morton_bonded_groups` XLA boundary + sparse rebuild elimination | **1.25×–1.35×** force+NL (**sub-80 µs/rep** E2E target) |
| **`B = 32..64`** | `~45–55 µs/rep` Direct + `~6–9 µs/rep` Bonded + `~12–18 µs/rep` SPME $\approx$ **`63–82 µs/rep`** | `~55–70 µs/rep` force+NL | SMs near-saturated by Direct (`>3k–6k` CTAs); gains come from dropping `morton_bonded_groups` boundary, zero `lax.cond` sync, & vectorized per-replica guarded rebuild | **1.10×–1.20×** force+NL |

On **`1UAO_solvated_2k` (`32^3`)**, where `B=1..16` is severely SM-starved (`16–256` CTAs across 142 SMs), `Direct || SPME || Bonded` + removing `lax.cond` host overhead projects **1.6×–2.2×** E2E speedup at `B=1..8` and **1.3×–1.5×** at `B=16`.

---

## 6. Exact File & Symbol Changes

| File | Action | Key Symbols / Responsibilities |
| :--- | :---: | :--- |
| `src/prolix/ffi/cuda_kernels.cuh` | **New** | Shared `__device__` / launcher declarations for `LaunchZeroNonbondedOutputs`, `LaunchWarpNonbondedTilePairs`, `LaunchSpmeOnStream` (`CachedSpmePlan`), and `LaunchBondedAllGroups` so standalone FFI targets and the unified overlap FFI target share one implementation with zero duplicated physics. |
| `src/prolix/ffi/warp_nonbonded.cu` | **Modify** | Factor `ZeroNonbondedOutputsKernel` + `DispatchElecKernel` launchers into `cuda_kernels.cuh` while keeping `ProlixWarpNonbondedFwdF32` ABI intact. |
| `src/prolix/ffi/spme_cuda.cu` | **Modify** | Factor `SpmePlanKey` (keyed by `(device_ordinal, B, kx, ky, kz, stream_tag)` so multi-stream `stream_spme` never thrashes standalone `stream`), `GetOrCreateSpmePlan`, and `LaunchSpmeOnStream` with `kStoreDirect` vs `kAccumulate` template flag. |
| `src/prolix/ffi/bonded_cuda.cu` | **New** | CUDA C++ 6-group `FusedBondedBuffers` kernels (`BondedHarmonicBondsKernel`, `BondedAnglesKernel`, `BondedTorsionsKernel`, `BondedImpropersKernel`, `BondedExc14Kernel`, `BondedCmapKernel`) + `LaunchBondedAllGroups`. |
| `src/prolix/ffi/explicit_forces.cu` | **New** | `CachedExplicitForceState`, `JoinSumForcesAndEnergyKernel`, `ProlixExplicitForcesInstantiateF32`, `ProlixExplicitForcesExecuteF32` (`prolix_explicit_forces_fused_f32`, `{ffi::Traits::kCmdBufferCompatible}`). |
| `src/prolix/ffi/skin_rebuild_cuda.cu` | **New** | `CheckSkinDisplacementKernel`, `QuantizeMortonKeysKernel`, `SegmentedSortKeysKernel`, `PermutePropsAndForcesKernel`, `ComputeTileAABBsKernel`, `DiscoverTilePairsCountEmitKernel`, `StampExclBitmasksKernel`, `ProlixMortonSkinRebuildGuardedInstantiateF32`, `ProlixMortonSkinRebuildGuardedExecuteF32` (`prolix_morton_skin_rebuild_guarded_f32`). |
| `src/prolix/ffi/explicit_forces.py` | **New** | Zero-`prolix.*`-dependency wrapper: `FFI_EXPLICIT_FORCES_TARGET_NAME`, `FFI_SKIN_REBUILD_TARGET_NAME`, `can_use_ffi_explicit_forces`, `can_use_ffi_guarded_rebuild`, `ffi_explicit_forces_fused_f32`, `ffi_morton_skin_rebuild_guarded`. |
| `src/prolix/ffi/__init__.py` | **Modify** | Re-export the new FFI guards and launchers. |
| `setup.py`, `scripts/build_ffi_cuda.py` | **Modify** | Compile `bonded_cuda.cu`, `explicit_forces.cu`, `skin_rebuild_cuda.cu` into `_prolix_ffi_cuda*.so`; extend `verify_stripped_env_dlopen` symbol list. |
| `src/prolix/physics/pallas_tile_pairs.py` | **Modify** | Add helper or route in `_pallas_bonded_and_tile_pairs_soa` / `_eval_explicit_forces_ffi_multistream` when `can_use_ffi_explicit_forces(...)` is True. |
| `src/prolix/api/ensemble_plan.py` | **Modify** | Wire `_eval_morton_forces` in `_build_morton_soa_runner` to `ffi_explicit_forces_fused_f32` (reading `disable_pme_stream = bool(knobs.get("disable_pme_stream", False))` and `PROLIX_FFI_MULTISTREAM`), and route `_check_and_rebuild` to `ffi_morton_skin_rebuild_guarded` when enabled. |

---

## 7. StableHLO Export Fallback, Import Invariants & Knob Governance

1. **Zero-`prolix.*` FFI Leaf Invariant (`tests/test_import_architecture.py`):**
   - `src/prolix/ffi/explicit_forces.py` imports **only** stdlib (`ctypes`, `os`, `sys`, `sysconfig`, `threading`, `warnings`, `pathlib`, `typing`) + `jax`, `jax.numpy`, `numpy`, matching `src/prolix/ffi/nonbonded.py` and `src/prolix/ffi/spme.py`.
   - Export context detection uses `_in_export_context()` via `sys.modules.get("prolix.export")` without importing `prolix.*`.
2. **StableHLO / WASM Export Fallback (`tests/test_stablehlo_export_guardrails.py`):**
   - `can_use_ffi_explicit_forces(...)` and `can_use_ffi_guarded_rebuild(...)` return `False` whenever `interpret=True`, `in_export=True`, `_in_export_context()=True`, `jax.default_backend() != "gpu"`, `dtype != jnp.float32`, `is_triclinic=True`, `unit_lam=False`, `has_ljpme=True`, `lj_switch_width > 0.0`, `det_f=True`, or `order not in (3, 4)`.
   - Inside `with prolix.export.export_context():`, `_eval_morton_forces` and `_check_and_rebuild` lower strictly through the existing pure-JAX Pallas-fallback paths, emitting zero `ffi_call`, `triton`, `mosaic`, `pallas`, or `xla.gpu` `custom_call` targets.
3. **Knob Governance (`KnobSurface` & `redsox` U1/U5):**
   - Reuse existing `PallasControls.disable_pme_stream: bool = False` (`src/prolix/knob_surface.py:157`, already mapped in `src/prolix/openmm/config.py:99` and `src/prolix/governance/redsox_adapter.py:291,891`) to control multi-stream fork/join overlap vs single-stream serialization (`PROLIX_FFI_MULTISTREAM=1` default opt-in while staging, flipped to default-on post-L40S ratification).
   - Guarded device-side skin rebuilds gate on `PROLIX_FFI_GUARDED_REBUILD` (or activate automatically whenever `can_use_ffi_explicit_forces(...)` is True on orthorhombic F32 steady-state runs), keeping `PENDING_EPIC_KNOBS == frozenset()` with zero U1/U5 regressions.

---

## 8. Verification Gates

All implementation PRs for `#4021` must pass the following staged gates before promotion:

1. **Static & CPU Architecture Gates (Local):**
   - `python3 scripts/ci/import_graph.py` (zero cycles, zero new lazy imports)
   - `uv run ruff check src/` and `uv run ty check`
   - `uv run pytest tests/test_import_architecture.py tests/test_stablehlo_export_guardrails.py tests/test_redsox_openmm_knob_governance.py tests/test_export.py`
   - Stripped-env `dlopen` verification inside `scripts/build_ffi_cuda.py` (`PATH=/usr/bin:/bin`, zero ambient `LD_LIBRARY_PATH`).
2. **GPU Unit, Parity & Determinism Gates (CUDA Required):**
   - **Bonded CUDA C++ parity (`tests/physics/test_ffi_bonded_cuda.py`):** Exact force and energy parity against `pallas_bonded_all_fused` across all 6 groups (bonds, `regularized_cos` & `openmm_cross` angles, torsions, harmonic & periodic impropers, 1-4 exceptions, CMAP) on `1uao_2k` and `dhfr_24k` (`rel_l2 < 1e-6`).
   - **Multi-stream vs Single-stream parity (`tests/physics/test_ffi_explicit_forces.py`):** Compare `disable_pme_stream=False` vs `disable_pme_stream=True` across `B in {1, 4, 8, 16, 32}`, both `compute_energy=True` and `False`, asserting `< 1e-6` relative force/energy delta and `< 1e-5` vs OpenMM CUDA `double` (`require_openmm_cuda_context`).
   - **Guarded device-side rebuild parity (`tests/physics/test_ffi_skin_rebuild_guarded.py`):** Verify `0`, partial (`2/8`), and full (`8/8`) dirty replicas after forced $> 0.5 \cdot \text{skin}$ kicks match `pallas_build_morton_tile_pairs_gpu` pair sets (`0` missed pairs) and force remapping (`fx_m, fy_m, fz_m`), with zero D2H copies during clean chunks verified under `jax.profiler` / Nsight Systems.
   - **CUDA Graph Soak (`B in {1, 8, 16}`, 2,000 steps):** Run under XLA CUDA Graph capture (`--xla_gpu_enable_command_buffer=...`) verifying zero `cudaErrorIllegalAddress`, zero stream-capture errors, and zero per-step device memory growth.
3. **Physics & L40S Performance Ratification (`bathos` + `openmm_cuda_guard.py`):**
   - Run `bth run --tags track-b4-4021 ... -- uv run python scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py` on Engaging L40S (`B=1, 4, 8, 16, 32, 64` across `7a_ord3_54`, `7a_ord3_64`, `9a_ord3_60`, `9a_ewald_60`):
     - **NVE gate:** 5,000 steps at `dt = 1.0 fs, gamma = 0` matching OpenMM CUDA `mixed` drift bounds.
     - **Single-point force parity:** Match OpenMM CUDA `double` PME (`60^3`), checking per-term LJ/Coulomb/Bonded and solute-only max/RMS force error (`#4022` anti-dilution check).
     - **Throughput gate:** Demonstrate $\ge 1.3\times$ speedup on `B=1..8` vs single-stream FFI+Pallas baseline and **sub-80 µs/rep** (`> 2,160 ns/day` agg at `dt=2.0 fs`) on `DHFR_24k` on L40S with `disable_pme_stream=False` vs `True` A/B attribution.
