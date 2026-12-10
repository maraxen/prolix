---
title: Implementation Spec — Debt #4018: Decoupled Electrostatic Cutoff (rc_elec < rc_lj), Water-H Coulomb-Only Tiles, & 3-Class Velocity-Predictive Skin
description: Exact zero-approximation Hamiltonian decoupling of direct-space electrostatics (rc_elec < rc_lj) with SPME alpha/grid recalibration, 2-bucket eps==0 Coulomb-only tile sorting and warp-specialized CUDA FFI / Pallas kernels, 3-class velocity-predictive skin buffer math with zero host synchronization, redsox U1/U5 KnobSurface governance wiring, StableHLO export fallback, and verification/benchmark gates for Prolix Debt #4018.
status: active
date: '261210'
confidence: high
sources: '.praxia/docs/research/261210_acemd-engine-audit.md; src/prolix/ffi/warp_nonbonded.cu; src/prolix/ffi/nonbonded.py; src/prolix/physics/pallas_tile_pairs.py; src/prolix/api/ensemble_plan.py; src/prolix/knob_surface.py; src/prolix/governance/redsox_adapter.py; src/prolix/physics/pme.py; src/prolix/physics/explicit_corrections.py; src/prolix/profiling/parity.py; docs/benchmarks/261130_l40s_kernel_opt_loop_baseline_report.md; docs/benchmarks/261110_pallas_v34_cuda_mps_ladder_report.md'
---

# Implementation Spec — Debt #4018: Decoupled `rc_elec < rc_lj`, Water-H Coulomb-Only Tiles, & 3-Class Velocity-Predictive Skin

## 1. Objective & L40S Bottleneck Context

On NVIDIA L40S (`sm_89`), baseline Pallas profiling (`docs/benchmarks/261130_l40s_kernel_opt_loop_baseline_report.md`) shows `morton_tile_pairs_direct` consumes **71.1%** of `e2e_explicit_step` device time on `dhfr_24k` at `B=1` (`0.4180 ms` out of `0.5878 ms`) and **90.5%** at `B=16` (`8.1460 ms` out of `8.9991 ms`), while `spme_spread_gather` consumes only `0.0379 ms` (`B=1`) and `0.3616 ms` (`B=16`). Under `EnsemblePlan` (`docs/benchmarks/261110_pallas_v34_cuda_mps_ladder_report.md`), `DHFR_24k_pme_openmm_grid` currently plateaus at `0.1401 ms/step/rep` (`B=32`, `38.5 ns/day/rep`) vs OpenMM CUDA `0.1515 ms` (`B=1`) and OpenMM MPS `0.0821 ms/rep` (`B=8`).

Prolix Debt **#4018** closes this gap via three orthogonal, **exact-Hamiltonian** optimizations:
1. **Decoupled electrostatic cutoff (`rc_elec < rc_lj`)**: Shrink direct-space electrostatic cutoff to $r_{c,\text{elec}} \in [5.7, 6.5]\text{ Å}$ while strictly preserving the OpenMM LJ cutoff $r_{c,\text{LJ}}$ (e.g., `9.0 Å`), quintic switch (`lj_switch_width`), and dispersion tail (`lj_dispersion_tail_energy`). Recalibrates SPME $\alpha$ and 5-smooth FFT grid $\mathbf{K}$ so total electrostatics remains exact.
2. **Water-H (`eps == 0`) Coulomb-only tile classification & 2-bucket spatial sort**: Separates LJ-active ($\epsilon > 0$) and Coulomb-only ($\epsilon = 0$) atoms into disjoint 32-atom tile domains via bit 30 of the spatial sort key. ~84% of tile pairs on solvated proteins (`dhfr_24k`) have zero LJ interactions, shrink their discovery radius from $r_{c,\text{LJ}} + \text{skin}$ to $r_{c,\text{elec}} + \text{skin}$, and execute a LJ-free warp template (`kHasLj = false`) in `warp_nonbonded.cu` and `pallas_tile_pairs.py`.
3. **3-class velocity-predictive skin buffer**: Splits travel budgets across heavy/water-O, RATTLE-H, and rigid water-H classes and dynamically computes a safe inner-loop step horizon $k_{\text{safe}}$ inside `jax.lax.while_loop` with zero host synchronization.

**Non-negotiable anti-gaming invariant** (per `.praxia/docs/research/261210_acemd-engine-audit.md`): Never truncate, shrink, or silently approximate $r_{c,\text{LJ}}$, `lj_switch_width`, or `lj_dispersion_tail_energy`.

---

## 2. Exact Zero-Approximation Hamiltonian Decoupling (`rc_elec < rc_lj`)

### 2.1 Mathematical Invariance

For periodic Ewald / SPME electrostatics, the total electrostatic energy splits identically across real and reciprocal space for **any** splitting parameter $\alpha > 0$ and direct cutoff $r_{c,\text{elec}} > 0$:
$$E_{\text{elec}}(\mathbf{r}; \alpha, r_{c,\text{elec}}, \mathbf{K}) = \sum_{\substack{i<j \\ r_{ij} < r_{c,\text{elec}}}} \frac{k_e q_i q_j \operatorname{erfc}(\alpha r_{ij})}{r_{ij}} + E_{\text{recip}}(\mathbf{r}; \alpha, \mathbf{K}) + E_{\text{self}}(\alpha) + E_{\text{bg}}(\alpha, V) + E_{\text{excl,erf}}(\alpha)$$
provided:
1. Direct-space pair interactions and `include_pme_excl_erf` exclusions share the **same** `pme_alpha` and `COULOMB_CONSTANT = 332.06371329919216`.
2. $\alpha(r_{c,\text{elec}}, \varepsilon_{\text{tol}})$ and $\mathbf{K}(\alpha, \mathbf{L}, \varepsilon_{\text{tol}})$ are both recalibrated against $r_{c,\text{elec}}$ so the truncated direct tail $\operatorname{erfc}(\alpha r_{c,\text{elec}})$ and reciprocal discretization error stay bounded by $\varepsilon_{\text{tol}}$ (`ewald_error_tolerance`, default `5e-4`).
3. **Prolate P=1 splitting** (`electrostatic_splitting="prolate_p1"`): `prolate_p1_influence_function`, `prolate_p1_dc_coeff`, `prolate_p1_self_energy_coeff`, and direct Horner polynomial $P_1(1 - r^2 / r_{c,\text{elec}}^2)$ all parameterize directly on $r_{c,\text{elec}}$ (`inv_rc = 1.0 / cutoff_elec`) with zero approximation.
4. **Disallowed non-split regimes**: Reaction Field (`rf_dielectric is not None`) and unsplit periodic `cutoff` electrostatics **alter the Hamiltonian** if $r_{c,\text{elec}} \neq r_{c,\text{LJ}}$. Therefore, `cutoff_elec < cutoff` MUST raise `ValueError` unless `do_pme` is `True` (Ewald/SPME or Prolate P=1).

### 2.2 SPME `alpha` & Grid Recalibration

In `src/prolix/physics/pme.py:334-362`, `compute_openmm_pme_params(box_size, cutoff=r_c_elec, ewald_error_tolerance=tol)` already implements:
$$\alpha = \frac{\sqrt{-\ln(2\varepsilon_{\text{tol}})}}{r_{c,\text{elec}}}, \qquad K_d = \operatorname{snap\_fft\_dim}\!\left(\left\lceil \frac{2\alpha L_d}{3\,\varepsilon_{\text{tol}}^{1/5}} \right\rceil\right)$$
where `snap_fft_dim` snaps $K_d$ to the smallest even 5-smooth integer $2^a 3^b 5^c$.

| Regime (`dhfr_24k`, $L = 62.23\text{ Å}$, $\varepsilon_{\text{tol}} = 5\times 10^{-4}$) | $r_{c,\text{elec}}$ | $\alpha$ ($\text{Å}^{-1}$) | 5-Smooth Grid $\mathbf{K}$ | Direct Coulomb Sphere Volume vs $9.0\text{ Å}$ |
| :--- | :---: | :---: | :---: | :---: |
| Coupled baseline | `9.0 Å` | `0.2810` | `60 × 60 × 60` | `100.0%` |
| Decoupled candidate A | `6.5 Å` | `0.3891` | `75 × 75 × 75` (or `72³` / `80³` per `L_d`) | **`37.7%`** (`-62.3%`) |
| Decoupled candidate B | `6.0 Å` | `0.4215` | `80 × 80 × 80` | **`29.6%`** (`-70.4%`) |
| Decoupled candidate C | `5.7 Å` | `0.4437` | `90 × 90 × 90` | **`25.4%`** (`-74.6%`) |

**Host parameter resolution rule in `EnsemblePlan._build_morton_soa_runner` (`src/prolix/api/ensemble_plan.py`)**:
- Resolve `cutoff_lj = cutoff` (from `ks_nb.cutoff_angstrom` or bundle).
- Resolve `cutoff_elec` from `ks_nb.cutoff_elec_angstrom` (or `nb_cfg.neighbor_list.cutoff_elec`, or bundle attribute `cutoff_elec_distance`, defaulting to `cutoff_lj`). Validate `0.0 < cutoff_elec <= cutoff_lj` (if `cutoff_elec > cutoff_lj`, raise `ValueError` in Phase 1).
- When `cutoff_elec < cutoff_lj`:
  - Require `do_pme == True` (else raise `ValueError`).
  - Recompute `pme_alpha` via `compute_openmm_pme_params(box_for_gd, cutoff=cutoff_elec, ewald_error_tolerance=ewald_tol)` **unless** `ks_nb.pme_alpha` or `ks_nb.pme_grid_dims` was explicitly overridden by the user (distinguish default `0.34` vs explicit user override, or recompute whenever `cutoff_elec < cutoff_lj` and user did not pass explicit `pme_grid_dims` / explicit non-default `pme_alpha`). Always pass `cutoff=cutoff_elec` to `compute_openmm_pme_params`, `prolate_p1_influence_function`, `prolate_p1_self_energy_coeff`, and `prolate_p1_dc_coeff`.

### 2.3 LJ Dispersion Tail, LJ-PME, and NPT Barostat Constants

1. **LJ tail (`src/prolix/physics/explicit_corrections.py`)**: `lj_dispersion_tail_energy(box, sigma, epsilon, cutoff, atom_mask, lj_switch_width=...)` MUST receive **`cutoff = cutoff_lj`** and `lj_switch_width`, NEVER `cutoff_elec`.
2. **NPT barostat (`src/prolix/api/ensemble_plan.py:902-977`)**: In `_compute_morton_npt_vol_constants`:
   - `c_tail[b]` uses `cutoff = cutoff_lj` and `lj_switch_width`.
   - `c_net_q[b]` uses the **recalibrated** `pme_alpha` (for SPME) or `prolate_p1_dc_coeff(cutoff_elec)` (for Prolate P=1).
3. **LJ-PME (`use_lj_pme=True`)**: `resolve_ljpme_parameters(..., cutoff=cutoff_lj)` and `_ewald_p6_lr_host(lj_alpha, cutoff_lj ** 2)` remain tied exclusively to `cutoff_lj`.

### 2.4 Dual-Cutoff Direct Kernel Evaluation (`cut_lj_sq` vs `cut_elec_sq`)

For any pair $(i, j)$ in a candidate tile pair $(t_i, t_j)$:
- `act_lj_geom = vp && (r2_raw < cut_lj_sq)`
- `act_elec = vp && (r2_raw < cut_elec_sq)`
- `has_lj = act_lj_geom && (sig_ij > 0) && (eps_ij > 0) && (!is_full)` (only evaluated when tile pair has LJ)
- `act_pair = act_elec || has_lj`

When `cutoff_elec < cutoff_lj`:
- Pairs with $r_{ij} \in [r_{c,\text{elec}}, r_{c,\text{LJ}})$ have `act_elec == false` and evaluate **only** the LJ force/energy (completely skipping `exp(-ar^2)`, Horner `erfc`, or Prolate $P_1$ evaluation).
- Note on exclusions with `include_pme_excl_erf=True`: excluded 1-2 / 1-3 / 1-4 pairs with $r_{ij} \ge r_{c,\text{elec}}$ are outside $r_{c,\text{elec}}$? **No!** Wait: in Ewald, reciprocal space includes *all* pairs regardless of $r_{ij}$, so `include_pme_excl_erf` must subtract $(1 - w_e) q_i q_j \operatorname{erf}(\alpha r_{ij})/r_{ij}$ for any excluded pair within the tile! Since 1-2 / 1-3 / 1-4 bonded pairs satisfy $r_{ij} \lesssim 4.5\text{ Å} < r_{c,\text{elec}}$ (for $r_{c,\text{elec}} \ge 5.0\text{ Å}$), `r2_raw < cut_elec_sq` holds automatically for physical bonds; however, to guarantee zero silent drop on stretched exclusions (or soft-start), any tile pair with `kHasExcl` checks `act_excl = vp && (is_full || is_14) && (r2_raw < cut_lj_sq)` (or forces `act_elec` when `kKeepExcl && (is_full || is_14)`). Specifically:
  $$\text{eval\_elec} = \text{act\_elec} \;\lor\; \big(k_{\text{KeepExcl}} \land (\text{is\_full} \lor \text{is\_14}) \land \text{vp} \land (r^2 < r_{c,\text{LJ}}^2)\big)$$
  where $\operatorname{erfc}(\alpha r) = 1 - \operatorname{erf}(\alpha r)$ is already zeroed for `is_full` except the $-\operatorname{erf}(\alpha r)/r$ subtraction when $w_e = 0$ (Wait: for `r >= rc_elec`, direct `erfc` is negligible $< 2\varepsilon_{\text{tol}}$, whereas `(w_e - 1)/r` in `(w_e - 1 + erfc)/r` is NOT negligible! Evaluating `eval_elec` as `act_elec` when `!is_excl` and using `(w_e - 1)/r` if `r >= rc_elec` — or setting a minimum `cutoff_elec >= 5.0 Å` and using `ew = (w_e - 1.0) + erfc_v` on `act_elec | is_excl_pair` — keeps `include_pme_excl_erf` exact even for stretched 1-4 pairs!). Let's specify: enforce `cutoff_elec >= 5.0` Å OR evaluate `(w_e - 1.0) + erfc_v` whenever `kKeepExcl && (is_full || is_14)` regardless of `cut_elec_sq` (using `vp` + `r2_raw < cut_lj_sq`).

---

## 3. Water-H (`eps == 0`) Coulomb-Only Tile Classification & 2-Bucket Spatial Sorting

### 3.1 Physical Classification Predicate

A real atom $i$ is classified as **Coulomb-only** iff `atom_mask[i] && (epsilons[i] == 0.0)`.
- **TIP3P / TIP4P / OPC water H**: $\epsilon_{\text{H}} = 0.0 \implies$ Coulomb-only (~`59.6%` of atoms in `dhfr_24k`: `14,046 / 23,558`).
- **CHARMM TIP3P water H** ($\epsilon_{\text{H}} \approx 0.046\text{ kcal/mol} > 0$) and **polar H with nonzero LJ**: $\epsilon > 0 \implies$ remains LJ-active, preserving 100% exact physics with zero force-field-name heuristics.
- Guard: disabled (`split_coulomb_only_tiles` treated as `False`) when `use_lj_pme=True` (since LJ-PME uses $b_{\text{disp}} \propto \sqrt{\epsilon}\sigma^3$, though `eps == 0` still has $b_{\text{disp}} = 0$, keeping `use_lj_pme` separate avoids coupling to Phase 1 flags) or when `epsilons` has no zero-epsilon real atoms (`n_coul_only == 0`).

### 3.2 30-Bit Spatial Code + Bit-30 Bucket Sort Key

All three spatial encoders in `src/prolix/physics/pallas_tile_pairs.py` (`_morton3d_encode_jax`, `_hilbert3d_encode_jax`, `_serpentine_grid2d_encode_jax`) must fit strictly within **30 bits** (`0x00000000 .. 0x3FFFFFFF`) so bit 30 (`0x40000000`) is available as the Coulomb-only bucket bit without colliding with `0x7FFFFFFF` (inactive padding):

- `_morton3d_encode_jax`: already 30 bits (`3 × 10` bits).
- `_hilbert3d_encode_jax(..., bits=10)`: already 30 bits.
- `_serpentine_grid2d_encode_jax`: currently uses `nx * ny <= 4096` (12-bit `col_id`) + 19-bit `z_q19` = **31 bits** (bit 30 collides!). **Fix**: clamp `nx * ny <= 2048` (11-bit `col_id`, supporting boxes up to `260 Å × 260 Å` at `target_w = 5.8 Å` since `45 × 45 = 2025 <= 2048`) so `(col_id << 19) | z_q19` is strictly **30 bits** (`<= 0x3FFFFFFF`).

In `_compute_spatial_sort_keys(..., eps_mask: jax.Array | None = None, split_coulomb_only: bool = False)`:
```python
base_code = code & jnp.int32(0x3FFFFFFF)
if split_coulomb_only and eps_mask is not None:
    is_coul_only = mask_bool & (eps_mask <= jnp.float32(0.0))
    bucketed_code = base_code | jnp.where(is_coul_only, jnp.int32(0x40000000), jnp.int32(0))
else:
    bucketed_code = base_code
return jnp.where(mask_bool, bucketed_code, jnp.int32(0x7FFFFFFF))
```

Resulting atom layout after `perm = jnp.argsort(codes, axis=-1)`:
- Tiles `0 .. n_lj_blocks - 1`: LJ-active atoms ($\epsilon > 0$); at most **1 boundary tile** (`boundary_ti = (n_lj_atoms - 1) // 32`) contains both $\epsilon > 0$ and $\epsilon = 0$ atoms.
- Tiles `n_lj_blocks .. n_act_blocks - 1`: **100% pure Coulomb-only tiles** ($\epsilon = 0$ for all 32 lanes).

### 3.3 Per-Tile LJ Bit, `pair_chunk_mask` Bit 5, & Dual-Radius Pair Discovery

1. **Per-tile LJ flag**: After permuting `eps_m` and `mask_m` in `pallas_build_morton_tile_pairs_gpu`:
   ```python
   tile_has_lj = jnp.any(
       (eps_m.reshape(B, n_act_blocks, _NB_BLOCK_N) > jnp.float32(0.0))
       & (mask_m.reshape(B, n_act_blocks, _NB_BLOCK_N) > 0),
       axis=-1,
   ).astype(jnp.int32)  # shape (B, n_act_blocks)
   ```
   A tile pair `(ti, tj)` has **any** LJ interaction iff `pair_has_lj = tile_has_lj[b, ti] & tile_has_lj[b, tj]` is `1` (because $\epsilon_{ij} = \sqrt{\epsilon_i \epsilon_j} = 0$ whenever either atom has $\epsilon = 0$).

2. **Dual-radius tile-pair discovery (`_discover_pairs_gpu` & `_build_tile_pairs_jax_fallback`)**:
   - Pass `r_eff_lj` (`cutoff_lj + skin_lj`), `r_eff_elec` (`cutoff_elec + skin_elec`), and `tile_has_lj` into `_discover_pairs_gpu` / `_build_tile_pairs_jax_fallback`.
   - For candidate pair `(ti, tj)`:
     - `pair_lj = (has_lj_i & (has_lj_j > 0))`
     - `r2_pair_lim = jnp.where(pair_lj, r2_lj_lim, r2_elec_lim)`
     - Coarse AABB, sub-tile (`4×4`) octant-jump AABB, and 8-atom quarter-tile `cmask` tests ALL compare against `r2_pair_lim` (and in `use_cell_grid`, `h_lim` / `cell_len` still anchor on `max(r_eff_lj, r_eff_elec)` for grid soundness).
   - **Quarter-tile `pair_chunk_mask` bit 5 (`CHUNK_MASK_HAS_LJ`)**:
     Extend the existing `int32` `pair_chunk_mask` (`bits 0..3`: 8-atom j-quarter flags; `bit 4`: `CHUNK_MASK_HAS_EXCL = 1 << 4`) with:
     - `CHUNK_MASK_HAS_LJ: int = 1 << 5` (`kChunkMaskHasLj = 1 << 5 = 32`).
     - In `_discover_pairs_gpu(..., emit=True)`: `cm_v = cm_v | jnp.where(pair_lj, jnp.int32(CHUNK_MASK_HAS_LJ), jnp.int32(0))`.
     - Zero extra HBM buffers, zero extra `input_output_aliases`, zero changes to `MortonTilePairState` pytree arity (adding `tile_has_lj` or keeping `cutoff_elec` scalar metadata).

3. **Capacity check (`estimate_max_tile_pairs`)**:
   With 2-bucket sorting, water O tiles (`~0.033 atoms/Å³`) have larger spatial AABBs (`~9.9 Å` cube vs `6.8 Å` all-atom), while H tiles (`~0.067 atoms/Å³`) use the smaller radius $r_{c,\text{elec}} + \text{skin}$. When `split_coulomb_only_tiles=True`, add a conservative `1.20×` multiplier on `est_per_tile` (using `cutoff=cutoff_lj` when `tile_has_lj` is unknown at static allocation time) so `max_pairs` never overflows.

### 3.4 Warp-Specialized CUDA FFI (`warp_nonbonded.cu`) & Pallas Direct Kernel (`pallas_tile_pairs.py`)

1. **`src/prolix/ffi/warp_nonbonded.cu`**:
   - Add `constexpr int32_t kChunkMaskHasLj = 1 << 5;` (`bit 5` of `pair_chunk_mask`).
   - Add attribute `float cutoff_elec` to `ProlixWarpNonbondedFwdF32` (and `WarpNonbondedFwdImpl`), computing `cut_lj_sq = cutoff * cutoff` and `cut_elec_sq = (cutoff_elec > 0.0f && cutoff_elec < cutoff) ? (cutoff_elec * cutoff_elec) : cut_lj_sq`.
   - Add `bool kHasLj` as a compile-time template parameter on `EvalTilePairQuarters<kElecMode, kComputeEnergy, kIncludeExclErf, kIsGeom, kHasExcl, kNoMic, kHasLj>`:
     - When `kHasLj == false`:
       - Do **not** load `sig_m`/`eps_m` into registers or shared memory `s_sigj`/`s_sqej` in `WarpNonbondedTilePairsKernel` (saves `256 B` SMEM writes + 2 global loads per j-tile and 2 global loads per i-tile reload!).
       - Compile out `sig_ij`, `eps_ij`, `has_lj`, `sr`, `xi6`, `xi6_2`, `e_lj`, `neg_de_lj_r` completely inside `EvalTilePairQuarters`.
       - Distance check simplifies to `act_elec = vp && (r2_raw < cut_elec_sq)` (plus exclusion retention if `kKeepExcl && (is_full || is_14)`).
     - When `kHasLj == true`:
       - Compute `act_elec = vp && (r2_raw < cut_elec_sq)` and `has_lj = vp && (r2_raw < cut_lj_sq) && (sig_ij > 0.0f) && (eps_ij > 0.0f) && (!is_full)`.
       - Warp ballot `if (__any_sync(kFullMask, act_elec || has_lj))` guards `rsqrtf`; inside it, `if (__any_sync(kFullMask, act_elec || (kKeepExcl && has_excl_in_warp)))` guards `erfc` / `ProlateP1` so pairs in $[r_{c,\text{elec}}, r_{c,\text{LJ}})$ skip electrostatic special-function evaluations at warp granularity!
   - Dispatch in `WarpNonbondedTilePairsKernel`:
     ```cpp
     const bool pair_has_lj = (!has_chunk_mask) || ((cmask_raw & kChunkMaskHasLj) != 0);
     ```
     Note: When `has_chunk_mask` is false (legacy caller without bit 5), `pair_has_lj = true` preserves 100% backward compatibility. (To avoid 24× template explosion, gate `EvalTilePairQuarters<..., kHasExcl, kNoMic, kHasLj>` only for `(kElecMode == kEwald || kElecMode == kProlateP1)` or keep `kHasExcl` + `kHasLj` on the hot `!is_geom && no_mic` and `no_mic` paths, falling back to `kHasLj=true` on rare slow paths if binary size / compile time dictates.)

2. **`src/prolix/physics/pallas_tile_pairs.py`**:
   - Add `cutoff_elec: float | None = None` to `_pallas_bonded_and_tile_pairs_soa`, `pallas_bonded_and_tile_pairs_fused`, `pallas_morton_tile_pairs_energy`, `pallas_morton_tile_pairs_forces`, `pallas_tile_pairs_param_grads`, `pallas_build_morton_tile_pairs_gpu`, `build_tile_pair_neighbor_list`, and `update_tile_pair_neighbor_list_if_needed`.
   - In `_eval_tp_cta` / `_eval_chunk_pair_32x8`:
     - Compute `cut_lj_sq = cutoff ** 2`, `cut_elec_sq = (cutoff_elec ** 2) if (cutoff_elec is not None and cutoff_elec < cutoff) else cut_lj_sq`.
     - Read `has_lj_pair = ((cmask & jnp.int32(CHUNK_MASK_HAS_LJ)) != 0)` when `has_chunk_mask` is True; wrap `_eval_chunk_pair_32x8` with static `lj_enabled=True/False` branches (under `jax.lax.cond(has_lj_pair, ...)` when `split_coulomb_only_tiles` is active) so the Triton Pallas fallback and `interpret=True` path match the CUDA FFI kernel bit-for-bit.
   - In `pallas_tile_pairs_param_grads`: propagate `cutoff_elec` into `cut_elec_sq` vs `cut_lj_sq` so `jax.grad` w.r.t. `(positions, charges, sigmas, epsilons, box)` matches analytical energy derivatives when $r_{c,\text{elec}} < r_{c,\text{LJ}}$.

---

## 4. 3-Class Velocity-Predictive Skin Buffer (Zero Host Sync)

### 4.1 Exact 3-Class Partition (Static Setup)

Inside `build_baoab_soa_static_plan` (`src/prolix/physics/settle.py`) or `_build_morton_soa_runner` (`src/prolix/api/ensemble_plan.py`), classify every active atom $i \in [0, n_{\text{act}})$ into an integer class array `atom_skin_class` of shape `(B, n_act)` (`int32`, computed once on host/setup):
- **Class `2` (`water_h`)**: All H atoms belonging to rigid SETTLE waters (`wi_b[:, :, 1]` and `wi_b[:, :, 2]` where `wm_b > 0`).
- **Class `1` (`rattle_h`)**: Remaining constrained light atoms (`constrained_atom_mask > 0` and `mass < 3.5 amu`, i.e., `cH0..cH3` in RATTLE clusters).
- **Class `0` (`heavy`)**: All remaining active atoms (protein/ligand heavy atoms, ions, and water oxygens `wi_b[:, :, 0]`).

Inactive padding atoms (`!atom_mask`) carry `mask = 0` and never contribute to class displacement or velocity maxima.

### 4.2 Soundness Proof with Per-Class Travel Budgets & Hysteresis

Assign per-class trigger displacement budgets $(b_0, b_1, b_2)$ and build budgets $(b_0^{\text{build}}, b_1^{\text{build}}, b_2^{\text{build}})$ with hysteresis $\delta_{\text{hys}} = 0.05\text{ Å}$ (`b_c^{\text{build}} = b_c + \delta_{\text{hys}}$):
- Default normalized budgets scaled inversely with $\sqrt{m_c}$ relative to base `skin` $S$ (so expected time-to-rebuild $\tau_c \approx b_c / v_{\text{rms},c}$ is balanced across classes):
  - $b_0 = 0.25\,S$ (heavy / water-O, $m \ge 12\text{ amu}$),
  - $b_1 = 0.45\,S$ (RATTLE-H),
  - $b_2 = 0.55\,S$ (rigid water-H, $m = 1.008\text{ amu}$).
  *(Notice: for coupled heavy-heavy pairs, $b_0^{\text{build}} + b_0^{\text{build}} = 0.50\,S + 0.10\text{ Å}$, cutting O–O / solute-solute skin padding by ~`45%` vs uniform $S$, while water-H gets $0.55\,S$ travel headroom before forcing a rebuild!)*
- Define per-tile build budget on GPU during `pallas_build_morton_tile_pairs_gpu`:
  $$b_{\text{tile}}(t) = \max_{i \in t,\, \text{mask}_i > 0} b_{c(i)}^{\text{build}}, \qquad r_{\text{eff}}(t_i, t_j) = r_{\text{cut}}(t_i, t_j) + b_{\text{tile}}(t_i) + b_{\text{tile}}(t_j)$$
  where $r_{\text{cut}}(t_i, t_j) = r_{c,\text{LJ}}$ if `pair_has_lj` else $r_{c,\text{elec}}$.
- **Triangle-inequality soundness**: As long as $\max_{i : c(i)=c} \|\text{MIC}(\mathbf{r}_i(t) - \mathbf{r}_{i,\text{ref}})\| \le b_c^{\text{build}}$ for all $c \in \{0, 1, 2\}$, any pair $(i, j)$ within $r_{\text{cut}}(t_i, t_j)$ at time $t$ satisfied $r_{ij}(0) \le r_{\text{cut}} + b_{\text{tile}}(t_i) + b_{\text{tile}}(t_j) = r_{\text{eff}}(t_i, t_j)$ at build time. **Zero missed pairs.**

### 4.3 Zero-Host-Sync Velocity-Predictive Step Horizon (`k_safe`)

Inside `_chunk_body` of `_jit_run` (`src/prolix/api/ensemble_plan.py`), all checks execute purely on GPU tensors inside `jax.lax.while_loop` (zero `device_get`, zero host callbacks, zero Python `if`):

1. **Per-class displacement & max speed** (over active atoms `(B, n_act)`):
   $$\Delta r_i = \|\text{MIC}(\mathbf{r}_i - \mathbf{r}_{i,\text{ref}})\|_2, \qquad d_{b,c} = \max_{i : c(i)=c} \Delta r_{b,i}$$
   $$v_{b,i} = \frac{\|\mathbf{p}_{b,i}\|_2}{m_{b,i}}, \qquad v_{\max,b,c} = \max_{i : c(i)=c} v_{b,i}$$
   *(Uses `px, py, pz` and `mx, my, mz` already in GPU HBM; `3` masked reductions over `(B, n_act)` take `< 3 µs` on L40S.)*
2. **Exact rebuild trigger**:
   $$\text{need\_rebuild}_b = \bigvee_{c=0}^{2} \left( d_{b,c}^2 > b_c^2 \right)$$
   Dispatches `_keep_reb`, `_do_sparse_rebuild` (`1 <= n_dirty <= sparse_rebuild_max`), or `_do_full_rebuild` (`n_dirty > sparse_rebuild_max`) identically to the existing selective rebuild switch. After rebuild, $d_{b,c} = 0$.
3. **Thermal OU safety speed & predictive chunk horizon $k_{\text{safe}}$**:
   For Langevin BAOAB with $\gamma > 0$, thermal velocity fluctuations satisfy $\sigma_{v,c} = \sqrt{3 k_B T / m_c}$ (using representative class masses $m_0 = 12.0$, $m_1 = m_2 = 1.008\text{ amu}$, or `0.0` when $\gamma = 0$ NVE / $k_B T = 0$):
   $$v_{\text{bound},b,c} = v_{\max,b,c} + \kappa_{\text{th}} \sqrt{\frac{3 k_B T_b}{m_c}}, \qquad \kappa_{\text{th}} = 1.5 \cdot \mathbb{I}[\gamma > 0]$$
   Remaining headroom $h_{b,c} = \max(0.0, b_c - d_{b,c})$ yields the batch-wide conservative safe step count:
   $$k_{\text{pred},b,c} = \left\lfloor \frac{0.85 \cdot h_{b,c}}{\Delta t_b \cdot \max(v_{\text{bound},b,c},\, 10^{-6})} \right\rfloor, \qquad k_{\text{safe}} = \operatorname{clip}\!\left(\min_{b,c} k_{\text{pred},b,c},\; 1,\; k_{\max}\right)$$
   where $k_{\max} = \text{chunk\_k\_max}$ (default `max(chunk_k, 40)` when `predictive_skin=True`, capped by `n_steps_i32 - step_i` and `next_baro - step_i` in NPT).
   `k_cur = k_safe` (a `jnp.int32` device scalar) feeds directly into `jax.lax.fori_loop(jnp.int32(1), k_cur, _inner_step, ...)`, matching the existing dynamic-bound `fori_loop` pattern in `ensemble_plan.py:2127-2128` with **zero host synchronization**.
4. **Hysteresis safety guarantee**: Because trigger threshold is $b_c$ while build radius uses $b_c^{\text{build}} = b_c + \delta_{\text{hys}}$ ($\delta_{\text{hys}} = 0.05\text{ Å}$), even if a single step at $k_{\text{safe}}$ incurs a rare $> 3\sigma$ thermal kick overshooting $b_c$ by $< 0.05\text{ Å}$, the pair list remains 100% sound until `_check_and_rebuild` fires at the top of the next `_chunk_body` iteration. (For ultra-conservative debug/test verification, an optional `did_overshoot` bool OR-accumulator can assert `max(d_{b,c}) <= b_c^{\text{build}}`.)

---

## 5. Exact File/Symbol Diffs & `redsox` U1/U5 `KnobSurface` Governance

### 5.1 Governance Contract Requirements

Per `tests/test_redsox_openmm_knob_governance.py` and `src/prolix/governance/redsox_adapter.py`:
- **U5 Superset**: Every field of `ProlixOpenMMConfig`, `NonbondedConfig`, `NeighborListConfig`, and OpenMM schemas must map into `KnobSurface` via `SUPERSET_ALIAS_MAP` with `missing_fields == frozenset()`.
- **U1 Consumer Reachability**: Every non-inert leaf of `KnobSurface`, `NonbondedConfig`, `NeighborListConfig`, and `ProlixOpenMMConfig` must be AST-read (`ast.Attribute` Load or `getattr`/`hasattr` string constant) inside `DEFAULT_CONSUMER_PATHS` (`src/prolix/physics`, `src/prolix/api`, `src/prolix/openmm`, `src/prolix/pallas_kernels.py`, `src/prolix/batched_energy.py`, `src/prolix/batched_simulate.py`), excluding `DEFAULT_EXCLUDED_DECLARATION_MODULES` (`knob_surface.py`, `nonbonded_config.py`, `config.py`, `spec.py`, `simulate.py`).
- **Empty Pending Allowlist**: `PENDING_EPIC_KNOBS == frozenset()` (`src/prolix/governance/pending_knobs.py` stays untouched).
- **Strict Leaf Invariant**: `src/prolix/knob_surface.py` and `src/prolix/openmm/config.py` remain 0-`prolix`-dependency leaf modules (`tests/test_import_architecture.py`).

### 5.2 Exact Symbol-Level Diff Plan

| File | Symbol(s) | Exact Change |
|---|---|---|
| `src/prolix/knob_surface.py` | `NonbondedControls` | Add `cutoff_elec_angstrom: float \| None = None` and `skin_angstrom: float \| None = None`. |
| `src/prolix/knob_surface.py` | `PallasControls` | Add `split_coulomb_only_tiles: bool = False` *(flip to `True` in Stage 3 after L40S A/B parity gate)* and `predictive_skin: bool = False` *(flip to `True` alongside)*. |
| `src/prolix/physics/nonbonded_config.py` | `NeighborListConfig` | Add `cutoff_elec: float \| None = None`; validate in `__post_init__` (`cutoff_elec > 0` and `cutoff_elec <= cutoff` when set). |
| `src/prolix/governance/redsox_adapter.py` | `SUPERSET_ALIAS_MAP` | Add `"cutoff_elec": "cutoff_elec_angstrom"`, `"rc_elec": "cutoff_elec_angstrom"`, `"ProlixOpenMMConfig.cutoff_elec_angstrom": "cutoff_elec_angstrom"`, `"ProlixOpenMMConfig.split_coulomb_only_tiles": "split_coulomb_only_tiles"`, `"ProlixOpenMMConfig.predictive_skin": "predictive_skin"`. |
| `src/prolix/openmm/config.py` | `ProlixOpenMMConfig`, `_FIELD_PARSERS`, `_CANONICAL_NAMES`, `_EXTRA_ALIASES` | Add `cutoff_elec_angstrom: float \| None = None`, `split_coulomb_only_tiles: bool = False`, `predictive_skin: bool = False` (`44 -> 47` fields); add `_parse_opt_float` / `_parse_bool` parsers, PascalCase names (`CutoffElecAngstrom`, `SplitCoulombOnlyTiles`, `PredictiveSkin`), aliases (`cutoffelec`, `rcelec`, `splitcoulombonlytiles`, `predictiveskin`), and finite positive validation in `__post_init__`. |
| `src/prolix/openmm/context.py` | `ProlixContext` / `_build_pallas_runner` | AST-read `self._config.cutoff_elec_angstrom`, `self._config.split_coulomb_only_tiles`, `self._config.predictive_skin` and forward to `EnsemblePlan` / `pallas_morton_tile_pairs_forces` (satisfies U1 for `ProlixOpenMMConfig`). |
| `src/prolix/physics/pallas_tile_pairs.py` | `_serpentine_grid2d_encode_jax`, `_compute_spatial_sort_keys`, `_discover_pairs_gpu`, `_build_tile_pairs_jax_fallback`, `pallas_build_morton_tile_pairs_gpu`, `build_tile_pair_neighbor_list`, `update_tile_pair_neighbor_list_if_needed`, `_pallas_bonded_and_tile_pairs_soa`, `pallas_bonded_and_tile_pairs_fused`, `pallas_morton_tile_pairs_energy`, `pallas_morton_tile_pairs_forces`, `pallas_tile_pairs_param_grads`, `estimate_max_tile_pairs` | 30-bit serpentine key (`nx * ny <= 2048`), bit-30 `0x40000000` Coulomb-only bucket sort, `tile_has_lj` + `CHUNK_MASK_HAS_LJ = 1 << 5`, dual `r_eff_lj` / `r_eff_elec` discovery, per-class `b_build` skin support, `cutoff_elec` propagation through forward + `custom_vjp` backward + FFI call. |
| `src/prolix/ffi/nonbonded.py` | `CHUNK_MASK_HAS_LJ`, `ffi_nonbonded_tile_pairs_fwd` | Export `CHUNK_MASK_HAS_LJ: int = 1 << 5`; add `cutoff_elec: float \| None = None` arg (passed as `np.float32(cutoff_elec if cutoff_elec is not None else cutoff)`). |
| `src/prolix/ffi/warp_nonbonded.cu` | `kChunkMaskHasLj`, `EvalTilePairQuarters`, `WarpNonbondedTilePairsKernel`, `WarpNonbondedFwdImpl`, `ProlixWarpNonbondedFwdF32` | Add `.Attr<float>("cutoff_elec")`, `cut_elec_sq`, `kHasLj` template parameter skipping SMEM/global `sig`/`eps` loads and LJ math when `!(cmask & kChunkMaskHasLj)`, and warp-ballot `erfc`/Prolate skip when `r >= cutoff_elec`. |
| `src/prolix/physics/settle.py` | `build_baoab_soa_static_plan` | Precompute `atom_skin_class` `(B, N)` (`0=heavy`, `1=rattle_h`, `2=water_h`) in `soa_plan` on setup. |
| `src/prolix/api/ensemble_plan.py` | `EnsemblePlan.__init__`, `_resolve_morton_eff_skin`, `_compute_morton_npt_vol_constants`, `_build_morton_soa_runner` | AST-read `ks_nb.cutoff_elec_angstrom`, `ks_nb.skin_angstrom`, `ks_pallas.split_coulomb_only_tiles`, `ks_pallas.predictive_skin`, `nlc.cutoff_elec` (satisfies U1 for `KnobSurface` & `NeighborListConfig`); recalibrate SPME `alpha`/`grid_dims` on `cutoff_elec`; preserve `cutoff_lj` in `lj_dispersion_tail_energy`; wire 3-class budgets + device `k_safe` loop. |
| `tests/test_redsox_openmm_knob_governance.py` | `test_openmm_platform_property_roundtrip`, `test_u1_consumer_reachability_100_percent` | Update `44 -> 47` field/property count assertion, add new knobs to `required_active_surface` and roundtrip dict. |

---

## 6. Portable StableHLO Export Fallback (`export_context()`)

Under `with prolix.export.export_context():`:
1. **Zero FFI / Triton custom calls**: `can_use_ffi_nonbonded(...)` in `src/prolix/ffi/nonbonded.py:165` checks `in_export or _in_export_context()`, returning `False` immediately. `pallas_build_morton_tile_pairs_gpu` and `_pallas_bonded_and_tile_pairs_soa` force `interpret=True` when `in_export_context()` is `True`.
2. **Pure-JAX 2-bucket sort & dual-cutoff discovery**:
   - `_compute_spatial_sort_keys` uses only bitwise/integer/where JAX primitives (`0x3FFFFFFF`, `0x40000000`, `0x7FFFFFFF`) — 100% StableHLO-portable.
   - `_build_tile_pairs_jax_fallback` receives `tile_has_lj`, `r_eff_lj_sq`, and `r_eff_elec_sq`, computing elementwise `r_eff_pair_sq = jnp.where(tile_has_lj[:, None] & tile_has_lj[None, :], r_eff_lj_sq, r_eff_elec_sq)` for coarse AABB, `4×4` sub-tile AABB, and `cmask` quarter checks, and sets `CHUNK_MASK_HAS_LJ` on `pair_chunk_mask` via `jnp.where`.
3. **Pure-JAX direct evaluation & VJP**:
   - `_pallas_bonded_and_tile_pairs_soa` (`interpret=True`) and `pallas_tile_pairs_param_grads` (`interpret=True`) evaluate dual `cut_elec_sq` / `cut_lj_sq` using pure JAX `jnp.where` / `jax.lax.cond`, guaranteeing **zero** `triton`, `mosaic`, `pallas`, `xla.gpu`, or vendor `custom_call` ops in `jax.export.export(...)`.
4. **Explicit guardrail test**: Add a case in `tests/test_stablehlo_export_guardrails.py` lowering `pallas_morton_tile_pairs_energy` and `jax.grad(pallas_morton_tile_pairs_energy)` with `cutoff=9.0, cutoff_elec=6.0, split_coulomb_only_tiles=True` under `export.export_context()`, asserting `assert_portable(...)` and numeric parity vs dense pure-JAX reference.

---

## 7. Verification & Benchmark Plan

### 7.1 Unit & Static Governance Gates (CPU / Fast CI)

1. `python3 scripts/ci/import_graph.py` — 0 cycles, 0 unallowlisted lazy imports.
2. `tests/test_redsox_openmm_knob_governance.py` — U5 `0` missing knobs, U1 `100%` consumer reachability, `PENDING_EPIC_KNOBS == frozenset()`.
3. `tests/test_stablehlo_export_guardrails.py` — 0 forbidden `custom_call` markers for decoupled `rc_elec < rc_lj` + `split_coulomb_only_tiles=True` energy & `jax.grad`.
4. **Component & anti-dilution parity (`compute_subgroup_force_parity`, `src/prolix/profiling/parity.py:257`)**:
   - Compare decoupled (`cutoff=9.0, cutoff_elec=6.0/6.5`, recalibrated SPME $\alpha, \mathbf{K}$, `split_coulomb_only_tiles=True`) against coupled exact Ewald/SPME oracle (`float64` reference and OpenMM CUDA reference) on `1uao_2k` and `dhfr_24k`:
     - `term_forces`: decompose **`lj`**, **`elec_total`** (`direct + recip + self + bg + excl`), and **`bonded`** separately so accurate electrostatics cannot mask LJ truncation (`bathos` orthogonal-decomposition rule).
     - **Gate**: `force_term_lj_max_abs_err <= 1e-4` (`f32` / `1e-10` `f64`, zero LJ discrepancy!), `force_solute_rel_rms_err <= 5e-4`, `force_all_rel_rms_err <= 5e-4`, `lj_dispersion_tail_energy` difference `== 0.0`.
     - **Parameter VJP gate**: `jax.grad` w.r.t. `(positions, charges, sigmas, epsilons, box)` matches finite differences and pure-JAX reference to `rel_err <= 1e-4` (`f32`).
5. **`#4022` 12-Step $\sin^2(\pi n / 12)$ Applied-Force & Skin Soundness Gate**:
   - Run 12-step trajectory perturbations (`n = 0..11`) with non-zero velocity kicks & per-class skin rebuilds (covering `single` and `mixed`, orthorhombic and NPT, `split_coulomb_only_tiles=True` and `predictive_skin=True`) comparing constraint-projected / applied forces against fresh uncached rebuilds at every step:
     - **Gate**: Zero missed pairs (`max_abs_force_diff <= 1e-4` kcal/(mol·Å) in `f32`, `<= 1e-9` in `mixed`), `did_overshoot == False`, and `0` host syncs inside `jax.lax.while_loop`.

### 7.2 NVE Drift & Thermodynamic Parity (GPU)

- **NVE energy conservation** (`dhfr_24k`, `dt = 2.0 fs`, HBonds + `mixed` precision `float64` SETTLE, `cmm_frequency=1`, $\ge 100\text{ ps}$):
  - **Gate**: Total energy drift `|dE/dt| <= 0.002 kcal/mol/atom/ns` (and `< 1 K/ns`), strictly matching or beating coupled `rc_elec = rc_lj = 9.0 Å` baseline without burning margin (`margin_burn <= 0.85`).
- **NPT density & virial parity** (`dhfr_24k`, `300 K`, `1.0 atm`):
  - **Gate**: Equilibrium density within `±0.5%` of OpenMM CUDA `9.0 Å` reference (`0` tail-cutoff bias).

### 7.3 NVIDIA L40S A/B Benchmark & Throughput / VRAM Targets (`bathos`)

All cluster runs execute via `bth run --tags lever4-4018 --campaign-id <id> --output-paths <out.json> -- uv run python ...` with OpenMM CUDA anti-fallback guard (`require_openmm_cuda_context`) and `ptxas` / `margin_burn` diagnostics (`src/prolix/profiling/loop.py`):

| Benchmark Cell (L40S `sm_89`, `single` / `mixed`) | Baseline (`docs/benchmarks/`) | Target (#4018 `rc_elec=6.0–6.5 Å`, Water-H Tiles, 3-Class Skin) | VRAM Target |
| :--- | :--- | :--- | :--- |
| `morton_tile_pairs.dhfr_24k.B1.single` (CUDA FFI + `#4018`) | `0.4230 ms` device / `0.4885 ms` step | **`<= 0.055 ms`** device (`>= 7.5×` kernel speedup) | `<= 75 MB` |
| `morton_tile_pairs.dhfr_24k.B16.single` (CUDA FFI + `#4018`) | `8.1452 ms` device / `8.1684 ms` step | **`<= 0.55 ms`** device (`<= 0.035 ms/rep`, `>= 14×` speedup) | `<= 850 MB` *(reduced `max_pairs`)* |
| `e2e_explicit_step.dhfr_24k.B1.single` (FFI direct + FFI SPME) | `0.5878 ms` device / `0.7174 ms` step | **`<= 0.110 ms`** step (`>= 6.5×` speedup) | `<= 80 MB` |
| `EnsemblePlan` `DHFR_24k_pme` (`B=16..32`, `dt=2 fs`, `single`) | `0.1401 ms/rep` (`38.5 ns/day/rep`) | **`< 0.080 ms/rep`** (`sub-80 µs/step`, `>= 67.5 ns/day/rep`, beating OpenMM MPS `0.0821 ms/rep`) | `<= 45 MB/rep` marginal |
| `EnsemblePlan` `1UAO_solvated_2k` (`B=32`, `dt=2 fs`, `single`) | `0.0464 ms/rep` (`116.3 ns/day/rep`) | **`<= 0.035 ms/rep`** (`>= 154 ns/day/rep`) | `<= 15 MB/rep` marginal |
