"""Morton 32x32 tile-pair skin-rebuild, fused bonded+tile-pair megakernel, and param VJP (MK-65/71/72/73)."""

from __future__ import annotations

import functools
import math
import os
from typing import Any, Literal, NamedTuple, cast, overload

import jax
import jax.core
import jax.interpreters.ad
import jax.numpy as jnp
import numpy as np
from jax._src.pallas.primitives import load as _pl_load
from jax._src.pallas.primitives import store as _pl_store
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt
from jax.scipy.special import erf, erfc

from prolix.constants import PROLATE_P1_BETAS
from prolix.export import in_export_context, resolve_pallas_compiler_params
from prolix.ffi.nonbonded import (
    CHUNK_MASK_HAS_EXCL,
    CHUNK_MASK_HAS_LJ,
    ELEC_MODE_COULOMB,
    ELEC_MODE_EWALD,
    ELEC_MODE_PROLATE_P1,
    ELEC_MODE_RF,
    FLAG_COMPUTE_ENERGY,
    FLAG_HAS_CHUNK_MASK,
    FLAG_INCLUDE_EXCL_ERF,
    FLAG_IS_GEOM,
    FLAG_UNIT_LAM,
    can_use_ffi_nonbonded,
    ffi_nonbonded_tile_pairs_fwd,
    require_ffi_nonbonded,
)
from prolix.physics.optimization import _lj_switch_weight_and_deriv
from prolix.physics.pallas_bonded import (
    _add3,
    _cross3,
    _dot3,
    _eval_cmap_horner_cell,
    _min_image3,
    _pl_atomic_add_1d,
    _pl_atomic_add_hi_lo_1d,
    _pl_atomic_add_i32_1d,
    _reconstruct_hi_lo_i32_to_f32,
    _scale3,
    _split_f32_to_hi_lo_i32,
    _sub3,
    _torsion_angle_and_atom_grads_vec3,
    _triton_erf,
    _triton_erfc,
    _triton_gpu_available,
)
from prolix.physics.pbc import invert_box_lower_triangular

COULOMB_CONSTANT: float = 332.06371329919216
DEFAULT_NPT_BOX_SAFETY: float = 1.15
_NB_BLOCK_N: int = 32
_NB_CHUNK_J: int = 8
_SUB_TILES: int = 4
_BLOCK_B: int = 64

# Precomputed Horner coefficients (descending order) for L_6(alpha_lj, r^2) = (1 - g_6(y)) / r^6
# and dL_6 / d(r^2) on y = (alpha_lj * r)^2 < 2.0 (see samples/ltoir-usage/ewald.py, Apache-2.0).
_P6_LR_HORNER_F32_DESC: tuple[float, ...] = tuple(
    ((-1.0) ** n) / (2.0 * float(math.factorial(n)) * float(n + 3))
    for n in range(16, -1, -1)
)
_P6_LR_DR2_HORNER_F32_DESC: tuple[float, ...] = tuple(
    ((-1.0) ** (m + 1)) / (2.0 * float(math.factorial(m)) * float(m + 4))
    for m in range(16, -1, -1)
)


def _ewald_p6_lr_host(alpha_lj: float, r2: float) -> float:
    """Host scalar evaluation of ``L_6(alpha_lj, r^2) = (1 - g_6(alpha_lj * r)) / r^6``."""
    a2 = float(alpha_lj) * float(alpha_lj)
    y = a2 * float(r2)
    if y < 2.0:
        acc = 0.0
        for n in range(24, -1, -1):
            c_n = ((-1.0) ** n) / (2.0 * float(math.factorial(n)) * float(n + 3))
            acc = c_n + y * acc
        return acc * (a2 * a2 * a2)
    g6 = math.exp(-y) * (1.0 + y + 0.5 * y * y)
    return (1.0 - g6) / (float(r2) ** 3)


def _triton_ewald_p6_lr_and_deriv(
    r2_raw: jax.Array,
    dist: jax.Array,
    inv_r: jax.Array,
    inv_r2: jax.Array,
    act: jax.Array,
    alpha_lj: float,
    dtype: Any,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate ``L_6(alpha_lj, r^2)`` and ``dL_6 / dr`` safely inside Pallas/Triton kernels."""
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    six = jnp.asarray(6.0, dtype=dtype)
    a2_f = float(alpha_lj) * float(alpha_lj)
    a6_f = a2_f * a2_f * a2_f
    a8_f = a6_f * a2_f
    a2 = jnp.asarray(a2_f, dtype=dtype)
    a6 = jnp.asarray(a6_f, dtype=dtype)
    a8 = jnp.asarray(a8_f, dtype=dtype)

    y = a2 * r2_raw
    small = y < two
    small_y = jnp.where(small, y, zero)

    t_val = zero
    for c_f in _P6_LR_HORNER_F32_DESC:
        t_val = jnp.asarray(c_f, dtype=dtype) + small_y * t_val
    l6_small = t_val * a6

    td_val = zero
    for d_f in _P6_LR_DR2_HORNER_F32_DESC:
        td_val = jnp.asarray(d_f, dtype=dtype) + small_y * td_val
    dl6_dr_small = two * dist * (td_val * a8)

    y_large = jnp.where(small, two, y)
    inv_r2_lg = jnp.where(small, one, inv_r2)
    inv_r_lg = jnp.where(small, one, inv_r)
    inv_r6_lg = inv_r2_lg * inv_r2_lg * inv_r2_lg
    inv_r7_lg = inv_r6_lg * inv_r_lg
    exp_my = jnp.exp(zero - y_large)
    one_minus_g6 = one - exp_my * (one + y_large + half * y_large * y_large)
    l6_large = one_minus_g6 * inv_r6_lg
    y3_exp = y_large * y_large * y_large * exp_my
    dl6_dr_large = (y3_exp - six * one_minus_g6) * inv_r7_lg

    l6 = jnp.where(act, jnp.where(small, l6_small, l6_large), zero)
    dl6_dr = jnp.where(act, jnp.where(small, dl6_dr_small, dl6_dr_large), zero)
    return l6, dl6_dr


def _triton_erfc_from_exp(x_pos: jax.Array, ex_t: jax.Array) -> jax.Array:
    """Float32-accurate ``erfc(x)`` for ``x >= 0`` reusing precomputed ``exp(-x^2)``."""
    dt = x_pos.dtype
    one = jnp.asarray(1.0, dtype=dt)
    t = one / (one + jnp.asarray(0.3275911, dtype=dt) * x_pos)
    poly = t * (
        jnp.asarray(0.254829592, dtype=dt)
        + t
        * (
            jnp.asarray(-0.284496736, dtype=dt)
            + t
            * (
                jnp.asarray(1.421413741, dtype=dt)
                + t
                * (
                    jnp.asarray(-1.453152027, dtype=dt)
                    + t * jnp.asarray(1.061405429, dtype=dt)
                )
            )
        )
    )
    return poly * ex_t


def _normalize_lj_combining_rule(lj_combining_rule: str) -> str:
    """Validate and canonicalize ``lj_combining_rule`` to ``'lorentz_berthelot'`` or ``'geometric'``."""
    rule = str(lj_combining_rule).strip().lower().replace("-", "_")
    if rule not in ("lorentz_berthelot", "geometric"):
        raise ValueError(
            f"Unsupported lj_combining_rule={lj_combining_rule!r}; "
            "expected 'lorentz_berthelot' or 'geometric'."
        )
    return rule


def _eff_cutoff_elec(cutoff: float, cutoff_elec: float | None) -> float:
    """Return the direct-space electrostatic cutoff, defaulting to ``cutoff``."""
    if cutoff_elec is None:
        return float(cutoff)
    return float(cutoff_elec)


def _normalize_electrostatic_splitting(electrostatic_splitting: str) -> str:
    """Validate and canonicalize ``electrostatic_splitting`` to ``'ewald'`` or ``'prolate_p1'``."""
    splitting = str(electrostatic_splitting).strip().lower().replace("-", "_")
    if splitting in ("ewald", "spme", "pme"):
        return "ewald"
    if splitting in ("prolate_p1", "prolate", "prolate_pme"):
        return "prolate_p1"
    raise ValueError(
        f"Unsupported electrostatic_splitting={electrostatic_splitting!r}; "
        "expected 'ewald' or 'prolate_p1'."
    )


def _triton_prolate_p1_poly_and_dp_dy(
    y: jax.Array,
    dtype: Any,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate Prolate P=1 ``P_1(1 - y)`` and ``dP_1/dy`` via degree-6 Horner FMAs."""
    p_val = jnp.asarray(PROLATE_P1_BETAS[6], dtype=dtype)
    for b_j in reversed(PROLATE_P1_BETAS[:-1]):
        p_val = jnp.asarray(b_j, dtype=dtype) + y * p_val
    dp_dy = jnp.asarray(6.0 * PROLATE_P1_BETAS[6], dtype=dtype)
    for j in range(5, 0, -1):
        dp_dy = jnp.asarray(float(j) * PROLATE_P1_BETAS[j], dtype=dtype) + y * dp_dy
    return p_val, dp_dy


def reaction_field_k_c(cutoff: float, rf_dielectric: float) -> tuple[float, float]:
    """Compute OpenMM reaction-field ``(k_rf, c_rf)`` safely including conductor limit ``rf_dielectric=inf``."""
    rc = float(cutoff)
    if rc <= 0.0:
        raise ValueError("cutoff must be positive")
    eps = float(rf_dielectric)
    if eps <= 0.0:
        raise ValueError("rf_dielectric must be positive")
    inv_rc = 1.0 / rc
    inv_rc3 = inv_rc * inv_rc * inv_rc
    inv_eps = 1.0 / eps  # 0.0 when eps == +inf (conductor limit), avoiding inf/inf NaN
    denom = 2.0 + inv_eps
    k_rf = inv_rc3 * ((1.0 - inv_eps) / denom)
    c_rf = inv_rc * (3.0 / denom)
    return k_rf, c_rf


def _tile_pairs_compiler_params(grid_blocks: int = 0) -> plt.CompilerParams:
    """MK-72: Optimal 32x32 tile-pair / megakernel Triton launch parameters.

    Forces ``num_warps=4, num_stages=1`` across Ada/Hopper/Blackwell so Hopper
    ``sm_90`` never software-pipelines pointer-mode ``fori_loop`` bodies into
    double registers (unless overridden via ``PROLIX_PALLAS_NUM_WARPS/STAGES``).
    """
    env_w = os.environ.get("PROLIX_PALLAS_NUM_WARPS", "").strip()
    env_s = os.environ.get("PROLIX_PALLAS_NUM_STAGES", "").strip()
    if env_w or env_s:
        return resolve_pallas_compiler_params("megakernel", grid_blocks=grid_blocks)
    return plt.CompilerParams(num_warps=4, num_stages=1)


class DedupExclEdges(NamedTuple):
    """Precomputed deduplicated undirected excluded pairs ``(u < v)`` for a topology."""

    full_u: jax.Array
    full_v: jax.Array
    n_full: int
    excl14_u: jax.Array
    excl14_v: jax.Array
    n_14: int
    scale_14_vdw: float
    scale_14_elec: float


class MortonTilePairState:
    """Dynamic GPU-resident Morton 32x32 tile-pair neighbor state for ``EnsemblePlan``."""

    def __init__(  # noqa: PLR0913
        self,
        perm: jax.Array,
        inv_perm: jax.Array,
        q_m: jax.Array,
        sig_m: jax.Array,
        eps_m: jax.Array,
        mask_m: jax.Array,
        pair_ti: jax.Array,
        pair_tj: jax.Array,
        excl_full_bits: jax.Array,
        excl_14_bits: jax.Array,
        n_valid_pairs: jax.Array,
        ref_positions: jax.Array,
        *,
        n_act: int,
        n_act_blocks: int,
        max_pairs: int,
        pair_chunk_mask: jax.Array | None = None,
        sig_half_m: jax.Array | None = None,
        sq_eps_m: jax.Array | None = None,
    ) -> None:
        self.perm = perm
        self.inv_perm = inv_perm
        self.q_m = q_m
        self.sig_m = sig_m
        self.eps_m = eps_m
        self.mask_m = mask_m
        self.pair_ti = pair_ti
        self.pair_tj = pair_tj
        self.excl_full_bits = excl_full_bits
        self.excl_14_bits = excl_14_bits
        self.n_valid_pairs = n_valid_pairs
        self.ref_positions = ref_positions
        self.n_act = n_act
        self.n_act_blocks = n_act_blocks
        self.max_pairs = max_pairs
        self.pair_chunk_mask = pair_chunk_mask
        self.sig_half_m = sig_half_m
        self.sq_eps_m = sq_eps_m


def _morton_tp_flatten(st: MortonTilePairState):
    children = (
        st.perm,
        st.inv_perm,
        st.q_m,
        st.sig_m,
        st.eps_m,
        st.mask_m,
        st.pair_ti,
        st.pair_tj,
        st.excl_full_bits,
        st.excl_14_bits,
        st.n_valid_pairs,
        st.ref_positions,
        st.pair_chunk_mask,
        st.sig_half_m,
        st.sq_eps_m,
    )
    return children, (st.n_act, st.n_act_blocks, st.max_pairs)


def _morton_tp_unflatten(aux, children) -> MortonTilePairState:
    n_act, n_act_blocks, max_pairs = aux
    *core, pair_chunk_mask, sig_half_m, sq_eps_m = children
    return MortonTilePairState(
        *core,
        n_act=n_act,
        n_act_blocks=n_act_blocks,
        max_pairs=max_pairs,
        pair_chunk_mask=pair_chunk_mask,
        sig_half_m=sig_half_m,
        sq_eps_m=sq_eps_m,
    )


jax.tree_util.register_pytree_node(MortonTilePairState, _morton_tp_flatten, _morton_tp_unflatten)


def estimate_max_tile_pairs(
    n_act_blocks: int,
    cutoff: float = 9.0,
    skin: float = 2.0,
    *,
    box_safety: float = 1.0,
    split_coulomb_only_tiles: bool = False,
) -> int:
    """Conservative upper-triangular 32x32 tile-pair capacity per replica.

    ``box_safety`` (default ``1.0`` for NVT, ``DEFAULT_NPT_BOX_SAFETY = 1.15`` for NPT)
    scales estimated density headroom by ``box_safety ** 3`` to guard against isotropic
    or anisotropic box compression between host allocations.
    When ``split_coulomb_only_tiles`` is True, apply a conservative ``1.20×`` multiplier
    on ``est_per_tile`` so water-O tiles with larger spatial AABBs cannot overflow.
    """
    nb = max(1, int(n_act_blocks))
    upper_all = nb * (nb + 1) // 2
    r_eff = max(float(cutoff) + float(skin), 6.0)
    safety = max(1.0, float(box_safety))
    safety_vol = safety * safety * safety
    # ~0.10 atoms/A^3 -> 1 tile ~ 320 A^3 (~6.8 A); sphere of (r_eff + 7.5 A)
    est_per_tile = int(max(96.0 * safety_vol, 0.5 * (4.189 * ((r_eff + 7.5) ** 3) / 320.0) * 2.8 * safety_vol))
    if bool(split_coulomb_only_tiles):
        est_per_tile = math.ceil(1.20 * float(est_per_tile))
    cap = max(math.ceil(2048 * safety_vol), nb * est_per_tile)
    cap = ((min(upper_all, cap) + 63) // 64) * 64
    return max(64, cap)


def precompute_dedup_excl_edges(
    excl_indices: np.ndarray | jax.Array | None,
    excl_scales_vdw: np.ndarray | jax.Array | None,
    excl_scales_elec: np.ndarray | jax.Array | None,
    n_act: int,
    *,
    default_14_vdw: float = 0.5,
    default_14_elec: float = 1.0 / 1.2,
) -> DedupExclEdges:
    """Extract deduplicated undirected ``u < v`` full & 1-4 excluded edges on host."""
    if excl_indices is None:
        z = jnp.zeros((1,), dtype=jnp.int32)
        return DedupExclEdges(z, z, 0, z, z, 0, float(default_14_vdw), float(default_14_elec))

    idx_np = np.asarray(excl_indices, dtype=np.int32)
    if idx_np.ndim == 3:
        idx_np = idx_np[0]
    n_rows = min(int(n_act), idx_np.shape[0])
    idx_np = idx_np[:n_rows]
    vdw_np = (
        np.asarray(excl_scales_vdw[0] if np.ndim(excl_scales_vdw) == 3 else excl_scales_vdw, dtype=np.float32)[:n_rows]
        if excl_scales_vdw is not None
        else np.zeros_like(idx_np, dtype=np.float32)
    )
    elec_np = (
        np.asarray(excl_scales_elec[0] if np.ndim(excl_scales_elec) == 3 else excl_scales_elec, dtype=np.float32)[:n_rows]
        if excl_scales_elec is not None
        else np.zeros_like(idx_np, dtype=np.float32)
    )

    rows = np.broadcast_to(np.arange(n_rows, dtype=np.int32)[:, None], idx_np.shape)
    valid = (idx_np >= 0) & (idx_np < n_act) & (idx_np != rows)
    u_raw = rows[valid]
    v_raw = idx_np[valid]
    sv_raw = vdw_np[valid]
    se_raw = elec_np[valid]
    keep_ut = u_raw < v_raw
    # Also catch asymmetric entries where only (u > v) was populated
    u_min = np.minimum(u_raw, v_raw)
    v_max = np.maximum(u_raw, v_raw)
    is_non_unit = (sv_raw < 1.0 - 1e-6) | (se_raw < 1.0 - 1e-6)
    u_min = u_min[is_non_unit]
    v_max = v_max[is_non_unit]
    sv_sub = sv_raw[is_non_unit]
    se_sub = se_raw[is_non_unit]
    del keep_ut

    if u_min.size == 0:
        z = jnp.zeros((1,), dtype=jnp.int32)
        return DedupExclEdges(z, z, 0, z, z, 0, float(default_14_vdw), float(default_14_elec))

    keys = u_min.astype(np.int64) * np.int64(max(n_act, 1)) + v_max.astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    u_u = u_min[uniq_idx]
    v_u = v_max[uniq_idx]
    sv_u = sv_sub[uniq_idx]
    se_u = se_sub[uniq_idx]

    is_full = (sv_u <= 1e-6) & (se_u <= 1e-6)
    is_14 = ~is_full
    s14_vdw = float(np.median(sv_u[is_14])) if np.any(is_14) else float(default_14_vdw)
    s14_elec = float(np.median(se_u[is_14])) if np.any(is_14) else float(default_14_elec)

    fu = jnp.asarray(u_u[is_full] if np.any(is_full) else np.zeros((1,), dtype=np.int32), dtype=jnp.int32)
    fv = jnp.asarray(v_u[is_full] if np.any(is_full) else np.zeros((1,), dtype=np.int32), dtype=jnp.int32)
    u14 = jnp.asarray(u_u[is_14] if np.any(is_14) else np.zeros((1,), dtype=np.int32), dtype=jnp.int32)
    v14 = jnp.asarray(v_u[is_14] if np.any(is_14) else np.zeros((1,), dtype=np.int32), dtype=jnp.int32)
    return DedupExclEdges(fu, fv, int(np.sum(is_full)), u14, v14, int(np.sum(is_14)), s14_vdw, s14_elec)


def _spread_bits_10(v: jax.Array) -> jax.Array:
    x = v & jnp.int32(0x3FF)
    x = (x | (x << 16)) & jnp.int32(0x030000FF)
    x = (x | (x << 8)) & jnp.int32(0x0300F00F)
    x = (x | (x << 4)) & jnp.int32(0x030C30C3)
    x = (x | (x << 2)) & jnp.int32(0x09249249)
    return x


def _infer_is_triclinic_tp(
    box: jax.Array,
    B: int,
    is_triclinic: bool = False,
) -> bool:
    """Resolve ``is_triclinic`` while preserving ``B == 3`` ``(3, 3)`` orthorhombic disambiguation."""
    if is_triclinic:
        return True
    box_arr = jnp.asarray(box)
    if box_arr.ndim >= 1 and int(box_arr.shape[-1]) == 9:
        return True
    if box_arr.ndim == 3 and box_arr.shape[-2:] == (3, 3):
        return True
    return bool(box_arr.ndim == 2 and box_arr.shape == (3, 3) and int(B) != 3)


def _normalize_tp_box_batch(
    box: jax.Array,
    B: int,
    dtype: jax.typing.DTypeLike = jnp.float32,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Normalize box to ``(B, 3)`` (orthorhombic) or ``(B, 3, 3)`` lower-triangular (triclinic)."""
    box_arr = jnp.asarray(box, dtype=dtype)
    if is_triclinic:
        if box_arr.ndim == 3 and box_arr.shape[-2:] == (3, 3):
            mat_b = jnp.broadcast_to(box_arr, (B, 3, 3))
        elif box_arr.ndim == 2 and box_arr.shape == (3, 3):
            mat_b = jnp.broadcast_to(box_arr[None, :, :], (B, 3, 3))
        elif box_arr.ndim == 2 and box_arr.shape[-1] == 9:
            mat_b = jnp.broadcast_to(
                box_arr[:, :9].reshape(box_arr.shape[0], 3, 3), (B, 3, 3)
            )
        elif box_arr.ndim == 1 and box_arr.shape[0] == 9:
            mat_b = jnp.broadcast_to(box_arr.reshape(1, 3, 3), (B, 3, 3))
        elif box_arr.ndim == 2:
            d_b = jnp.broadcast_to(box_arr[:, :3], (B, 3))
            mat_b = jax.vmap(jnp.diag)(d_b)
        else:
            mat_b = jnp.broadcast_to(jnp.diag(box_arr[:3])[None, :, :], (B, 3, 3))
        # Ensure strictly lower-triangular positive diagonal for safe inversion
        z = jnp.zeros((B,), dtype=dtype)
        ax = jnp.where(mat_b[:, 0, 0] > 1e-4, mat_b[:, 0, 0], jnp.ones_like(z))
        by = jnp.where(mat_b[:, 1, 1] > 1e-4, mat_b[:, 1, 1], jnp.ones_like(z))
        cz = jnp.where(mat_b[:, 2, 2] > 1e-4, mat_b[:, 2, 2], jnp.ones_like(z))
        row0 = jnp.stack([ax, z, z], axis=-1)
        row1 = jnp.stack([mat_b[:, 1, 0], by, z], axis=-1)
        row2 = jnp.stack([mat_b[:, 2, 0], mat_b[:, 2, 1], cz], axis=-1)
        return jnp.stack([row0, row1, row2], axis=-2)

    if box_arr.ndim == 1:
        box_b = jnp.broadcast_to(box_arr[:3][None, :], (B, 3))
    elif box_arr.ndim == 2 and box_arr.shape == (3, 3):
        if B == 3:
            is_diag = (
                (box_arr[0, 1] == 0)
                & (box_arr[0, 2] == 0)
                & (box_arr[1, 0] == 0)
                & (box_arr[1, 2] == 0)
                & (box_arr[2, 0] == 0)
                & (box_arr[2, 1] == 0)
            )
            diag_b = jnp.broadcast_to(jnp.diag(box_arr)[None, :], (B, 3))
            box_b = jnp.where(is_diag, diag_b, box_arr[:, :3])
        else:
            box_b = jnp.broadcast_to(jnp.diag(box_arr)[None, :], (B, 3))
    elif box_arr.ndim == 3:
        box_b = jax.vmap(jnp.diag)(box_arr)
    else:
        box_b = jnp.broadcast_to(box_arr[:, :3], (B, 3))
    return jnp.where(box_b > 1e-4, box_b, jnp.ones_like(box_b))


def _wrap_triclinic_batch(pts: jax.Array, box_mat_b: jax.Array) -> jax.Array:
    """Wrap ``(B, ..., 3)`` Cartesian coordinates into lower-triangular cell ``(B, 3, 3)``."""
    b_inv = jax.vmap(invert_box_lower_triangular)(box_mat_b)
    lead_shape = pts.shape
    B = lead_shape[0]
    flat = pts.reshape(B, -1, 3)
    s = jnp.matmul(flat, b_inv, precision=jax.lax.Precision.HIGHEST)
    s_w = s - jnp.floor(s)
    wrapped = jnp.matmul(s_w, box_mat_b, precision=jax.lax.Precision.HIGHEST)
    return wrapped.reshape(lead_shape)


def _seq_mic_triclinic_batch(dr: jax.Array, box_mat_b: jax.Array) -> jax.Array:
    """Apply OpenMM sequential ``z -> y -> x`` minimum-image reduction to ``(B, ..., 3)``."""
    b_expand = (dr.shape[0],) + (1,) * (dr.ndim - 2)
    ax = box_mat_b[:, 0, 0].reshape(b_expand)
    bx = box_mat_b[:, 1, 0].reshape(b_expand)
    by = box_mat_b[:, 1, 1].reshape(b_expand)
    cx = box_mat_b[:, 2, 0].reshape(b_expand)
    cy = box_mat_b[:, 2, 1].reshape(b_expand)
    cz = box_mat_b[:, 2, 2].reshape(b_expand)
    sz = jnp.floor(dr[..., 2] / cz + 0.5)
    dx1 = dr[..., 0] - sz * cx
    dy1 = dr[..., 1] - sz * cy
    dz = dr[..., 2] - sz * cz
    sy = jnp.floor(dy1 / by + 0.5)
    dx2 = dx1 - sy * bx
    dy = dy1 - sy * by
    sx = jnp.floor(dx2 / ax + 0.5)
    dx = dx2 - sx * ax
    return jnp.stack([dx, dy, dz], axis=-1)


def _min_triclinic_aabb_gap_sq(
    d0x: jax.Array,
    d0y: jax.Array,
    d0z: jax.Array,
    hxs: jax.Array,
    hys: jax.Array,
    hzs: jax.Array,
    ax: jax.Array,
    bx: jax.Array,
    by: jax.Array,
    cx: jax.Array,
    cy: jax.Array,
    cz: jax.Array,
    inv_ax: jax.Array,
    inv_by: jax.Array,
    inv_cz: jax.Array,
) -> jax.Array:
    """Exact minimum squared AABB gap across periodic triclinic images (9 cascading z/y shifts)."""
    dtype = d0x.dtype
    zf = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    qz0 = zero_sub = jnp.asarray(0.0, dtype=dtype) - jnp.floor(d0z * inv_cz + half)
    del zero_sub
    min_d2 = jnp.full(d0x.shape, 1.0e30, dtype=dtype)
    for dnz_f in (-1.0, 0.0, 1.0):
        kz = qz0 + jnp.asarray(dnz_f, dtype=dtype)
        dz = d0z + kz * cz
        gz = jnp.maximum(zf, jnp.abs(dz) - hzs)
        gz2 = gz * gz
        y1 = d0y + kz * cy
        qy0 = jnp.asarray(0.0, dtype=dtype) - jnp.floor(y1 * inv_by + half)
        for dny_f in (-1.0, 0.0, 1.0):
            ky = qy0 + jnp.asarray(dny_f, dtype=dtype)
            dy = y1 + ky * by
            gy = jnp.maximum(zf, jnp.abs(dy) - hys)
            x1 = d0x + kz * cx + ky * bx
            dx = x1 - ax * jnp.floor(x1 * inv_ax + half)
            gx = jnp.maximum(zf, jnp.abs(dx) - hxs)
            min_d2 = jnp.minimum(min_d2, gx * gx + gy * gy + gz2)
    return min_d2


def _quantize_coords_10bit(
    pos: jax.Array,
    box: jax.Array | None,
    mask_bool: jax.Array,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Wrap ``(B, N_pad, 3)`` coordinates and quantize to 10-bit integers in ``[0, 1023]``."""
    B = int(pos.shape[0])
    if box is None:
        p_min = jnp.min(
            jnp.where(mask_bool[..., None], pos, jnp.asarray(1.0e9, dtype=pos.dtype)),
            axis=1,
            keepdims=True,
        )
        p_max = jnp.max(
            jnp.where(mask_bool[..., None], pos, jnp.asarray(-1.0e9, dtype=pos.dtype)),
            axis=1,
            keepdims=True,
        )
        span = jnp.maximum(p_max - p_min, jnp.asarray(1.0, dtype=pos.dtype))
        scaled = jnp.floor(((pos - p_min) / span) * 1024.0).astype(jnp.int32)
        return jnp.clip(scaled, 0, 1023)
    eff_tri = _infer_is_triclinic_tp(box, B, is_triclinic)
    if eff_tri:
        mat_b = _normalize_tp_box_batch(box, B, pos.dtype, is_triclinic=True)
        b_inv = jax.vmap(invert_box_lower_triangular)(mat_b)
        s = jnp.matmul(pos, b_inv, precision=jax.lax.Precision.HIGHEST)
        s_w = s - jnp.floor(s)
        scaled = jnp.floor(s_w * 1024.0).astype(jnp.int32)
    else:
        safe_box = _normalize_tp_box_batch(box, B, pos.dtype, is_triclinic=False)
        pos_w = jnp.mod(pos, safe_box[:, None, :])
        scaled = jnp.floor((pos_w / safe_box[:, None, :]) * 1024.0).astype(jnp.int32)
    return jnp.clip(scaled, 0, 1023)


def _morton3d_encode_jax(
    pos: jax.Array,
    box: jax.Array,
    mask_bool: jax.Array,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Compute 30-bit 3D Z-order keys for ``(B, N_pad, 3)``; inactive atoms get ``0x7FFFFFFF``."""
    q = _quantize_coords_10bit(pos, box, mask_bool, is_triclinic=is_triclinic)
    code = _spread_bits_10(q[..., 0]) | (_spread_bits_10(q[..., 1]) << 1) | (_spread_bits_10(q[..., 2]) << 2)
    return jnp.where(mask_bool, code, jnp.int32(0x7FFFFFFF))


def _hilbert3d_encode_jax(
    px_u: jax.Array,
    py_u: jax.Array,
    pz_u: jax.Array,
    *,
    bits: int = 10,
) -> jax.Array:
    """Compute iterative 3D Hilbert index (30-bit for ``bits=10``) over ``[0, 2^bits)^3``.

    Pure JAX bitwise primitives (Skilling's transpose-undo + Gray-to-binary) with zero
    dynamic branches and full StableHLO portability.
    """
    if not (1 <= bits <= 10):
        raise ValueError(f"bits must be in [1, 10], got {bits}")
    bit_mask = jnp.int32((1 << bits) - 1)
    x0 = jnp.asarray(px_u, dtype=jnp.int32) & bit_mask
    x1 = jnp.asarray(py_u, dtype=jnp.int32) & bit_mask
    x2 = jnp.asarray(pz_u, dtype=jnp.int32) & bit_mask

    for s in range(bits - 1, 0, -1):
        q_bit = jnp.int32(1 << s)
        p_mask = jnp.int32(q_bit - 1)
        x0 = jnp.where((x0 & q_bit) != 0, x0 ^ p_mask, x0)

        t1 = (x0 ^ x1) & p_mask
        b1 = (x1 & q_bit) != 0
        x0 = jnp.where(b1, x0 ^ p_mask, x0 ^ t1)
        x1 = jnp.where(b1, x1, x1 ^ t1)

        t2 = (x0 ^ x2) & p_mask
        b2 = (x2 & q_bit) != 0
        x0 = jnp.where(b2, x0 ^ p_mask, x0 ^ t2)
        x2 = jnp.where(b2, x2, x2 ^ t2)

    x1 = x1 ^ x0
    x2 = x2 ^ x1
    t = jnp.zeros_like(x0)
    for s in range(bits - 1, 0, -1):
        q_bit = jnp.int32(1 << s)
        t = jnp.where((x2 & q_bit) != 0, t ^ jnp.int32(q_bit - 1), t)
    x0 = x0 ^ t
    x1 = x1 ^ t
    x2 = x2 ^ t
    return (_spread_bits_10(x0) << 2) | (_spread_bits_10(x1) << 1) | _spread_bits_10(x2)


def _serpentine_grid2d_encode_jax(
    x_f: jax.Array,
    y_f: jax.Array,
    z_f: jax.Array,
    lx: float | jax.Array,
    ly: float | jax.Array,
    lz: float | jax.Array,
    target_w: float = 5.8,
) -> jax.Array:
    """Compute continuous serpentine 2D ``X×Y + Z`` keys packed as ``(col_id << 19) | z_q19``.

    Uses near-cubic grid columns ``nx = max(1, round(lx / target_w))``,
    ``ny = max(1, round(ly / target_w))`` clamped so ``nx * ny <= 2048`` (11-bit
    ``col_id``), serpentine ``X`` ordering across rows ``iy``, and alternating ``Z``
    direction on odd ``(ix + iy)`` columns (19-bit quantized ``z_q19``). The packed
    key occupies 30 bits so bit 30 remains free for the Coulomb-only bucket.
    """
    tw_f = max(float(target_w), 1e-4)
    if (
        not isinstance(lx, jax.core.Tracer)
        and not isinstance(ly, jax.core.Tracer)
        and np.ndim(lx) == 0
        and np.ndim(ly) == 0
    ):
        nx_i = max(1, round(max(float(lx), 1e-4) / tw_f))
        ny_i = max(1, round(max(float(ly), 1e-4) / tw_f))
        if nx_i * ny_i > 2048:
            scale = math.sqrt(2048.0 / float(nx_i * ny_i))
            nx_i = max(1, min(2048, math.floor(nx_i * scale)))
            ny_i = max(1, min(2048 // nx_i, math.floor(ny_i * scale)))
        nx = jnp.int32(nx_i)
        ny = jnp.int32(ny_i)
    else:
        lx_a = jnp.maximum(jnp.asarray(lx, dtype=jnp.float32), jnp.float32(1e-4))
        ly_a = jnp.maximum(jnp.asarray(ly, dtype=jnp.float32), jnp.float32(1e-4))
        nx = jnp.maximum(jnp.int32(1), jnp.round(lx_a / jnp.float32(tw_f)).astype(jnp.int32))
        ny = jnp.maximum(jnp.int32(1), jnp.round(ly_a / jnp.float32(tw_f)).astype(jnp.int32))
        prod = nx * ny
        over = prod > jnp.int32(2048)
        scale = jnp.sqrt(jnp.float32(2048.0) / jnp.maximum(prod, jnp.int32(1)).astype(jnp.float32))
        nx = jnp.where(
            over,
            jnp.maximum(jnp.int32(1), jnp.floor(nx.astype(jnp.float32) * scale).astype(jnp.int32)),
            nx,
        )
        ny = jnp.where(over, jnp.maximum(jnp.int32(1), jnp.int32(2048) // nx), ny)

    lx_f = jnp.maximum(jnp.asarray(lx, dtype=jnp.float32), jnp.float32(1e-4))
    ly_f = jnp.maximum(jnp.asarray(ly, dtype=jnp.float32), jnp.float32(1e-4))
    lz_f = jnp.maximum(jnp.asarray(lz, dtype=jnp.float32), jnp.float32(1e-4))
    xw = jnp.mod(jnp.asarray(x_f, dtype=jnp.float32), lx_f)
    yw = jnp.mod(jnp.asarray(y_f, dtype=jnp.float32), ly_f)
    zw = jnp.mod(jnp.asarray(z_f, dtype=jnp.float32), lz_f)

    ix = jnp.clip(jnp.floor((xw / lx_f) * nx.astype(jnp.float32)).astype(jnp.int32), jnp.int32(0), nx - jnp.int32(1))
    iy = jnp.clip(jnp.floor((yw / ly_f) * ny.astype(jnp.float32)).astype(jnp.int32), jnp.int32(0), ny - jnp.int32(1))
    ix_serp = jnp.where((iy & jnp.int32(1)) != 0, (nx - jnp.int32(1)) - ix, ix)
    col_id = iy * nx + ix_serp
    z_q = jnp.clip(
        jnp.floor((zw / lz_f) * jnp.float32(524288.0)).astype(jnp.int32),
        jnp.int32(0),
        jnp.int32(524287),
    )
    z_q19 = jnp.where(((ix + iy) & jnp.int32(1)) != 0, jnp.int32(524287) - z_q, z_q)
    return (col_id << jnp.int32(19)) | z_q19


_VALID_SPATIAL_ORDERS: tuple[str, ...] = ("auto", "serpentine_grid2d", "hilbert3d", "morton3d")


def _resolve_spatial_order(spatial_order: str = "auto") -> str:
    """Resolve internal ``spatial_order`` with ``PROLIX_TILE_SORT_ORDER`` env override."""
    env_order = os.environ.get("PROLIX_TILE_SORT_ORDER", "").strip().lower()
    eff_order = env_order if (spatial_order == "auto" and env_order) else str(spatial_order).strip().lower()
    if eff_order not in _VALID_SPATIAL_ORDERS:
        raise ValueError(
            f"Unsupported spatial_order={eff_order!r}; expected one of {_VALID_SPATIAL_ORDERS}"
        )
    return eff_order


def _pack_spatial_sort_keys(
    code: jax.Array,
    mask_bool: jax.Array,
    *,
    eps_mask: jax.Array | None = None,
    split_coulomb_only: bool = False,
) -> jax.Array:
    """Mask spatial codes to 30 bits and optionally set bit 30 for Coulomb-only atoms."""
    base_code = code & jnp.int32(0x3FFFFFFF)
    if bool(split_coulomb_only) and eps_mask is not None:
        is_coul_only = mask_bool & (jnp.asarray(eps_mask, dtype=jnp.float32) <= jnp.float32(0.0))
        bucketed_code = base_code | jnp.where(is_coul_only, jnp.int32(0x40000000), jnp.int32(0))
    else:
        bucketed_code = base_code
    return jnp.where(mask_bool, bucketed_code, jnp.int32(0x7FFFFFFF))


def _compute_spatial_sort_keys(
    pos: jax.Array,
    box: jax.Array | None,
    mask_bool: jax.Array,
    *,
    is_triclinic: bool = False,
    spatial_order: str = "auto",
    eps_mask: jax.Array | None = None,
    split_coulomb_only: bool = False,
) -> jax.Array:
    """Compute 32-bit spatial sort keys for ``(B, N_pad, 3)``; inactive atoms get ``0x7FFFFFFF``."""
    eff_order = _resolve_spatial_order(spatial_order)
    if eff_order == "morton3d":
        q = _quantize_coords_10bit(pos, box, mask_bool, is_triclinic=is_triclinic)
        code = _spread_bits_10(q[..., 0]) | (_spread_bits_10(q[..., 1]) << 1) | (_spread_bits_10(q[..., 2]) << 2)
        return _pack_spatial_sort_keys(
            code, mask_bool, eps_mask=eps_mask, split_coulomb_only=split_coulomb_only
        )

    B = int(pos.shape[0])
    if box is None:
        if eff_order in ("auto", "hilbert3d"):
            q = _quantize_coords_10bit(pos, None, mask_bool, is_triclinic=False)
            code = _hilbert3d_encode_jax(q[..., 0], q[..., 1], q[..., 2])
        else:
            p_min = jnp.min(
                jnp.where(mask_bool[..., None], pos, jnp.asarray(1.0e9, dtype=pos.dtype)),
                axis=1,
                keepdims=True,
            )
            p_max = jnp.max(
                jnp.where(mask_bool[..., None], pos, jnp.asarray(-1.0e9, dtype=pos.dtype)),
                axis=1,
                keepdims=True,
            )
            span = jnp.maximum(p_max - p_min, jnp.asarray(1.0, dtype=pos.dtype))
            rel = pos - p_min
            code = _serpentine_grid2d_encode_jax(
                rel[..., 0], rel[..., 1], rel[..., 2], span[..., 0], span[..., 1], span[..., 2]
            )
        return _pack_spatial_sort_keys(
            code, mask_bool, eps_mask=eps_mask, split_coulomb_only=split_coulomb_only
        )

    eff_tri = _infer_is_triclinic_tp(box, B, is_triclinic)
    if eff_tri:
        if eff_order in ("auto", "hilbert3d"):
            q = _quantize_coords_10bit(pos, box, mask_bool, is_triclinic=True)
            code = _hilbert3d_encode_jax(q[..., 0], q[..., 1], q[..., 2])
        else:
            mat_b = _normalize_tp_box_batch(box, B, pos.dtype, is_triclinic=True)
            b_inv = jax.vmap(invert_box_lower_triangular)(mat_b)
            s = jnp.matmul(pos, b_inv, precision=jax.lax.Precision.HIGHEST)
            s_w = s - jnp.floor(s)
            ax = mat_b[:, 0:1, 0]
            by = mat_b[:, 1:2, 1]
            cz = mat_b[:, 2:3, 2]
            code = _serpentine_grid2d_encode_jax(
                s_w[..., 0] * ax, s_w[..., 1] * by, s_w[..., 2] * cz, ax, by, cz
            )
        return _pack_spatial_sort_keys(
            code, mask_bool, eps_mask=eps_mask, split_coulomb_only=split_coulomb_only
        )

    safe_box = _normalize_tp_box_batch(box, B, pos.dtype, is_triclinic=False)

    def _run_hilbert() -> jax.Array:
        q = _quantize_coords_10bit(pos, safe_box, mask_bool, is_triclinic=False)
        return _hilbert3d_encode_jax(q[..., 0], q[..., 1], q[..., 2])

    def _run_serpentine() -> jax.Array:
        if not isinstance(safe_box, jax.core.Tracer):
            sb_np = np.asarray(safe_box)
            if np.allclose(sb_np, sb_np[0:1]):
                return _serpentine_grid2d_encode_jax(
                    pos[..., 0],
                    pos[..., 1],
                    pos[..., 2],
                    float(sb_np[0, 0]),
                    float(sb_np[0, 1]),
                    float(sb_np[0, 2]),
                )
        return _serpentine_grid2d_encode_jax(
            pos[..., 0],
            pos[..., 1],
            pos[..., 2],
            safe_box[:, 0:1],
            safe_box[:, 1:2],
            safe_box[:, 2:3],
        )

    if eff_order == "hilbert3d":
        code = _run_hilbert()
    elif eff_order == "serpentine_grid2d":
        code = _run_serpentine()
    elif not isinstance(safe_box, jax.core.Tracer):
        sb_np = np.asarray(safe_box)
        use_serp_all = bool(np.all((sb_np[:, 0] >= 12.0) & (sb_np[:, 1] >= 12.0)))
        use_hilb_all = bool(np.all((sb_np[:, 0] < 12.0) | (sb_np[:, 1] < 12.0)))
        if use_serp_all:
            code = _run_serpentine()
        elif use_hilb_all:
            code = _run_hilbert()
        else:
            use_serp_b = (safe_box[:, 0] >= 12.0) & (safe_box[:, 1] >= 12.0)
            code = jnp.where(use_serp_b[:, None], _run_serpentine(), _run_hilbert())
    else:
        use_serp_b = (safe_box[:, 0] >= 12.0) & (safe_box[:, 1] >= 12.0)
        code = jnp.where(use_serp_b[:, None], _run_serpentine(), _run_hilbert())
    return _pack_spatial_sort_keys(
        code, mask_bool, eps_mask=eps_mask, split_coulomb_only=split_coulomb_only
    )


def _compute_tile_aabbs(
    pos_m: jax.Array,
    mask_m: jax.Array,
    safe_box: jax.Array,
    n_act_blocks: int,
    *,
    is_triclinic: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute 32-atom tile AABBs plus 4 octant-jump-split sub-AABBs per tile.

    Partitions each 32-atom Morton tile at its 3 largest consecutive MIC spatial jumps
    (falling back to balanced 8-atom quarters ``[0..7], [8..15], [16..23], [24..31]``
    when smooth) so Z-order octant jumps never bloat sub-tile bounding boxes with empty
    interior volume while preserving exact triangle-inequality soundness (zero missed pairs).
    """
    B = pos_m.shape[0]
    eff_tri = _infer_is_triclinic_tp(safe_box, B, is_triclinic)
    pos_raw_t = pos_m.reshape(B, n_act_blocks, _NB_BLOCK_N, 3)
    if eff_tri:
        mat_b = _normalize_tp_box_batch(safe_box, B, pos_m.dtype, is_triclinic=True)
        pos_t = _wrap_triclinic_batch(pos_raw_t, mat_b)
    else:
        mat_b = safe_box
        box_b = safe_box[:, None, None, :]
        pos_t = jnp.mod(pos_raw_t, box_b)
    msk_t = mask_m.reshape(B, n_act_blocks, _NB_BLOCK_N) > 0
    lane = jnp.arange(_NB_BLOCK_N, dtype=jnp.int32)[None, None, :]
    first_lane = jnp.min(jnp.where(msk_t, lane, _NB_BLOCK_N), axis=2, keepdims=True)
    is_first = lane == jnp.minimum(first_lane, _NB_BLOCK_N - 1)
    ref_p = jnp.sum(jnp.where(is_first[..., None], pos_t, 0.0), axis=2, keepdims=True)
    dr = pos_t - ref_p
    if eff_tri:
        unwrapped = ref_p + _seq_mic_triclinic_batch(dr, mat_b)
    else:
        box_b = safe_box[:, None, None, :]
        unwrapped = ref_p + (dr - box_b * jnp.round(dr / box_b))
    pts = jnp.where(msk_t[..., None], unwrapped, ref_p)
    lo = jnp.min(pts, axis=2)
    hi = jnp.max(pts, axis=2)
    if eff_tri:
        center = _wrap_triclinic_batch(0.5 * (lo + hi), mat_b)
    else:
        center = jnp.mod(0.5 * (lo + hi), safe_box[:, None, :])
    half_ext = 0.5 * (hi - lo)
    has_tile = jnp.any(msk_t, axis=2).astype(jnp.int32)

    # Identify top-3 spatial jump transitions inside each 32-atom Morton tile (or {7, 15, 23})
    both_act = msk_t[:, :, 1:] & msk_t[:, :, :-1]
    dp = pos_t[:, :, 1:, :] - pos_t[:, :, :-1, :]
    if eff_tri:
        dp_mic = _seq_mic_triclinic_batch(dp, mat_b)
    else:
        box_b = safe_box[:, None, None, :]
        dp_mic = dp - box_b * jnp.round(dp / box_b)
    step_d2 = jnp.where(both_act, jnp.sum(dp_mic * dp_mic, axis=-1), -1.0)
    s_idx = jnp.arange(_NB_BLOCK_N - 1, dtype=jnp.int32)[None, None, :]
    q_bonus = jnp.where((s_idx == 7) | (s_idx == 15) | (s_idx == 23), 9.0, 0.0)
    score0 = step_d2 + q_bonus + s_idx.astype(jnp.float32) * 1e-4
    p0 = jnp.argmax(score0, axis=-1, keepdims=True)
    score1 = jnp.where(s_idx == p0, -1e9, score0)
    p1 = jnp.argmax(score1, axis=-1, keepdims=True)
    score2 = jnp.where((s_idx == p0) | (s_idx == p1), -1e9, score1)
    p2 = jnp.argmax(score2, axis=-1, keepdims=True)
    seg_id = (lane > p0).astype(jnp.int32) + (lane > p1).astype(jnp.int32) + (lane > p2).astype(jnp.int32)

    s_vec = jnp.arange(_SUB_TILES, dtype=jnp.int32)[None, None, :, None]
    in_seg = msk_t[:, :, None, :] & (seg_id[:, :, None, :] == s_vec)
    lane4 = jnp.arange(_NB_BLOCK_N, dtype=jnp.int32)[None, None, None, :]
    first_s = jnp.min(jnp.where(in_seg, lane4, _NB_BLOCK_N), axis=3, keepdims=True)
    is_first_s = lane4 == jnp.minimum(first_s, _NB_BLOCK_N - 1)
    pos_t4 = pos_t[:, :, None, :, :]
    ref_s = jnp.sum(jnp.where(is_first_s[..., None], pos_t4, 0.0), axis=3, keepdims=True)
    dr_s = pos_t4 - ref_s
    if eff_tri:
        unwrap_s = ref_s + _seq_mic_triclinic_batch(dr_s, mat_b)
    else:
        box5 = safe_box[:, None, None, None, :]
        unwrap_s = ref_s + (dr_s - box5 * jnp.round(dr_s / box5))
    pts_s = jnp.where(in_seg[..., None], unwrap_s, ref_s)
    lo_s = jnp.min(pts_s, axis=3)
    hi_s = jnp.max(pts_s, axis=3)
    if eff_tri:
        sub_center = _wrap_triclinic_batch(0.5 * (lo_s + hi_s), mat_b)
    else:
        sub_center = jnp.mod(0.5 * (lo_s + hi_s), safe_box[:, None, None, :])
    sub_half_ext = 0.5 * (hi_s - lo_s)
    sub_has = jnp.any(in_seg, axis=3).astype(jnp.int32)
    return center, half_ext, has_tile, sub_center, sub_half_ext, sub_has


def _compute_fixed_quarter_aabbs(
    pos_m: jax.Array,
    mask_m: jax.Array,
    safe_box: jax.Array,
    n_act_blocks: int,
    *,
    is_triclinic: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute fixed 8-atom quarter AABBs ``[0..7], [8..15], [16..23], [24..31]`` per tile."""
    B = pos_m.shape[0]
    eff_tri = _infer_is_triclinic_tp(safe_box, B, is_triclinic)
    pos_raw_q = pos_m.reshape(B, n_act_blocks, _SUB_TILES, _NB_CHUNK_J, 3)
    if eff_tri:
        mat_b = _normalize_tp_box_batch(safe_box, B, pos_m.dtype, is_triclinic=True)
        pos_q = _wrap_triclinic_batch(pos_raw_q, mat_b)
    else:
        mat_b = safe_box
        box_b = safe_box[:, None, None, None, :]
        pos_q = jnp.mod(pos_raw_q, box_b)
    msk_q = mask_m.reshape(B, n_act_blocks, _SUB_TILES, _NB_CHUNK_J) > 0
    lane8 = jnp.arange(_NB_CHUNK_J, dtype=jnp.int32)[None, None, None, :]
    first_lane = jnp.min(jnp.where(msk_q, lane8, _NB_CHUNK_J), axis=3, keepdims=True)
    is_first = lane8 == jnp.minimum(first_lane, _NB_CHUNK_J - 1)
    ref_p = jnp.sum(jnp.where(is_first[..., None], pos_q, 0.0), axis=3, keepdims=True)
    dr = pos_q - ref_p
    if eff_tri:
        unwrapped = ref_p + _seq_mic_triclinic_batch(dr, mat_b)
    else:
        box_b = safe_box[:, None, None, None, :]
        unwrapped = ref_p + (dr - box_b * jnp.round(dr / box_b))
    pts = jnp.where(msk_q[..., None], unwrapped, ref_p)
    lo = jnp.min(pts, axis=3)
    hi = jnp.max(pts, axis=3)
    if eff_tri:
        q_center = _wrap_triclinic_batch(0.5 * (lo + hi), mat_b)
    else:
        q_center = jnp.mod(0.5 * (lo + hi), safe_box[:, None, None, :])
    q_half_ext = 0.5 * (hi - lo)
    q_has = jnp.any(msk_q, axis=3).astype(jnp.int32)
    return q_center, q_half_ext, q_has


def _stamp_excl_bitmasks_jax(
    nb: int,
    max_pairs: int,
    inv_perm: jax.Array,
    pair_ti: jax.Array,
    pair_tj: jax.Array,
    n_valid: jax.Array,
    dedup_excl: DedupExclEdges,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX exclusion bitmask stamper for ``interpret=True`` and export fallback."""

    def _one(ti, tj, n_val, inv_b):
        p_idx = jnp.arange(max_pairs, dtype=jnp.int32)
        keep = (p_idx < n_val) & (ti >= 0) & (tj >= 0)
        pair_lookup = jnp.full((nb * nb,), -1, dtype=jnp.int32)
        safe_flat = jnp.where(keep, ti * jnp.int32(nb) + tj, jnp.int32(0)).astype(jnp.int32)
        pair_lookup = pair_lookup.at[safe_flat].set(jnp.where(keep, p_idx, jnp.int32(-1)))
        ti0 = jnp.maximum(ti[0], jnp.int32(0))
        tj0 = jnp.maximum(tj[0], jnp.int32(0))
        pair_lookup = jnp.where(
            (jnp.arange(nb * nb, dtype=jnp.int32) == (ti0 * jnp.int32(nb) + tj0)) & (n_val > 0),
            jnp.int32(0),
            pair_lookup,
        )

        def _stamp(u_arr, v_arr, count):
            bits = jnp.zeros((max_pairs, _NB_BLOCK_N), dtype=jnp.int32)
            if count <= 0:
                return bits
            mu = inv_b[u_arr]
            mv = inv_b[v_arr]
            m_lo = jnp.minimum(mu, mv)
            m_hi = jnp.maximum(mu, mv)
            eti = m_lo >> 5
            eli = m_lo & 31
            etj = m_hi >> 5
            elj = m_hi & 31
            p_slot = pair_lookup[eti * nb + etj]
            ok = p_slot >= 0
            sp = jnp.where(ok, p_slot, 0)
            b_val = jnp.where(ok, jnp.int32(1) << elj, jnp.int32(0))
            return bits.at[sp, eli].add(b_val)

        ef = _stamp(dedup_excl.full_u, dedup_excl.full_v, dedup_excl.n_full)
        e14 = _stamp(dedup_excl.excl14_u, dedup_excl.excl14_v, dedup_excl.n_14)
        return ef, e14

    return jax.vmap(_one)(pair_ti, pair_tj, n_valid, inv_perm)


def _tile_has_lj_from_eps(
    eps_m: jax.Array,
    mask_m: jax.Array,
    n_act_blocks: int,
) -> jax.Array:
    """Per-tile LJ flag: True iff any active lane has ``epsilon > 0``."""
    B = int(eps_m.shape[0])
    eps_t = eps_m.reshape(B, n_act_blocks, _NB_BLOCK_N)
    msk_t = mask_m.reshape(B, n_act_blocks, _NB_BLOCK_N)
    return jnp.any(
        (eps_t > jnp.float32(0.0)) & (msk_t > 0),
        axis=-1,
    ).astype(jnp.int32)


def _pair_r_eff_sq(
    pair_lj: jax.Array,
    r_eff_lj_sq: jax.Array | float,
    r_eff_elec_sq: jax.Array | float,
    b_i: jax.Array | None = None,
    b_j: jax.Array | None = None,
    cutoff_lj: float | None = None,
    cutoff_elec: float | None = None,
) -> jax.Array:
    """Per-pair squared discovery radius, optionally using per-tile skin budgets."""
    if b_i is not None and b_j is not None and cutoff_lj is not None and cutoff_elec is not None:
        r_cut = jnp.where(
            pair_lj,
            jnp.asarray(float(cutoff_lj), dtype=jnp.float32),
            jnp.asarray(float(cutoff_elec), dtype=jnp.float32),
        )
        r_eff = r_cut + b_i + b_j + jnp.float32(1e-3)
        return r_eff * r_eff
    return jnp.where(
        pair_lj,
        jnp.asarray(r_eff_lj_sq, dtype=jnp.float32),
        jnp.asarray(r_eff_elec_sq, dtype=jnp.float32),
    )


def _build_tile_pairs_jax_fallback(  # noqa: PLR0913
    center: jax.Array,
    half_ext: jax.Array,
    has_tile: jax.Array,
    sub_center: jax.Array,
    sub_half_ext: jax.Array,
    sub_has: jax.Array,
    safe_box: jax.Array,
    inv_perm: jax.Array,
    dedup_excl: DedupExclEdges,
    r_eff_sq: float,
    max_pairs: int,
    *,
    is_triclinic: bool = False,
    tile_has_lj: jax.Array | None = None,
    r_eff_elec_sq: float | None = None,
    tile_b: jax.Array | None = None,
    cutoff_lj: float | None = None,
    cutoff_elec: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX tile-pair & bitmask builder for CPU ``interpret=True`` and StableHLO export."""
    B_in, nb, _ = center.shape
    eff_tri = _infer_is_triclinic_tp(safe_box, B_in, is_triclinic)
    box_in = _normalize_tp_box_batch(safe_box, B_in, center.dtype, is_triclinic=eff_tri)
    r_eff_elec_sq_f = float(r_eff_sq if r_eff_elec_sq is None else r_eff_elec_sq)
    thlj = (
        jnp.ones((B_in, nb), dtype=jnp.int32)
        if tile_has_lj is None
        else jnp.asarray(tile_has_lj, dtype=jnp.int32)
    )
    tb = None if tile_b is None else jnp.asarray(tile_b, dtype=jnp.float32)

    def _discover_one(c_b, h_b, has_b, sc_b, sh_b, shas_b, box_b, th_b, tb_b):
        if eff_tri:
            ax, bx_t, by = box_b[0, 0], box_b[1, 0], box_b[1, 1]
            cx_t, cy_t, cz = box_b[2, 0], box_b[2, 1], box_b[2, 2]
            inv_ax, inv_by, inv_cz = 1.0 / ax, 1.0 / by, 1.0 / cz
            d0 = c_b[:, None, :] - c_b[None, :, :]
            hs = h_b[:, None, :] + h_b[None, :, :]
            dist_sq = _min_triclinic_aabb_gap_sq(
                d0[..., 0], d0[..., 1], d0[..., 2],
                hs[..., 0], hs[..., 1], hs[..., 2],
                ax, bx_t, by, cx_t, cy_t, cz, inv_ax, inv_by, inv_cz,
            )
        else:
            dc = jnp.abs(c_b[:, None, :] - c_b[None, :, :])
            dc = jnp.minimum(dc, box_b[None, None, :] - dc)
            gap = jnp.maximum(0.0, dc - (h_b[:, None, :] + h_b[None, :, :]))
            dist_sq = jnp.sum(gap * gap, axis=-1)
        idx_i = jnp.arange(nb, dtype=jnp.int32)
        pair_lj = (th_b[:, None] > 0) & (th_b[None, :] > 0)
        if tb is not None and cutoff_lj is not None and cutoff_elec is not None:
            r2_lim = _pair_r_eff_sq(
                pair_lj,
                r_eff_sq,
                r_eff_elec_sq_f,
                tb_b[:, None],
                tb_b[None, :],
                cutoff_lj,
                cutoff_elec,
            )
        else:
            r2_lim = jnp.where(
                pair_lj,
                jnp.asarray(r_eff_sq, dtype=jnp.float32),
                jnp.asarray(r_eff_elec_sq_f, dtype=jnp.float32),
            )
        coarse_valid = (
            (has_b[:, None] > 0)
            & (has_b[None, :] > 0)
            & (idx_i[:, None] <= idx_i[None, :])
            & (dist_sq <= r2_lim)
        )
        sub_any = idx_i[:, None] == idx_i[None, :]
        for sa in range(_SUB_TILES):
            ca = sc_b[:, sa, :][:, None, :]
            ha = sh_b[:, sa, :][:, None, :]
            ma = (shas_b[:, sa] > 0)[:, None]
            for sb in range(_SUB_TILES):
                cb = sc_b[:, sb, :][None, :, :]
                hb = sh_b[:, sb, :][None, :, :]
                mb = (shas_b[:, sb] > 0)[None, :]
                if eff_tri:
                    sd0 = ca - cb
                    shs = ha + hb
                    sd2 = _min_triclinic_aabb_gap_sq(
                        sd0[..., 0], sd0[..., 1], sd0[..., 2],
                        shs[..., 0], shs[..., 1], shs[..., 2],
                        ax, bx_t, by, cx_t, cy_t, cz, inv_ax, inv_by, inv_cz,
                    )
                else:
                    sdc = jnp.abs(ca - cb)
                    sdc = jnp.minimum(sdc, box_b[None, None, :] - sdc)
                    sgap = jnp.maximum(0.0, sdc - (ha + hb))
                    sd2 = jnp.sum(sgap * sgap, axis=-1)
                sub_any = sub_any | (ma & mb & (sd2 <= r2_lim))
        valid = coarse_valid & sub_any
        flat_v = valid.reshape(-1)
        n_val = jnp.minimum(
            jnp.sum(flat_v.astype(jnp.int32), dtype=jnp.int32),
            jnp.int32(max_pairs),
        ).astype(jnp.int32)
        order_raw = jnp.argsort(~flat_v)[:max_pairs].astype(jnp.int32)
        pad_ord = max_pairs - int(order_raw.shape[0])
        order = (
            jnp.pad(order_raw, (0, pad_ord), constant_values=0)
            if pad_ord > 0
            else order_raw
        )
        p_idx = jnp.arange(max_pairs, dtype=jnp.int32)
        keep = p_idx < n_val
        ti = jnp.where(keep, order // jnp.int32(nb), jnp.int32(-1)).astype(jnp.int32)
        tj = jnp.where(keep, order % jnp.int32(nb), jnp.int32(-1)).astype(jnp.int32)
        return ti, tj, n_val

    tb_in = jnp.zeros((B_in, nb), dtype=jnp.float32) if tb is None else tb
    pair_ti, pair_tj, n_valid = jax.vmap(_discover_one)(
        center, half_ext, has_tile, sub_center, sub_half_ext, sub_has, box_in, thlj, tb_in
    )
    ef_bits, e14_bits = _stamp_excl_bitmasks_jax(
        nb, max_pairs, inv_perm, pair_ti, pair_tj, n_valid, dedup_excl
    )
    return pair_ti, pair_tj, ef_bits, e14_bits, n_valid


def _pl_atomic_or_i32_1d(
    ref: Any, idx: jax.Array, val: jax.Array, mask: jax.Array, interpret: bool
) -> None:
    """1D masked atomic bitwise-OR on int32 ref, with CPU interpret fallback."""
    if not interpret:
        plt.atomic_or(ref, (idx,), val, mask=mask)
        return
    z0 = jnp.zeros((1,), dtype=jnp.int32)
    n_el = int(idx.shape[0])

    def _step(k, _):
        ik = idx[k]
        vk = val[k]
        mk = mask[k]

        def _do(_):
            cur = _pl_load(ref, (ik + z0,))[0]
            _pl_store(ref, (ik + z0,), (cur | vk)[None])

        jax.lax.cond(mk, _do, lambda _: None, None)

    jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_el), _step, None)


def _stamp_excl_bitmasks_gpu(
    B: int,
    nb: int,
    max_pairs: int,
    n_act_pad: int,
    inv_perm: jax.Array,
    row_start: jax.Array,
    row_len: jax.Array,
    pair_tj: jax.Array,
    dedup_excl: DedupExclEdges,
    *,
    pair_chunk_mask: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """O(N_atoms * log(max_rl)) fused single-launch Pallas GPU exclusion & bit-4 cmask stamper."""
    ef_zero = jnp.zeros((B * max_pairs * _NB_BLOCK_N,), dtype=jnp.int32)
    e14_zero = jnp.zeros((B * max_pairs * _NB_BLOCK_N,), dtype=jnp.int32)
    stamp_cmask = pair_chunk_mask is not None
    n_full = int(dedup_excl.n_full)
    n_14 = int(dedup_excl.n_14)
    if n_full <= 0 and n_14 <= 0:
        ef_out = ef_zero.reshape(B, max_pairs, _NB_BLOCK_N)
        e14_out = e14_zero.reshape(B, max_pairs, _NB_BLOCK_N)
        if pair_chunk_mask is not None:
            return ef_out, e14_out, pair_chunk_mask
        return ef_out, e14_out

    blk_e = 64
    n_eblk_full = (n_full + blk_e - 1) // blk_e if n_full > 0 else 0
    n_eblk_14 = (n_14 + blk_e - 1) // blk_e if n_14 > 0 else 0
    n_eblk_tot = n_eblk_full + n_eblk_14

    z1 = jnp.zeros((1,), dtype=jnp.int32)
    fu_arr = dedup_excl.full_u.astype(jnp.int32) if n_full > 0 else z1
    fv_arr = dedup_excl.full_v.astype(jnp.int32) if n_full > 0 else z1
    u14_arr = dedup_excl.excl14_u.astype(jnp.int32) if n_14 > 0 else z1
    v14_arr = dedup_excl.excl14_v.astype(jnp.int32) if n_14 > 0 else z1
    inv_flat = inv_perm.reshape(-1).astype(jnp.int32)
    rs_flat = row_start.reshape(-1).astype(jnp.int32)
    rl_flat = row_len.reshape(-1).astype(jnp.int32)
    tj_flat = pair_tj.reshape(-1).astype(jnp.int32)
    cm_in = (
        pair_chunk_mask.reshape(B * max_pairs).astype(jnp.int32)
        if pair_chunk_mask is not None
        else z1
    )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)

    def _stamp_fused_kernel(
        fu_ref,
        fv_ref,
        u14_ref,
        v14_ref,
        inv_ref,
        rs_ref,
        rl_ref,
        tj_ref,
        ef_in_ref,
        e14_in_ref,
        cm_in_ref,
        *out_refs,
    ):
        del ef_in_ref, e14_in_ref, cm_in_ref
        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        is_14_blk = pid >= jnp.int32(n_eblk_full)
        local_pid = jnp.where(is_14_blk, pid - jnp.int32(n_eblk_full), pid).astype(jnp.int32)
        offs = local_pid * blk_e + jnp.arange(blk_e, dtype=jnp.int32)

        def _load_full(_):
            in_e = offs < n_full
            return (
                in_e,
                _pl_load(fu_ref, (offs,), mask=in_e, other=0),
                _pl_load(fv_ref, (offs,), mask=in_e, other=0),
            )

        def _load_14(_):
            in_e = offs < n_14
            return (
                in_e,
                _pl_load(u14_ref, (offs,), mask=in_e, other=0),
                _pl_load(v14_ref, (offs,), mask=in_e, other=0),
            )

        if n_full > 0 and n_14 > 0:
            in_e, u_idx, v_idx = jax.lax.cond(is_14_blk, _load_14, _load_full, None)
        elif n_full > 0:
            in_e, u_idx, v_idx = _load_full(None)
        else:
            in_e, u_idx, v_idx = _load_14(None)

        inv_base = b_id * n_act_pad
        mu = _pl_load(inv_ref, (inv_base + u_idx,), mask=in_e, other=0)
        mv = _pl_load(inv_ref, (inv_base + v_idx,), mask=in_e, other=0)
        m_lo = jnp.minimum(mu, mv)
        m_hi = jnp.maximum(mu, mv)
        eti = m_lo >> 5
        eli = m_lo & 31
        etj = m_hi >> 5
        elj = m_hi & 31

        rs = _pl_load(rs_ref, (b_id * nb + eti,), mask=in_e, other=0)
        rl = _pl_load(rl_ref, (b_id * nb + eti,), mask=in_e, other=0)
        eff_rl = jnp.maximum(jnp.minimum(rl, jnp.int32(max_pairs) - rs), jnp.int32(0)).astype(
            jnp.int32
        )
        max_rl = jnp.max(jnp.where(in_e, eff_rl, jnp.int32(0))).astype(jnp.int32)
        n_steps = jnp.where(
            max_rl > jnp.int32(0),
            jnp.ceil(
                jnp.log2(max_rl.astype(jnp.float32) + jnp.asarray(1.0, dtype=jnp.float32))
            ).astype(jnp.int32)
            + jnp.int32(1),
            jnp.int32(0),
        ).astype(jnp.int32)

        def _bsearch_step(_k, carry):
            lo, hi = carry
            active = in_e & (lo < hi)
            mid = ((lo + hi) >> 1).astype(jnp.int32)
            cand_idx = (rs + mid).astype(jnp.int32)
            in_cap = active & (cand_idx < max_pairs)
            cand_tj = _pl_load(
                tj_ref, (b_id * max_pairs + cand_idx,), mask=in_cap, other=jnp.int32(0x7FFFFFFF)
            )
            go_right = cand_tj < etj
            lo_next = jnp.where(active & go_right, mid + jnp.int32(1), lo).astype(jnp.int32)
            hi_next = jnp.where(active & (~go_right), mid, hi).astype(jnp.int32)
            return lo_next, hi_next

        lo_fin, _ = jax.lax.fori_loop(
            jnp.int32(0),
            n_steps,
            _bsearch_step,
            (jnp.zeros((blk_e,), dtype=jnp.int32), eff_rl),
        )
        cand_fin = (rs + lo_fin).astype(jnp.int32)
        in_fin = in_e & (lo_fin < eff_rl) & (cand_fin < max_pairs)
        fin_tj = _pl_load(
            tj_ref, (b_id * max_pairs + cand_fin,), mask=in_fin, other=jnp.int32(-2)
        )
        ok = in_fin & (fin_tj == etj)
        safe_slot = jnp.where(ok, cand_fin, jnp.int32(0)).astype(jnp.int32)
        bit_val = jnp.where(ok, jnp.int32(1) << elj, jnp.int32(0))
        dst = ((b_id * max_pairs + safe_slot) * _NB_BLOCK_N + eli).astype(jnp.int32)

        ef_out_ref = out_refs[0]
        e14_out_ref = out_refs[1]
        if n_full > 0 and n_14 > 0:

            def _st_full(_):
                _pl_atomic_or_i32_1d(ef_out_ref, dst, bit_val, ok, interpret)

            def _st_14(_):
                _pl_atomic_or_i32_1d(e14_out_ref, dst, bit_val, ok, interpret)

            jax.lax.cond(is_14_blk, _st_14, _st_full, None)
        elif n_full > 0:
            _pl_atomic_or_i32_1d(ef_out_ref, dst, bit_val, ok, interpret)
        else:
            _pl_atomic_or_i32_1d(e14_out_ref, dst, bit_val, ok, interpret)

        if stamp_cmask:
            cm_dst = (b_id * max_pairs + safe_slot).astype(jnp.int32)
            cm_bit = jnp.where(ok, jnp.int32(CHUNK_MASK_HAS_EXCL), jnp.int32(0))
            _pl_atomic_or_i32_1d(out_refs[2], cm_dst, cm_bit, ok, interpret)

    cp_stamp = plt.CompilerParams(num_warps=2, num_stages=1) if not interpret else None
    out_shapes = [
        jax.ShapeDtypeStruct((B * max_pairs * _NB_BLOCK_N,), jnp.int32),
        jax.ShapeDtypeStruct((B * max_pairs * _NB_BLOCK_N,), jnp.int32),
    ]
    out_specs = [any_spec, any_spec]
    aliases: dict[int, int] = {8: 0, 9: 1}
    if stamp_cmask:
        out_shapes.append(jax.ShapeDtypeStruct((B * max_pairs,), jnp.int32))
        out_specs.append(any_spec)
        aliases[10] = 2

    res = pl.pallas_call(
        _stamp_fused_kernel,
        out_shape=out_shapes,
        in_specs=[any_spec] * 11,
        out_specs=out_specs,
        grid=(B, n_eblk_tot),
        interpret=interpret,
        compiler_params=cp_stamp,
        input_output_aliases=aliases,
        name="morton_stamp_excl_bits_fused",
    )(
        fu_arr,
        fv_arr,
        u14_arr,
        v14_arr,
        inv_flat,
        rs_flat,
        rl_flat,
        tj_flat,
        ef_zero,
        e14_zero,
        cm_in,
    )
    ef = res[0].reshape(B, max_pairs, _NB_BLOCK_N)
    e14 = res[1].reshape(B, max_pairs, _NB_BLOCK_N)
    if stamp_cmask:
        return ef, e14, res[2].reshape(B, max_pairs)
    return ef, e14


@overload
def _discover_pairs_gpu(
    B: int,
    nb: int,
    max_pairs: int,
    center: jax.Array,
    half_ext: jax.Array,
    has_tile: jax.Array,
    sub_center: jax.Array,
    sub_half_ext: jax.Array,
    sub_has: jax.Array,
    safe_box: jax.Array,
    r_eff: float,
    host_min_box: float,
    *,
    is_triclinic: bool = False,
    interpret: bool = False,
    q_center: None = None,
    q_half_ext: None = None,
    q_has: None = None,
    r_eff_elec: float | None = None,
    tile_has_lj: jax.Array | None = None,
    tile_b: jax.Array | None = None,
    cutoff_lj: float | None = None,
    cutoff_elec: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def _discover_pairs_gpu(
    B: int,
    nb: int,
    max_pairs: int,
    center: jax.Array,
    half_ext: jax.Array,
    has_tile: jax.Array,
    sub_center: jax.Array,
    sub_half_ext: jax.Array,
    sub_has: jax.Array,
    safe_box: jax.Array,
    r_eff: float,
    host_min_box: float,
    *,
    is_triclinic: bool = False,
    interpret: bool = False,
    q_center: jax.Array,
    q_half_ext: jax.Array,
    q_has: jax.Array,
    r_eff_elec: float | None = None,
    tile_has_lj: jax.Array | None = None,
    tile_b: jax.Array | None = None,
    cutoff_lj: float | None = None,
    cutoff_elec: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


def _discover_pairs_gpu(  # noqa: PLR0913
    B: int,
    nb: int,
    max_pairs: int,
    center: jax.Array,
    half_ext: jax.Array,
    has_tile: jax.Array,
    sub_center: jax.Array,
    sub_half_ext: jax.Array,
    sub_has: jax.Array,
    safe_box: jax.Array,
    r_eff: float,
    host_min_box: float,
    *,
    is_triclinic: bool = False,
    interpret: bool = False,
    q_center: jax.Array | None = None,
    q_half_ext: jax.Array | None = None,
    q_has: jax.Array | None = None,
    r_eff_elec: float | None = None,
    tile_has_lj: jax.Array | None = None,
    tile_b: jax.Array | None = None,
    cutoff_lj: float | None = None,
    cutoff_elec: float | None = None,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
):
    """Two-pass GPU Pallas tile-pair discovery with optional fused quarter-tile cmask."""
    eff_tri = _infer_is_triclinic_tp(safe_box, B, is_triclinic)
    fuse_cmask = (q_center is not None) and (q_half_ext is not None) and (q_has is not None)
    r_eff_elec_f = float(r_eff if r_eff_elec is None else r_eff_elec)
    r_eff_pad = float(r_eff) + 1e-3
    r_eff_sq = float(r_eff_pad * r_eff_pad)
    r_eff_elec_pad = r_eff_elec_f + 1e-3
    r_eff_elec_sq = float(r_eff_elec_pad * r_eff_elec_pad)
    r_eff_grid = max(float(r_eff), r_eff_elec_f)
    use_tile_b = tile_b is not None and cutoff_lj is not None and cutoff_elec is not None
    if use_tile_b and tile_b is not None:
        # Conservative grid radius: LJ cutoff plus twice the largest per-tile build budget.
        tb_host = 0.0
        if not isinstance(tile_b, jax.core.Tracer):
            tb_host = float(np.max(np.asarray(tile_b)))
        r_eff_grid = max(r_eff_grid, float(cutoff_lj if cutoff_lj is not None else r_eff) + 2.0 * tb_host)
    thlj_in = (
        jnp.ones((B, nb), dtype=jnp.int32)
        if tile_has_lj is None
        else jnp.asarray(tile_has_lj, dtype=jnp.int32)
    )
    tb_in = (
        jnp.zeros((B, nb), dtype=jnp.float32)
        if tile_b is None
        else jnp.asarray(tile_b, dtype=jnp.float32)
    )
    thlj_f = thlj_in.reshape(-1).astype(jnp.int32)
    tb_f = tb_in.reshape(-1).astype(jnp.float32)
    cut_lj_f = float(r_eff if cutoff_lj is None else cutoff_lj)
    cut_elec_f = float(r_eff_elec_f if cutoff_elec is None else cutoff_elec)
    cx_f = center[:, :, 0].reshape(-1).astype(jnp.float32)
    cy_f = center[:, :, 1].reshape(-1).astype(jnp.float32)
    cz_f = center[:, :, 2].reshape(-1).astype(jnp.float32)
    hx_f = half_ext[:, :, 0].reshape(-1).astype(jnp.float32)
    hy_f = half_ext[:, :, 1].reshape(-1).astype(jnp.float32)
    hz_f = half_ext[:, :, 2].reshape(-1).astype(jnp.float32)
    has_f = has_tile.reshape(-1).astype(jnp.int32)
    scx_f = sub_center[:, :, :, 0].reshape(-1).astype(jnp.float32)
    scy_f = sub_center[:, :, :, 1].reshape(-1).astype(jnp.float32)
    scz_f = sub_center[:, :, :, 2].reshape(-1).astype(jnp.float32)
    shx_f = sub_half_ext[:, :, :, 0].reshape(-1).astype(jnp.float32)
    shy_f = sub_half_ext[:, :, :, 1].reshape(-1).astype(jnp.float32)
    shz_f = sub_half_ext[:, :, :, 2].reshape(-1).astype(jnp.float32)
    shas_f = sub_has.reshape(-1).astype(jnp.int32)
    z1_f = jnp.zeros((1,), dtype=jnp.float32)
    z1_i = jnp.zeros((1,), dtype=jnp.int32)
    if fuse_cmask and q_center is not None and q_half_ext is not None and q_has is not None:
        qcx_f = q_center[:, :, :, 0].reshape(-1).astype(jnp.float32)
        qcy_f = q_center[:, :, :, 1].reshape(-1).astype(jnp.float32)
        qcz_f = q_center[:, :, :, 2].reshape(-1).astype(jnp.float32)
        qhx_f = q_half_ext[:, :, :, 0].reshape(-1).astype(jnp.float32)
        qhy_f = q_half_ext[:, :, :, 1].reshape(-1).astype(jnp.float32)
        qhz_f = q_half_ext[:, :, :, 2].reshape(-1).astype(jnp.float32)
        qhas_f = q_has.reshape(-1).astype(jnp.int32)
    else:
        qcx_f = qcy_f = qcz_f = qhx_f = qhy_f = qhz_f = z1_f
        qhas_f = z1_i
    norm_box = _normalize_tp_box_batch(safe_box, B, jnp.float32, is_triclinic=eff_tri)
    box_f = norm_box.reshape(-1).astype(jnp.float32)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    chunk_w = 64
    n_chunks = (nb + chunk_w - 1) // chunk_w

    use_cell_grid = (not eff_tri) and (nb >= 64) and (host_min_box >= 3.0 * (r_eff_grid + 1.0))
    g_cell = int(np.clip(int(host_min_box // max(r_eff_grid + 7.0, 14.0)), 3, 20)) if use_cell_grid else 1
    n_cells = g_cell * g_cell * g_cell

    if use_cell_grid:
        cell_len = norm_box / float(g_cell)
        r_eff_grid_pad = float(r_eff_grid) + 1e-3
        h_lim = 0.5 * jnp.maximum(cell_len - float(r_eff_grid_pad), 0.0)
        cell_too_small = jnp.any(cell_len <= float(r_eff_grid_pad) + 1e-3, axis=-1)
        is_wide = (has_tile > 0) & (cell_too_small[:, None] | jnp.any(half_ext > h_lim[:, None, :], axis=-1))
        is_narrow = (has_tile > 0) & (~is_wide)
        g_coord = jnp.clip(
            jnp.floor(center / jnp.maximum(cell_len[:, None, :], 1e-4)).astype(jnp.int32),
            0,
            g_cell - 1,
        )
        cid = ((g_coord[..., 0] * g_cell + g_coord[..., 1]) * g_cell + g_coord[..., 2]).astype(jnp.int32)
        cid_key = jnp.where(is_narrow, cid, jnp.int32(n_cells)).astype(jnp.int32)
        narrow_sorted = jnp.argsort(cid_key, axis=-1).astype(jnp.int32)
        sorted_cids = jnp.take_along_axis(cid_key, narrow_sorted, axis=-1)
        q_cids = jnp.arange(n_cells + 1, dtype=jnp.int32)
        bounds = jax.vmap(lambda sc: jnp.searchsorted(sc, q_cids, side="left"))(sorted_cids).astype(jnp.int32)
        c_start = bounds[:, :-1].reshape(-1)
        c_end = bounds[:, 1:].reshape(-1)
        wide_sorted = jnp.argsort(~is_wide, axis=-1).astype(jnp.int32).reshape(-1)
        n_wide = jnp.sum(is_wide.astype(jnp.int32), axis=-1, dtype=jnp.int32).astype(jnp.int32)
        is_wide_flat = is_wide.astype(jnp.int32).reshape(-1)
        cid_flat = cid.reshape(-1)
        ns_flat = narrow_sorted.reshape(-1)
    else:
        c_start = jnp.zeros((1,), dtype=jnp.int32)
        c_end = jnp.zeros((1,), dtype=jnp.int32)
        wide_sorted = jnp.zeros((1,), dtype=jnp.int32)
        n_wide = jnp.zeros((B,), dtype=jnp.int32)
        is_wide_flat = jnp.zeros((1,), dtype=jnp.int32)
        cid_flat = jnp.zeros((1,), dtype=jnp.int32)
        ns_flat = jnp.zeros((1,), dtype=jnp.int32)

    def _run_pass(emit: bool, row_start_in: jax.Array | None = None):
        out_stride = max_pairs + 1
        rs_arg = row_start_in.reshape(-1) if row_start_in is not None else jnp.zeros((B * nb,), dtype=jnp.int32)
        ti_init = jnp.full((B * out_stride,), -1, dtype=jnp.int32) if emit else jnp.zeros((1,), dtype=jnp.int32)
        tj_init = jnp.full((B * out_stride,), -1, dtype=jnp.int32) if emit else jnp.zeros((1,), dtype=jnp.int32)
        cm_init = (
            jnp.zeros((B * out_stride,), dtype=jnp.int32)
            if (emit and fuse_cmask)
            else jnp.zeros((1,), dtype=jnp.int32)
        )

        def _pair_kernel(  # noqa: PLR0913
            cx_r, cy_r, cz_r, hx_r, hy_r, hz_r, has_r,
            scx_r, scy_r, scz_r, shx_r, shy_r, shz_r, shas_r,
            qcx_r, qcy_r, qcz_r, qhx_r, qhy_r, qhz_r, qhas_r,
            box_r, cs_r, ce_r, ns_r, ws_r, nw_r, iw_r, cid_r, rs_r, ti_in_r, tj_in_r, cm_in_r,
            thlj_r, tb_r, *out_refs
        ):
            del ti_in_r, tj_in_r, cm_in_r
            b_id = pl.program_id(0)
            ti = pl.program_id(1)
            base_t = b_id * nb
            z0 = jnp.zeros((1,), dtype=jnp.int32)
            has_i = _pl_load(has_r, (base_t + ti + z0,))[0] > 0
            zf = jnp.asarray(0.0, dtype=jnp.float32)
            one_f = jnp.asarray(1.0, dtype=jnp.float32)
            eps_f = jnp.asarray(1e-4, dtype=jnp.float32)
            if eff_tri:
                ax = _pl_load(box_r, (b_id * 9 + z0,))[0]
                bx_t = _pl_load(box_r, (b_id * 9 + jnp.full((1,), 3, dtype=jnp.int32),))[0]
                by = _pl_load(box_r, (b_id * 9 + jnp.full((1,), 4, dtype=jnp.int32),))[0]
                cx_t = _pl_load(box_r, (b_id * 9 + jnp.full((1,), 6, dtype=jnp.int32),))[0]
                cy_t = _pl_load(box_r, (b_id * 9 + jnp.full((1,), 7, dtype=jnp.int32),))[0]
                cz = _pl_load(box_r, (b_id * 9 + jnp.full((1,), 8, dtype=jnp.int32),))[0]
                inv_ax = one_f / jnp.maximum(ax, eps_f)
                inv_by = one_f / jnp.maximum(by, eps_f)
                inv_cz = one_f / jnp.maximum(cz, eps_f)
                bx = ax
                bz = cz
            else:
                bx = _pl_load(box_r, (b_id * 3 + z0,))[0]
                by = _pl_load(box_r, (b_id * 3 + jnp.ones((1,), dtype=jnp.int32),))[0]
                bz = _pl_load(box_r, (b_id * 3 + jnp.full((1,), 2, dtype=jnp.int32),))[0]
                ax = bx
                cz = bz
                bx_t = cx_t = cy_t = inv_ax = inv_by = inv_cz = zf
            cxi = _pl_load(cx_r, (base_t + ti + z0,))[0]
            cyi = _pl_load(cy_r, (base_t + ti + z0,))[0]
            czi = _pl_load(cz_r, (base_t + ti + z0,))[0]
            hxi = _pl_load(hx_r, (base_t + ti + z0,))[0]
            hyi = _pl_load(hy_r, (base_t + ti + z0,))[0]
            hzi = _pl_load(hz_r, (base_t + ti + z0,))[0]
            rs_i = _pl_load(rs_r, (base_t + ti + z0,))[0]
            has_lj_i = _pl_load(thlj_r, (base_t + ti + z0,))[0] > 0
            b_i = _pl_load(tb_r, (base_t + ti + z0,))[0]

            def _pair_r2_lim(tj_v, ok_j, stj):
                has_lj_j = _pl_load(thlj_r, (base_t + stj,), mask=ok_j, other=1) > 0
                pair_lj = has_lj_i & has_lj_j
                if use_tile_b:
                    b_j = _pl_load(tb_r, (base_t + stj,), mask=ok_j, other=zf)
                    r_cut = jnp.where(
                        pair_lj,
                        jnp.asarray(cut_lj_f, dtype=jnp.float32),
                        jnp.asarray(cut_elec_f, dtype=jnp.float32),
                    )
                    r_eff_p = r_cut + b_i + b_j + jnp.asarray(1e-3, dtype=jnp.float32)
                    return r_eff_p * r_eff_p
                return jnp.where(
                    pair_lj,
                    jnp.asarray(r_eff_sq, dtype=jnp.float32),
                    jnp.asarray(r_eff_elec_sq, dtype=jnp.float32),
                )

            def _test_vec(tj_v, in_m):
                ok_j = in_m & (tj_v >= ti) & (tj_v < nb)
                stj = jnp.where(ok_j, tj_v, 0)
                r2_lim = _pair_r2_lim(tj_v, ok_j, stj)
                hj = _pl_load(has_r, (base_t + stj,), mask=ok_j, other=0) > 0
                cxj = _pl_load(cx_r, (base_t + stj,), mask=ok_j, other=zf)
                cyj = _pl_load(cy_r, (base_t + stj,), mask=ok_j, other=zf)
                czj = _pl_load(cz_r, (base_t + stj,), mask=ok_j, other=zf)
                hxj = _pl_load(hx_r, (base_t + stj,), mask=ok_j, other=zf)
                hyj = _pl_load(hy_r, (base_t + stj,), mask=ok_j, other=zf)
                hzj = _pl_load(hz_r, (base_t + stj,), mask=ok_j, other=zf)
                if eff_tri:
                    coarse_d2 = _min_triclinic_aabb_gap_sq(
                        cxi - cxj, cyi - cyj, czi - czj,
                        hxi + hxj, hyi + hyj, hzi + hzj,
                        ax, bx_t, by, cx_t, cy_t, cz, inv_ax, inv_by, inv_cz,
                    )
                else:
                    dcx = jnp.abs(cxi - cxj)
                    dcx = jnp.minimum(dcx, bx - dcx)
                    dcy = jnp.abs(cyi - cyj)
                    dcy = jnp.minimum(dcy, by - dcy)
                    dcz = jnp.abs(czi - czj)
                    dcz = jnp.minimum(dcz, bz - dcz)
                    gx = jnp.maximum(zf, dcx - (hxi + hxj))
                    gy = jnp.maximum(zf, dcy - (hyi + hyj))
                    gz = jnp.maximum(zf, dcz - (hzi + hzj))
                    coarse_d2 = gx * gx + gy * gy + gz * gz
                coarse_ok = ok_j & hj & (coarse_d2 <= r2_lim)
                is_self = coarse_ok & (tj_v == ti)
                need_sub = coarse_ok & (~is_self)

                def _refine_sub(_):
                    def _sub_step(sp_k, any_hit):
                        sa = sp_k >> 2
                        sb = sp_k & 3
                        base_si = (base_t + ti) * _SUB_TILES + sa + z0
                        has_sa = _pl_load(shas_r, (base_si,))[0] > 0

                        def _do_sa(cur_hit):
                            pend = need_sub & (~cur_hit)
                            scxi = _pl_load(scx_r, (base_si,))[0]
                            scyi = _pl_load(scy_r, (base_si,))[0]
                            sczi = _pl_load(scz_r, (base_si,))[0]
                            shxi = _pl_load(shx_r, (base_si,))[0]
                            shyi = _pl_load(shy_r, (base_si,))[0]
                            shzi = _pl_load(shz_r, (base_si,))[0]
                            idx_sb = (base_t + stj) * _SUB_TILES + sb
                            has_sb = _pl_load(shas_r, (idx_sb,), mask=pend, other=0) > 0
                            scxj = _pl_load(scx_r, (idx_sb,), mask=pend, other=zf)
                            scyj = _pl_load(scy_r, (idx_sb,), mask=pend, other=zf)
                            sczj = _pl_load(scz_r, (idx_sb,), mask=pend, other=zf)
                            shxj = _pl_load(shx_r, (idx_sb,), mask=pend, other=zf)
                            shyj = _pl_load(shy_r, (idx_sb,), mask=pend, other=zf)
                            shzj = _pl_load(shz_r, (idx_sb,), mask=pend, other=zf)
                            if eff_tri:
                                sub_d2 = _min_triclinic_aabb_gap_sq(
                                    scxi - scxj, scyi - scyj, sczi - sczj,
                                    shxi + shxj, shyi + shyj, shzi + shzj,
                                    ax, bx_t, by, cx_t, cy_t, cz, inv_ax, inv_by, inv_cz,
                                )
                            else:
                                sdcx = jnp.abs(scxi - scxj)
                                sdcx = jnp.minimum(sdcx, bx - sdcx)
                                sdcy = jnp.abs(scyi - scyj)
                                sdcy = jnp.minimum(sdcy, by - sdcy)
                                sdcz = jnp.abs(sczi - sczj)
                                sdcz = jnp.minimum(sdcz, bz - sdcz)
                                sgx = jnp.maximum(zf, sdcx - (shxi + shxj))
                                sgy = jnp.maximum(zf, sdcy - (shyi + shyj))
                                sgz = jnp.maximum(zf, sdcz - (shzi + shzj))
                                sub_d2 = sgx * sgx + sgy * sgy + sgz * sgz
                            hit = pend & has_sb & (sub_d2 <= r2_lim)
                            return cur_hit | hit

                        return jax.lax.cond(has_sa, _do_sa, lambda h: h, any_hit)

                    return jax.lax.fori_loop(
                        jnp.int32(0), jnp.int32(_SUB_TILES * _SUB_TILES), _sub_step, is_self
                    )

                return jax.lax.cond(
                    jnp.max(need_sub.astype(jnp.int32)) > 0,
                    _refine_sub,
                    lambda _: is_self,
                    None,
                )

            def _store_vec(cur_cnt, tj_v, v_mask):
                n_add = jnp.sum(v_mask.astype(jnp.int32), dtype=jnp.int32).astype(jnp.int32)
                if emit:
                    loc = (jnp.cumsum(v_mask.astype(jnp.int32), dtype=jnp.int32) - jnp.int32(1)).astype(jnp.int32)
                    dst = (rs_i + cur_cnt + loc).astype(jnp.int32)
                    w_ok = v_mask & (dst < max_pairs)
                    s_dst = (b_id * out_stride + jnp.where(w_ok, dst, jnp.int32(max_pairs))).astype(jnp.int32)
                    _pl_store(out_refs[0], (s_dst,), jnp.broadcast_to(ti, tj_v.shape).astype(jnp.int32), mask=w_ok)
                    _pl_store(out_refs[1], (s_dst,), tj_v.astype(jnp.int32), mask=w_ok)
                    if fuse_cmask:

                        def _emit_cmask(_):
                            stj_w = jnp.where(w_ok, tj_v, jnp.int32(0)).astype(jnp.int32)
                            r2_lim_w = _pair_r2_lim(tj_v, w_ok, stj_w)
                            has_lj_j_w = _pl_load(thlj_r, (base_t + stj_w,), mask=w_ok, other=1) > 0
                            pair_lj_w = has_lj_i & has_lj_j_w

                            def _q_step(qk, cm_acc):
                                q_idx = (base_t + stj_w) * _SUB_TILES + qk
                                qh = _pl_load(qhas_r, (q_idx,), mask=w_ok, other=0) > 0
                                qcx = _pl_load(qcx_r, (q_idx,), mask=w_ok, other=zf)
                                qcy = _pl_load(qcy_r, (q_idx,), mask=w_ok, other=zf)
                                qcz = _pl_load(qcz_r, (q_idx,), mask=w_ok, other=zf)
                                qhx = _pl_load(qhx_r, (q_idx,), mask=w_ok, other=zf)
                                qhy = _pl_load(qhy_r, (q_idx,), mask=w_ok, other=zf)
                                qhz = _pl_load(qhz_r, (q_idx,), mask=w_ok, other=zf)
                                if eff_tri:
                                    q_d2 = _min_triclinic_aabb_gap_sq(
                                        cxi - qcx, cyi - qcy, czi - qcz,
                                        hxi + qhx, hyi + qhy, hzi + qhz,
                                        ax, bx_t, by, cx_t, cy_t, cz, inv_ax, inv_by, inv_cz,
                                    )
                                else:
                                    qdcx = jnp.abs(cxi - qcx)
                                    qdcx = jnp.minimum(qdcx, bx - qdcx)
                                    qdcy = jnp.abs(cyi - qcy)
                                    qdcy = jnp.minimum(qdcy, by - qdcy)
                                    qdcz = jnp.abs(czi - qcz)
                                    qdcz = jnp.minimum(qdcz, bz - qdcz)
                                    qgx = jnp.maximum(zf, qdcx - (hxi + qhx))
                                    qgy = jnp.maximum(zf, qdcy - (hyi + qhy))
                                    qgz = jnp.maximum(zf, qdcz - (hzi + qhz))
                                    q_d2 = qgx * qgx + qgy * qgy + qgz * qgz
                                q_act = w_ok & qh & (q_d2 < r2_lim_w)
                                return cm_acc | jnp.where(q_act, jnp.int32(1) << qk, jnp.int32(0))

                            cm_v = jax.lax.fori_loop(
                                jnp.int32(0),
                                jnp.int32(_SUB_TILES),
                                _q_step,
                                jnp.zeros(tj_v.shape, dtype=jnp.int32),
                            )
                            cm_v = cm_v | jnp.where(pair_lj_w, jnp.int32(CHUNK_MASK_HAS_LJ), jnp.int32(0))
                            _pl_store(out_refs[2], (s_dst,), cm_v.astype(jnp.int32), mask=w_ok)

                        jax.lax.cond(
                            jnp.max(w_ok.astype(jnp.int32)) > 0,
                            _emit_cmask,
                            lambda _: None,
                            None,
                        )
                return (cur_cnt + n_add).astype(jnp.int32)

            def _full_scan(_):
                lanes = jnp.arange(chunk_w, dtype=jnp.int32)
                return jax.lax.fori_loop(
                    (ti // chunk_w).astype(jnp.int32),
                    jnp.int32(n_chunks),
                    lambda ck, acc: _store_vec(acc, ck * chunk_w + lanes, _test_vec(ck * chunk_w + lanes, (ck * chunk_w + lanes) < nb)),
                    (ti - ti).astype(jnp.int32),
                )

            def _active_ti(_):
                if not use_cell_grid:
                    return _full_scan(None)
                wide_i = _pl_load(iw_r, (base_t + ti + z0,))[0] > 0

                def _narrow_scan(_):
                    ci = _pl_load(cid_r, (base_t + ti + z0,))[0]
                    ix0 = ci // (g_cell * g_cell)
                    iy0 = (ci // g_cell) % g_cell
                    iz0 = ci % g_cell
                    lanes32 = jnp.arange(32, dtype=jnp.int32)

                    def _nbr_body(nb_k, acc0):
                        dx_c = (nb_k // 9) - 1
                        dy_c = ((nb_k // 3) % 3) - 1
                        dz_c = (nb_k % 3) - 1
                        nc = (
                            jnp.mod(ix0 + dx_c, g_cell) * (g_cell * g_cell)
                            + jnp.mod(iy0 + dy_c, g_cell) * g_cell
                            + jnp.mod(iz0 + dz_c, g_cell)
                        ).astype(jnp.int32)
                        s_ptr = _pl_load(cs_r, (b_id * n_cells + nc + z0,))[0]
                        e_ptr = _pl_load(ce_r, (b_id * n_cells + nc + z0,))[0]
                        n_in_c = (e_ptr - s_ptr).astype(jnp.int32)
                        n_c_blk = ((n_in_c + 31) // 32).astype(jnp.int32)

                        def _cell_chunk(cb, acc_c):
                            pos32 = (s_ptr + cb * 32 + lanes32).astype(jnp.int32)
                            in_c = pos32 < e_ptr
                            tj32 = _pl_load(ns_r, (base_t + jnp.where(in_c, pos32, jnp.int32(0)),), mask=in_c, other=-1)
                            return _store_vec(acc_c, tj32, _test_vec(tj32, in_c))

                        return jax.lax.fori_loop(jnp.int32(0), n_c_blk, _cell_chunk, acc0)

                    cnt_nb = jax.lax.fori_loop(
                        jnp.int32(0), jnp.int32(27), _nbr_body, (ti - ti).astype(jnp.int32)
                    )
                    nw_b = _pl_load(nw_r, (b_id + z0,))[0]
                    n_w_blk = ((nw_b + 31) // 32).astype(jnp.int32)

                    def _wide_chunk(wb, acc_w):
                        wpos = (wb * 32 + lanes32).astype(jnp.int32)
                        in_w = wpos < nw_b
                        tjw = _pl_load(ws_r, (base_t + jnp.where(in_w, wpos, jnp.int32(0)),), mask=in_w, other=-1)
                        return _store_vec(acc_w, tjw, _test_vec(tjw, in_w))

                    return jax.lax.fori_loop(jnp.int32(0), n_w_blk, _wide_chunk, cnt_nb)

                return jax.lax.cond(wide_i, _full_scan, _narrow_scan, None)

            cnt_out = jax.lax.cond(has_i, _active_ti, lambda z: z, (ti - ti).astype(jnp.int32))
            if not emit:
                _pl_store(out_refs[0], (base_t + ti + z0,), cnt_out[None])

        in_args = (
            cx_f, cy_f, cz_f, hx_f, hy_f, hz_f, has_f,
            scx_f, scy_f, scz_f, shx_f, shy_f, shz_f, shas_f,
            qcx_f, qcy_f, qcz_f, qhx_f, qhy_f, qhz_f, qhas_f,
            box_f, c_start, c_end, ns_flat, wide_sorted, n_wide, is_wide_flat, cid_flat, rs_arg, ti_init, tj_init, cm_init,
            thlj_f, tb_f,
        )
        cp_disc = plt.CompilerParams(num_warps=2, num_stages=1) if not interpret else None
        if not emit:
            rl = pl.pallas_call(
                _pair_kernel,
                out_shape=jax.ShapeDtypeStruct((B * nb,), jnp.int32),
                in_specs=[any_spec] * 35,
                out_specs=any_spec,
                grid=(B, nb),
                interpret=interpret,
                compiler_params=cp_disc,
                name="morton_count_tile_pairs",
            )(*in_args)
            return rl.reshape(B, nb)

        emit_shapes = [
            jax.ShapeDtypeStruct((B * out_stride,), jnp.int32),
            jax.ShapeDtypeStruct((B * out_stride,), jnp.int32),
        ]
        emit_specs = [any_spec, any_spec]
        emit_aliases: dict[int, int] = {30: 0, 31: 1}
        if fuse_cmask:
            emit_shapes.append(jax.ShapeDtypeStruct((B * out_stride,), jnp.int32))
            emit_specs.append(any_spec)
            emit_aliases[32] = 2

        emit_out = pl.pallas_call(
            _pair_kernel,
            out_shape=emit_shapes,
            in_specs=[any_spec] * 35,
            out_specs=emit_specs,
            grid=(B, nb),
            interpret=interpret,
            compiler_params=cp_disc,
            input_output_aliases=emit_aliases,
            name="morton_emit_tile_pairs",
        )(*in_args)
        ti_mat = emit_out[0].reshape(B, out_stride)[:, :max_pairs]
        tj_mat = emit_out[1].reshape(B, out_stride)[:, :max_pairs]
        if fuse_cmask:
            cm_mat = emit_out[2].reshape(B, out_stride)[:, :max_pairs]
            return ti_mat, tj_mat, cm_mat
        return ti_mat, tj_mat

    row_len = _run_pass(emit=False)
    row_end = jnp.cumsum(row_len, axis=1, dtype=jnp.int32).astype(jnp.int32)
    row_start = (row_end - row_len).astype(jnp.int32)
    n_valid = jnp.minimum(row_end[:, -1], jnp.int32(max_pairs)).astype(jnp.int32)
    if fuse_cmask:
        pair_ti, pair_tj, pair_cmask = _run_pass(emit=True, row_start_in=row_start)
    else:
        pair_ti, pair_tj = _run_pass(emit=True, row_start_in=row_start)
        pair_cmask = None

    if use_cell_grid:
        # Sort within each ti row so pair_tj[b, row_start:row_start+row_len] is strictly ascending
        # for O(log2(max_rl)) binary search in _stamp_excl_bitmasks_gpu and better L2 locality.
        key_dtype = jnp.int32 if nb <= 46000 else jnp.int64
        valid_e = (pair_ti >= 0) & (pair_tj >= 0) & (pair_ti < nb) & (pair_tj < nb)
        nb_k = jnp.asarray(nb, dtype=key_dtype)
        max_k = jnp.asarray(nb * nb + 1, dtype=key_dtype)
        s_key = jnp.where(
            valid_e,
            pair_ti.astype(key_dtype) * nb_k + pair_tj.astype(key_dtype),
            max_k,
        )
        ord_p = jnp.argsort(s_key, axis=-1).astype(jnp.int32)
        pair_ti = jnp.take_along_axis(pair_ti, ord_p, axis=-1)
        pair_tj = jnp.take_along_axis(pair_tj, ord_p, axis=-1)
        if pair_cmask is not None:
            pair_cmask = jnp.take_along_axis(pair_cmask, ord_p, axis=-1)

    if fuse_cmask and pair_cmask is not None:
        return pair_ti, pair_tj, row_start, row_len, n_valid, pair_cmask
    return pair_ti, pair_tj, row_start, row_len, n_valid


_SKIN_HYSTERESIS_A: float = 0.05


def _class_skin_build_budgets(skin: float) -> tuple[float, float, float]:
    """Per-class build budgets ``b_c + 0.05 Å`` for heavy, RATTLE-H, and water-H."""
    s = float(skin)
    return (0.25 * s + _SKIN_HYSTERESIS_A, 0.45 * s + _SKIN_HYSTERESIS_A, 0.55 * s + _SKIN_HYSTERESIS_A)


def _tile_build_budget(
    atom_skin_class_m: jax.Array,
    mask_m: jax.Array,
    n_act_blocks: int,
    skin: float,
) -> jax.Array:
    """Per-tile ``b_tile = max b_c^build`` over active lanes."""
    B = int(mask_m.shape[0])
    b0, b1, b2 = _class_skin_build_budgets(skin)
    cls = atom_skin_class_m.reshape(B, n_act_blocks, _NB_BLOCK_N)
    msk = mask_m.reshape(B, n_act_blocks, _NB_BLOCK_N)
    b_atom = jnp.where(
        cls == jnp.int32(2),
        jnp.float32(b2),
        jnp.where(cls == jnp.int32(1), jnp.float32(b1), jnp.float32(b0)),
    )
    b_atom = jnp.where(msk > 0, b_atom, jnp.float32(0.0))
    return jnp.max(b_atom, axis=-1)


def pallas_build_morton_tile_pairs_gpu(  # noqa: PLR0913
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    atom_mask: jax.Array,
    box: jax.Array,
    dedup_excl: DedupExclEdges,
    *,
    n_act: int,
    max_pairs: int,
    cutoff: float = 9.0,
    skin: float = 2.0,
    host_min_box: float = 30.0,
    is_triclinic: bool = False,
    interpret: bool = False,
    spatial_order: str = "auto",
    cutoff_elec: float | None = None,
    split_coulomb_only_tiles: bool = False,
    predictive_skin: bool = False,
    atom_skin_class: jax.Array | None = None,
) -> MortonTilePairState:
    """MK-52 / MK-65: GPU spatial sort + O(N_tiles) tile-pair & O(N) bitmask rebuild."""
    single_in = positions.ndim == 2
    pos_b = positions[None, ...] if single_in else positions
    B, n_atoms, _ = pos_b.shape
    eff_tri = _infer_is_triclinic_tp(box, B, is_triclinic)
    q_b = jnp.broadcast_to(charges[None, :] if charges.ndim == 1 else charges, (B, n_atoms))
    sig_b = jnp.broadcast_to(sigmas[None, :] if sigmas.ndim == 1 else sigmas, (B, n_atoms))
    eps_b = jnp.broadcast_to(epsilons[None, :] if epsilons.ndim == 1 else epsilons, (B, n_atoms))
    msk_b = jnp.broadcast_to(atom_mask[None, :] if atom_mask.ndim == 1 else atom_mask, (B, n_atoms))
    safe_box = _normalize_tp_box_batch(box, B, jnp.float32, is_triclinic=eff_tri)

    n_act_eff = min(int(n_act), n_atoms)
    n_act_blocks = max(1, (n_act_eff + _NB_BLOCK_N - 1) // _NB_BLOCK_N)
    n_act_pad = n_act_blocks * _NB_BLOCK_N
    pad = n_act_pad - n_act_eff

    pos_f32 = pos_b[:, :n_act_eff, :].astype(jnp.float32)
    q_f32 = q_b[:, :n_act_eff].astype(jnp.float32)
    sig_f32 = sig_b[:, :n_act_eff].astype(jnp.float32)
    eps_f32 = eps_b[:, :n_act_eff].astype(jnp.float32)
    msk_bool = jnp.asarray(msk_b[:, :n_act_eff], dtype=jnp.bool_)
    if pad > 0:
        pos_f32 = jnp.pad(pos_f32, ((0, 0), (0, pad), (0, 0)))
        q_f32 = jnp.pad(q_f32, ((0, 0), (0, pad)))
        sig_f32 = jnp.pad(sig_f32, ((0, 0), (0, pad)), constant_values=1.0)
        eps_f32 = jnp.pad(eps_f32, ((0, 0), (0, pad)))
        msk_bool = jnp.pad(msk_bool, ((0, 0), (0, pad)), constant_values=False)

    cutoff_elec_f = float(cutoff) if cutoff_elec is None else float(cutoff_elec)
    split_eff = bool(split_coulomb_only_tiles)
    if split_eff and (not isinstance(eps_f32, jax.core.Tracer)):
        split_eff = bool(np.any(np.asarray(msk_bool) & (np.asarray(eps_f32) <= 0.0)))
    codes = _compute_spatial_sort_keys(
        pos_f32,
        safe_box,
        msk_bool,
        is_triclinic=eff_tri,
        spatial_order=spatial_order,
        eps_mask=eps_f32,
        split_coulomb_only=split_eff,
    )
    perm = jnp.argsort(codes, axis=-1).astype(jnp.int32)
    inv_perm = jnp.argsort(perm, axis=-1).astype(jnp.int32)

    pos_m = jnp.take_along_axis(pos_f32, perm[:, :, None], axis=1)
    q_m = jnp.take_along_axis(q_f32, perm, axis=1)
    sig_m = jnp.take_along_axis(sig_f32, perm, axis=1)
    eps_m = jnp.take_along_axis(eps_f32, perm, axis=1)
    mask_m = jnp.take_along_axis(msk_bool.astype(jnp.int32), perm, axis=1)

    center, half_ext, has_tile, sub_center, sub_half_ext, sub_has = _compute_tile_aabbs(
        pos_m, mask_m, safe_box, n_act_blocks, is_triclinic=eff_tri
    )
    q_center, q_half_ext, q_has = _compute_fixed_quarter_aabbs(
        pos_m, mask_m, safe_box, n_act_blocks, is_triclinic=eff_tri
    )
    r_eff = float(cutoff) + float(skin)
    r_eff_elec = float(cutoff_elec_f) + float(skin)
    tile_has_lj = _tile_has_lj_from_eps(eps_m, mask_m, n_act_blocks)
    tile_b = None
    if bool(predictive_skin):
        if atom_skin_class is None:
            cls_act = jnp.zeros((B, n_act_eff), dtype=jnp.int32)
        else:
            cls_in = jnp.asarray(atom_skin_class, dtype=jnp.int32)
            cls_b = jnp.broadcast_to(cls_in[None, :] if cls_in.ndim == 1 else cls_in, (B, n_atoms))
            cls_act = cls_b[:, :n_act_eff]
        if pad > 0:
            cls_act = jnp.pad(cls_act, ((0, 0), (0, pad)), constant_values=0)
        cls_m = jnp.take_along_axis(cls_act, perm, axis=1)
        tile_b = _tile_build_budget(cls_m, mask_m, n_act_blocks, float(skin))
    dual_kw = {
        "r_eff_elec": r_eff_elec,
        "tile_has_lj": tile_has_lj,
        "tile_b": tile_b,
        "cutoff_lj": float(cutoff),
        "cutoff_elec": cutoff_elec_f,
    }

    use_gpu = (not interpret) and (not in_export_context()) and _triton_gpu_available()
    if use_gpu:
        disc_out = _discover_pairs_gpu(
            B, n_act_blocks, max_pairs, center, half_ext, has_tile,
            sub_center, sub_half_ext, sub_has, safe_box, r_eff, host_min_box,
            is_triclinic=eff_tri, interpret=False,
            q_center=q_center, q_half_ext=q_half_ext, q_has=q_has,
            **dual_kw,
        )
        pair_ti, pair_tj, row_start, row_len, n_valid, pair_chunk_mask_q = disc_out
        stamp_out = _stamp_excl_bitmasks_gpu(
            B, n_act_blocks, max_pairs, n_act_pad, inv_perm, row_start, row_len, pair_tj, dedup_excl,
            pair_chunk_mask=pair_chunk_mask_q, interpret=False,
        )
        ef_bits, e14_bits, pair_chunk_mask = cast(
            "tuple[jax.Array, jax.Array, jax.Array]", stamp_out
        )
    elif (not in_export_context()) and (n_act_blocks >= 64):
        disc_out = _discover_pairs_gpu(
            B, n_act_blocks, max_pairs, center, half_ext, has_tile,
            sub_center, sub_half_ext, sub_has, safe_box, r_eff, host_min_box,
            is_triclinic=eff_tri, interpret=True,
            q_center=q_center, q_half_ext=q_half_ext, q_has=q_has,
            **dual_kw,
        )
        pair_ti, pair_tj, _row_start, _row_len, n_valid, pair_chunk_mask_q = disc_out
        ef_bits, e14_bits = _stamp_excl_bitmasks_jax(
            n_act_blocks, max_pairs, inv_perm, pair_ti, pair_tj, n_valid, dedup_excl
        )
        valid_pair = (
            (jnp.arange(max_pairs, dtype=jnp.int32)[None, :] < n_valid[:, None])
            & (pair_ti >= 0)
            & (pair_tj >= 0)
            & (pair_ti < n_act_blocks)
            & (pair_tj < n_act_blocks)
        )
        has_excl = valid_pair & jnp.any((ef_bits | e14_bits) != jnp.int32(0), axis=-1)
        pair_chunk_mask = pair_chunk_mask_q | jnp.where(
            has_excl, jnp.int32(CHUNK_MASK_HAS_EXCL), jnp.int32(0)
        )
    else:
        r_eff_pad = r_eff + 1e-3
        r_eff_elec_pad = r_eff_elec + 1e-3
        pair_ti, pair_tj, ef_bits, e14_bits, n_valid = _build_tile_pairs_jax_fallback(
            center, half_ext, has_tile, sub_center, sub_half_ext, sub_has,
            safe_box, inv_perm, dedup_excl, r_eff_pad * r_eff_pad, max_pairs,
            is_triclinic=eff_tri,
            tile_has_lj=tile_has_lj,
            r_eff_elec_sq=r_eff_elec_pad * r_eff_elec_pad,
            tile_b=tile_b,
            cutoff_lj=float(cutoff),
            cutoff_elec=cutoff_elec_f,
        )
        b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
        ti_safe = jnp.clip(pair_ti, 0, n_act_blocks - 1)
        tj_safe = jnp.clip(pair_tj, 0, n_act_blocks - 1)
        valid_pair = (
            (jnp.arange(max_pairs, dtype=jnp.int32)[None, :] < n_valid[:, None])
            & (pair_ti >= 0)
            & (pair_tj >= 0)
            & (pair_ti < n_act_blocks)
            & (pair_tj < n_act_blocks)
        )
        c_i = center[b_idx, ti_safe]
        h_i = half_ext[b_idx, ti_safe]
        qc_j = q_center[b_idx, tj_safe]
        qh_j = q_half_ext[b_idx, tj_safe]
        qhas_j = q_has[b_idx, tj_safe]
        if eff_tri:
            ax = safe_box[:, 0, 0][:, None, None]
            bx_t = safe_box[:, 1, 0][:, None, None]
            by = safe_box[:, 1, 1][:, None, None]
            cx_t = safe_box[:, 2, 0][:, None, None]
            cy_t = safe_box[:, 2, 1][:, None, None]
            cz = safe_box[:, 2, 2][:, None, None]
            inv_ax = 1.0 / jnp.maximum(ax, 1e-4)
            inv_by = 1.0 / jnp.maximum(by, 1e-4)
            inv_cz = 1.0 / jnp.maximum(cz, 1e-4)
            d0 = c_i[:, :, None, :] - qc_j
            hs = h_i[:, :, None, :] + qh_j
            q_d2 = _min_triclinic_aabb_gap_sq(
                d0[..., 0], d0[..., 1], d0[..., 2],
                hs[..., 0], hs[..., 1], hs[..., 2],
                ax, bx_t, by, cx_t, cy_t, cz, inv_ax, inv_by, inv_cz,
            )
        else:
            dc = jnp.abs(c_i[:, :, None, :] - qc_j)
            dc = jnp.minimum(dc, safe_box[:, None, None, :] - dc)
            gap = jnp.maximum(0.0, dc - (h_i[:, :, None, :] + qh_j))
            q_d2 = jnp.sum(gap * gap, axis=-1)
        pair_lj = (tile_has_lj[b_idx, ti_safe] > 0) & (tile_has_lj[b_idx, tj_safe] > 0)
        if tile_b is not None:
            r2_pair = _pair_r_eff_sq(
                pair_lj,
                (r_eff + 1e-3) * (r_eff + 1e-3),
                (r_eff_elec + 1e-3) * (r_eff_elec + 1e-3),
                tile_b[b_idx, ti_safe],
                tile_b[b_idx, tj_safe],
                float(cutoff),
                cutoff_elec_f,
            )
        else:
            r2_pair = jnp.where(
                pair_lj,
                jnp.asarray((r_eff + 1e-3) * (r_eff + 1e-3), dtype=jnp.float32),
                jnp.asarray((r_eff_elec + 1e-3) * (r_eff_elec + 1e-3), dtype=jnp.float32),
            )
        ck_active = valid_pair[:, :, None] & (qhas_j > 0) & (q_d2 < r2_pair[:, :, None])
        ck_bits = jnp.arange(_SUB_TILES, dtype=jnp.int32)[None, None, :]
        pair_chunk_mask = jnp.sum(
            jnp.where(ck_active, jnp.int32(1) << ck_bits, jnp.int32(0)),
            axis=-1,
            dtype=jnp.int32,
        )
        has_excl = valid_pair & jnp.any((ef_bits | e14_bits) != jnp.int32(0), axis=-1)
        pair_chunk_mask = pair_chunk_mask | jnp.where(
            has_excl, jnp.int32(CHUNK_MASK_HAS_EXCL), jnp.int32(0)
        )
        pair_chunk_mask = pair_chunk_mask | jnp.where(
            valid_pair & pair_lj, jnp.int32(CHUNK_MASK_HAS_LJ), jnp.int32(0)
        )

    sig_half_m = (0.5 * sig_m).astype(jnp.float32)
    sq_eps_m = jnp.sqrt(
        jnp.maximum(eps_m.astype(jnp.float32), jnp.asarray(0.0, dtype=jnp.float32))
    )

    return MortonTilePairState(
        perm=perm,
        inv_perm=inv_perm,
        q_m=q_m,
        sig_m=sig_m,
        eps_m=eps_m,
        mask_m=mask_m,
        pair_ti=pair_ti,
        pair_tj=pair_tj,
        excl_full_bits=ef_bits,
        excl_14_bits=e14_bits,
        n_valid_pairs=n_valid,
        ref_positions=pos_b,
        n_act=n_act_eff,
        n_act_blocks=n_act_blocks,
        max_pairs=max_pairs,
        pair_chunk_mask=pair_chunk_mask,
        sig_half_m=sig_half_m,
        sq_eps_m=sq_eps_m,
    )


def build_tile_pair_neighbor_list(  # noqa: PLR0913
    positions: jax.Array,
    box: jax.Array,
    *,
    charges: jax.Array | None = None,
    sigmas: jax.Array | None = None,
    epsilons: jax.Array | None = None,
    atom_mask: jax.Array | None = None,
    dedup_excl: DedupExclEdges | None = None,
    excl_indices: np.ndarray | jax.Array | None = None,
    excl_scales_vdw: np.ndarray | jax.Array | None = None,
    excl_scales_elec: np.ndarray | jax.Array | None = None,
    n_act: int | None = None,
    max_pairs: int | None = None,
    cutoff: float = 9.0,
    skin: float = 2.0,
    host_min_box: float | None = None,
    box_safety: float = 1.0,
    is_triclinic: bool = False,
    interpret: bool = False,
    spatial_order: str = "auto",
    cutoff_elec: float | None = None,
    split_coulomb_only_tiles: bool = False,
    predictive_skin: bool = False,
    atom_skin_class: jax.Array | None = None,
) -> MortonTilePairState:
    """Build an orthorhombic or reduced-triclinic 32x32 spatially sorted tile-pair neighbor list."""
    pos_b = positions[None, ...] if positions.ndim == 2 else positions
    B, n_atoms, _ = pos_b.shape
    eff_n_act = min(int(n_act) if n_act is not None else n_atoms, n_atoms)
    n_act_blocks = max(1, (eff_n_act + _NB_BLOCK_N - 1) // _NB_BLOCK_N)
    eff_max_pairs = (
        int(max_pairs)
        if max_pairs is not None
        else estimate_max_tile_pairs(
            n_act_blocks,
            cutoff=cutoff,
            skin=skin,
            box_safety=box_safety,
            split_coulomb_only_tiles=split_coulomb_only_tiles,
        )
    )
    eff_excl = (
        dedup_excl
        if dedup_excl is not None
        else precompute_dedup_excl_edges(
            excl_indices, excl_scales_vdw, excl_scales_elec, eff_n_act
        )
    )
    q_in = charges if charges is not None else jnp.zeros((B, n_atoms), dtype=jnp.float32)
    s_in = sigmas if sigmas is not None else jnp.ones((B, n_atoms), dtype=jnp.float32)
    e_in = epsilons if epsilons is not None else jnp.zeros((B, n_atoms), dtype=jnp.float32)
    m_in = atom_mask if atom_mask is not None else jnp.ones((B, n_atoms), dtype=jnp.bool_)
    if host_min_box is not None:
        eff_min_box = float(host_min_box)
    elif not isinstance(box, jax.core.Tracer):
        bx_np = np.asarray(box, dtype=np.float64)
        if bx_np.ndim == 3 and bx_np.shape[-2:] == (3, 3):
            eff_min_box = float(np.min(np.diagonal(bx_np, axis1=-2, axis2=-1)))
        elif bx_np.ndim == 2 and bx_np.shape == (3, 3) and (is_triclinic or B != 3):
            eff_min_box = float(np.min(np.diag(bx_np)))
        else:
            eff_min_box = float(np.min(bx_np))
    else:
        eff_min_box = 30.0
    return pallas_build_morton_tile_pairs_gpu(
        positions,
        q_in,
        s_in,
        e_in,
        m_in,
        box,
        eff_excl,
        n_act=eff_n_act,
        max_pairs=eff_max_pairs,
        cutoff=cutoff,
        skin=skin,
        host_min_box=eff_min_box,
        is_triclinic=is_triclinic,
        interpret=interpret,
        spatial_order=spatial_order,
        cutoff_elec=cutoff_elec,
        split_coulomb_only_tiles=split_coulomb_only_tiles,
        predictive_skin=predictive_skin,
        atom_skin_class=atom_skin_class,
    )


def update_tile_pair_neighbor_list_if_needed(  # noqa: PLR0913
    positions: jax.Array,
    box: jax.Array,
    tile_state: MortonTilePairState,
    *,
    charges: jax.Array | None = None,
    sigmas: jax.Array | None = None,
    epsilons: jax.Array | None = None,
    atom_mask: jax.Array | None = None,
    dedup_excl: DedupExclEdges | None = None,
    excl_indices: np.ndarray | jax.Array | None = None,
    excl_scales_vdw: np.ndarray | jax.Array | None = None,
    excl_scales_elec: np.ndarray | jax.Array | None = None,
    cutoff: float = 9.0,
    skin: float = 2.0,
    host_min_box: float | None = None,
    is_triclinic: bool = False,
    interpret: bool = False,
    spatial_order: str = "auto",
    cutoff_elec: float | None = None,
    split_coulomb_only_tiles: bool = False,
    predictive_skin: bool = False,
    atom_skin_class: jax.Array | None = None,
) -> tuple[MortonTilePairState, jax.Array]:
    """Rebuild ``tile_state`` via ``jax.lax.cond`` when max MIC atom displacement exceeds ``0.5 * skin``."""
    single_in = positions.ndim == 2
    pos_b = positions[None, ...] if single_in else positions
    B, n_atoms, _ = pos_b.shape
    eff_tri = _infer_is_triclinic_tp(box, B, is_triclinic)
    eff_n_act = tile_state.n_act
    safe_box = _normalize_tp_box_batch(box, B, jnp.float32, is_triclinic=eff_tri)
    m_in = atom_mask if atom_mask is not None else jnp.ones((B, n_atoms), dtype=jnp.bool_)
    msk_b = jnp.broadcast_to(m_in[None, :] if m_in.ndim == 1 else m_in, (B, n_atoms))

    dr = pos_b[:, :eff_n_act, :].astype(jnp.float32) - tile_state.ref_positions[:, :eff_n_act, :].astype(jnp.float32)
    if eff_tri:
        dr = _seq_mic_triclinic_batch(dr, safe_box)
    else:
        bx_f = safe_box[:, None, :]
        dr = dr - bx_f * jnp.round(dr / bx_f)
    dr_sq = jnp.where(msk_b[:, :eff_n_act], jnp.sum(dr * dr, axis=-1), jnp.float32(0.0))
    thresh_sq = jnp.float32((0.5 * float(skin)) ** 2)
    need_rebuild = jnp.any(jnp.max(dr_sq, axis=-1) > thresh_sq)

    eff_excl = (
        dedup_excl
        if dedup_excl is not None
        else precompute_dedup_excl_edges(
            excl_indices, excl_scales_vdw, excl_scales_elec, eff_n_act
        )
    )
    q_in = charges if charges is not None else jnp.zeros((B, n_atoms), dtype=jnp.float32)
    s_in = sigmas if sigmas is not None else jnp.ones((B, n_atoms), dtype=jnp.float32)
    e_in = epsilons if epsilons is not None else jnp.zeros((B, n_atoms), dtype=jnp.float32)
    if host_min_box is not None:
        eff_min_box = float(host_min_box)
    elif not isinstance(box, jax.core.Tracer):
        bx_np = np.asarray(box, dtype=np.float64)
        if bx_np.ndim == 3 and bx_np.shape[-2:] == (3, 3):
            eff_min_box = float(np.min(np.diagonal(bx_np, axis1=-2, axis2=-1)))
        elif bx_np.ndim == 2 and bx_np.shape == (3, 3) and (eff_tri or B != 3):
            eff_min_box = float(np.min(np.diag(bx_np)))
        else:
            eff_min_box = float(np.min(bx_np))
    else:
        eff_min_box = 30.0

    def _rebuild(_: None) -> MortonTilePairState:
        return pallas_build_morton_tile_pairs_gpu(
            positions,
            q_in,
            s_in,
            e_in,
            m_in,
            box,
            eff_excl,
            n_act=eff_n_act,
            max_pairs=tile_state.max_pairs,
            cutoff=cutoff,
            skin=skin,
            host_min_box=eff_min_box,
            is_triclinic=eff_tri,
            interpret=interpret,
            spatial_order=spatial_order,
            cutoff_elec=cutoff_elec,
            split_coulomb_only_tiles=split_coulomb_only_tiles,
            predictive_skin=predictive_skin,
            atom_skin_class=atom_skin_class,
        )

    new_state = jax.lax.cond(need_rebuild, _rebuild, lambda _: tile_state, None)
    return new_state, need_rebuild


class FusedBondedBuffers(NamedTuple):
    """Pre-flattened SoA bonded topology & parameter buffers with MK-64 stride=0 deduplication."""

    b_i: jax.Array
    b_j: jax.Array
    b_r0: jax.Array
    b_k: jax.Array
    b_msk: jax.Array
    B_real: int
    s_bi: int
    s_bp: int
    s_bm: int
    a_i: jax.Array
    a_j: jax.Array
    a_k: jax.Array
    a_th0: jax.Array
    a_kval: jax.Array
    a_msk: jax.Array
    A_real: int
    s_ai: int
    s_ap: int
    s_am: int
    d_i: jax.Array
    d_j: jax.Array
    d_k: jax.Array
    d_l: jax.Array
    d_p0: jax.Array
    d_p1: jax.Array
    d_p2: jax.Array
    d_msk: jax.Array
    D_real: int
    s_di: int
    s_dp: int
    s_dm: int
    h_i: jax.Array
    h_j: jax.Array
    h_k: jax.Array
    h_l: jax.Array
    h_kval: jax.Array
    h_phi0: jax.Array
    h_msk: jax.Array
    H_real: int
    s_hi: int
    s_hp: int
    s_hm: int
    e_i: jax.Array
    e_j: jax.Array
    e_sig: jax.Array
    e_eps: jax.Array
    e_qp: jax.Array
    e_msk: jax.Array
    E_real: int
    s_ep: int
    s_es: int
    s_ee: int
    s_eq: int
    s_em: int
    c_0: jax.Array
    c_1: jax.Array
    c_2: jax.Array
    c_3: jax.Array
    c_4: jax.Array
    c_midx: jax.Array
    c_coeffs: jax.Array
    c_msk: jax.Array
    C_real: int
    G_cmap: int
    N_maps: int
    s_ct: int
    s_cmi: int
    s_cc: int
    s_cm: int


_FUSED_BONDED_STATIC_FIELDS: frozenset[str] = frozenset({
    "B_real", "s_bi", "s_bp", "s_bm",
    "A_real", "s_ai", "s_ap", "s_am",
    "D_real", "s_di", "s_dp", "s_dm",
    "H_real", "s_hi", "s_hp", "s_hm",
    "E_real", "s_ep", "s_es", "s_ee", "s_eq", "s_em",
    "C_real", "G_cmap", "N_maps", "s_ct", "s_cmi", "s_cc", "s_cm",
})
_FUSED_BONDED_STATIC_IDX: tuple[int, ...] = tuple(
    i for i, name in enumerate(FusedBondedBuffers._fields) if name in _FUSED_BONDED_STATIC_FIELDS
)
_FUSED_BONDED_ARRAY_IDX: tuple[int, ...] = tuple(
    i for i, name in enumerate(FusedBondedBuffers._fields) if name not in _FUSED_BONDED_STATIC_FIELDS
)


def _fused_bonded_flatten(buf: FusedBondedBuffers) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    children = tuple(buf[i] for i in _FUSED_BONDED_ARRAY_IDX)
    aux = tuple(buf[i] for i in _FUSED_BONDED_STATIC_IDX)
    return children, aux


def _fused_bonded_unflatten(aux: tuple[Any, ...], children: tuple[Any, ...]) -> FusedBondedBuffers:
    vals: list[Any] = [None] * len(FusedBondedBuffers._fields)
    for pos, val in zip(_FUSED_BONDED_ARRAY_IDX, children, strict=True):
        vals[pos] = val
    for pos, val in zip(_FUSED_BONDED_STATIC_IDX, aux, strict=True):
        vals[pos] = val
    return FusedBondedBuffers(*vals)


jax.tree_util.register_pytree_node(
    FusedBondedBuffers, _fused_bonded_flatten, _fused_bonded_unflatten
)


def _prep_term(arr: jax.Array | None, base_ndim: int, B: int, dtype) -> tuple[jax.Array, int, int]:
    """Normalize an optional bonded array to ``(1_or_B, K, ...)`` with stride ``0`` or ``K``."""
    if arr is None:
        z = jnp.zeros((1, 1), dtype=dtype)
        return z, 0, 0
    a = jnp.asarray(arr, dtype=dtype)
    if a.shape[1 if a.ndim > base_ndim else 0] == 0:
        z = jnp.zeros((1, 1), dtype=dtype)
        return z, 0, 0
    batched = a.ndim > base_ndim
    if not batched:
        a = a[None, ...]
    k_len = int(a.shape[1])
    stride = k_len if (batched and int(a.shape[0]) == B and B > 1) else 0
    if stride == 0 and int(a.shape[0]) > 1:
        a = a[:1]
    return a, k_len, stride


def _cat_bonded_pair(
    a0: jax.Array, a1: jax.Array, base_ndim: int, B: int, cat_ax: int
) -> jax.Array:
    """Concatenate two bonded arrays, broadcasting any unbatched partner when the other is batched."""
    if a0.ndim == base_ndim and a1.ndim == base_ndim:
        return jnp.concatenate([a0, a1], axis=cat_ax)
    b_dim = max(
        1,
        int(B),
        int(a0.shape[0]) if a0.ndim > base_ndim else 1,
        int(a1.shape[0]) if a1.ndim > base_ndim else 1,
    )
    if a0.ndim == base_ndim:
        a0 = jnp.broadcast_to(a0[None, ...], (b_dim, *a0.shape))
    elif int(a0.shape[0]) == 1 and b_dim > 1:
        a0 = jnp.broadcast_to(a0, (b_dim, *a0.shape[1:]))
    if a1.ndim == base_ndim:
        a1 = jnp.broadcast_to(a1[None, ...], (b_dim, *a1.shape))
    elif int(a1.shape[0]) == 1 and b_dim > 1:
        a1 = jnp.broadcast_to(a1, (b_dim, *a1.shape[1:]))
    return jnp.concatenate([a0, a1], axis=cat_ax)


def prepare_fused_bonded_buffers(  # noqa: PLR0913
    B: int,
    *,
    bonds: jax.Array | None = None,
    bond_params: jax.Array | None = None,
    bond_mask: jax.Array | None = None,
    urey_bradley_bonds: jax.Array | None = None,
    urey_bradley_params: jax.Array | None = None,
    urey_bradley_mask: jax.Array | None = None,
    angles: jax.Array | None = None,
    angle_params: jax.Array | None = None,
    angle_mask: jax.Array | None = None,
    dihedrals: jax.Array | None = None,
    dihedral_params: jax.Array | None = None,
    dihedral_mask: jax.Array | None = None,
    impropers: jax.Array | None = None,
    improper_params: jax.Array | None = None,
    improper_mask: jax.Array | None = None,
    improper_is_harmonic: bool = False,
    exception_pairs: jax.Array | None = None,
    exception_sigmas: jax.Array | None = None,
    exception_epsilons: jax.Array | None = None,
    exception_chargeprods: jax.Array | None = None,
    exception_mask: jax.Array | None = None,
    cmap_torsions: jax.Array | None = None,
    cmap_indices: jax.Array | None = None,
    cmap_coeffs: jax.Array | None = None,
    cmap_mask: jax.Array | None = None,
) -> FusedBondedBuffers:
    """Pack all 6 bonded groups into flat f32/i32 SoA buffers with MK-64 stride=0 deduplication."""
    zi = jnp.zeros((1,), dtype=jnp.int32)
    zf = jnp.zeros((1,), dtype=jnp.float32)

    # Merge Urey-Bradley 1-3 harmonic pairs into 2-body bonds
    if urey_bradley_bonds is not None and jnp.asarray(urey_bradley_bonds).size > 0:
        ub_idx = jnp.asarray(urey_bradley_bonds, dtype=jnp.int32)
        if ub_idx.shape[-1] == 3:
            ub_idx = ub_idx[..., [0, 2]]
        ub_prm = jnp.asarray(urey_bradley_params, dtype=jnp.float32)
        ub_msk = (
            jnp.asarray(urey_bradley_mask, dtype=jnp.float32)
            if urey_bradley_mask is not None
            else jnp.ones(ub_idx.shape[:-1], dtype=jnp.float32)
        )
        if bonds is not None and jnp.asarray(bonds).size > 0:
            b_idx_0 = jnp.asarray(bonds, dtype=jnp.int32)
            b_prm_0 = jnp.asarray(bond_params, dtype=jnp.float32)
            b_msk_0 = (
                jnp.asarray(bond_mask, dtype=jnp.float32)
                if bond_mask is not None
                else jnp.ones(b_idx_0.shape[:-1], dtype=jnp.float32)
            )
            bonds = _cat_bonded_pair(b_idx_0, ub_idx, 2, B, -2)
            bond_params = _cat_bonded_pair(b_prm_0, ub_prm, 2, B, -2)
            bond_mask = _cat_bonded_pair(b_msk_0, ub_msk, 1, B, -1)
        else:
            bonds, bond_params, bond_mask = ub_idx, ub_prm, ub_msk

    # Normalize 4-column periodic dihedral/improper params (..., 4) -> (..., :3) before concatenation
    if dihedral_params is not None and jnp.asarray(dihedral_params).ndim >= 2 and jnp.asarray(dihedral_params).shape[-1] > 3:
        dihedral_params = jnp.asarray(dihedral_params, dtype=jnp.float32)[..., :3]
    if (
        not improper_is_harmonic
        and improper_params is not None
        and jnp.asarray(improper_params).ndim >= 2
        and jnp.asarray(improper_params).shape[-1] > 3
    ):
        improper_params = jnp.asarray(improper_params, dtype=jnp.float32)[..., :3]

    # Split periodic vs harmonic impropers
    if impropers is not None and jnp.asarray(impropers).size > 0:
        if improper_is_harmonic:
            harm_idx, harm_prm, harm_msk = impropers, improper_params, improper_mask
        else:
            imp_i = jnp.asarray(impropers, dtype=jnp.int32)
            imp_p = jnp.asarray(improper_params, dtype=jnp.float32)
            imp_m = (
                jnp.asarray(improper_mask, dtype=jnp.float32)
                if improper_mask is not None
                else jnp.ones(imp_i.shape[:-1], dtype=jnp.float32)
            )
            if dihedrals is not None and jnp.asarray(dihedrals).size > 0:
                d_i0 = jnp.asarray(dihedrals, dtype=jnp.int32)
                d_p0 = jnp.asarray(dihedral_params, dtype=jnp.float32)
                d_m0 = (
                    jnp.asarray(dihedral_mask, dtype=jnp.float32)
                    if dihedral_mask is not None
                    else jnp.ones(d_i0.shape[:-1], dtype=jnp.float32)
                )
                dihedrals = _cat_bonded_pair(d_i0, imp_i, 2, B, -2)
                dihedral_params = _cat_bonded_pair(d_p0, imp_p, 2, B, -2)
                dihedral_mask = _cat_bonded_pair(d_m0, imp_m, 1, B, -1)
            else:
                dihedrals, dihedral_params, dihedral_mask = imp_i, imp_p, imp_m
            harm_idx = harm_prm = harm_msk = None
    else:
        harm_idx = harm_prm = harm_msk = None

    bi_a, B_real, s_bi = _prep_term(bonds, 2, B, jnp.int32)
    bp_a, _, s_bp = _prep_term(bond_params, 2, B, jnp.float32)
    bm_a, _, s_bm = _prep_term(
        bond_mask if bond_mask is not None else (jnp.ones(bi_a.shape[:2], jnp.float32)[0] if B_real > 0 else None),
        1, B, jnp.float32,
    )
    if B_real > 0 and not isinstance(bm_a, jax.core.Tracer) and float(np.max(np.asarray(bm_a))) <= 0.0:
        B_real = 0

    ai_a, A_real, s_ai = _prep_term(angles, 2, B, jnp.int32)
    ap_a, _, s_ap = _prep_term(angle_params, 2, B, jnp.float32)
    am_a, _, s_am = _prep_term(
        angle_mask if angle_mask is not None else (jnp.ones(ai_a.shape[:2], jnp.float32)[0] if A_real > 0 else None),
        1, B, jnp.float32,
    )
    if A_real > 0 and not isinstance(am_a, jax.core.Tracer) and float(np.max(np.asarray(am_a))) <= 0.0:
        A_real = 0

    di_a, D_real, s_di = _prep_term(dihedrals, 2, B, jnp.int32)
    dp_a, _, s_dp = _prep_term(dihedral_params, 2, B, jnp.float32)
    dm_a, _, s_dm = _prep_term(
        dihedral_mask if dihedral_mask is not None else (jnp.ones(di_a.shape[:2], jnp.float32)[0] if D_real > 0 else None),
        1, B, jnp.float32,
    )
    if D_real > 0 and not isinstance(dm_a, jax.core.Tracer) and float(np.max(np.asarray(dm_a))) <= 0.0:
        D_real = 0

    hi_a, H_real, s_hi = _prep_term(harm_idx, 2, B, jnp.int32)
    hp_a, _, s_hp = _prep_term(harm_prm, 2, B, jnp.float32)
    hm_a, _, s_hm = _prep_term(
        harm_msk if harm_msk is not None else (jnp.ones(hi_a.shape[:2], jnp.float32)[0] if H_real > 0 else None),
        1, B, jnp.float32,
    )
    if H_real > 0 and not isinstance(hm_a, jax.core.Tracer) and float(np.max(np.asarray(hm_a))) <= 0.0:
        H_real = 0

    ep_a, E_real, s_ep = _prep_term(exception_pairs, 2, B, jnp.int32)
    es_a, _, s_es = _prep_term(exception_sigmas, 1, B, jnp.float32)
    ee_a, _, s_ee = _prep_term(exception_epsilons, 1, B, jnp.float32)
    eq_a, _, s_eq = _prep_term(exception_chargeprods, 1, B, jnp.float32)
    em_a, _, s_em = _prep_term(
        exception_mask if exception_mask is not None else (jnp.ones(ep_a.shape[:2], jnp.float32)[0] if E_real > 0 else None),
        1, B, jnp.float32,
    )
    if E_real > 0 and not isinstance(em_a, jax.core.Tracer) and float(np.max(np.asarray(em_a))) <= 0.0:
        E_real = 0

    if cmap_torsions is not None and cmap_coeffs is not None and jnp.asarray(cmap_torsions).size > 0 and jnp.asarray(cmap_coeffs).size > 0:
        ct_raw = jnp.asarray(cmap_torsions, dtype=jnp.int32)
        if ct_raw.shape[-1] == 8:
            ct_raw = ct_raw[..., [0, 1, 2, 3, 7]]
        ct_a, C_real, s_ct = _prep_term(ct_raw, 2, B, jnp.int32)
        cmi_a, _, s_cmi = _prep_term(cmap_indices, 1, B, jnp.int32)
        cm_a, _, s_cm = _prep_term(
            cmap_mask if cmap_mask is not None else jnp.ones(ct_raw.shape[:-1], jnp.float32),
            1, B, jnp.float32,
        )
        cc_raw = jnp.asarray(cmap_coeffs, dtype=jnp.float32)
        cc_b = cc_raw if cc_raw.ndim == 5 else cc_raw[None, ...]
        N_maps, G_cmap = int(cc_b.shape[1]), int(cc_b.shape[2])
        s_cc = int(N_maps * G_cmap * G_cmap * 16) if (cc_raw.ndim == 5 and int(cc_b.shape[0]) == B and B > 1) else 0
        if s_cc == 0 and int(cc_b.shape[0]) > 1:
            cc_b = cc_b[:1]
        if not isinstance(cm_a, jax.core.Tracer) and float(np.max(np.asarray(cm_a))) <= 0.0:
            C_real = 0
    else:
        ct_a = cmi_a = cm_a = cc_b = None
        C_real = G_cmap = N_maps = s_ct = s_cmi = s_cc = s_cm = 0
        G_cmap, N_maps = 24, 1

    return FusedBondedBuffers(
        b_i=bi_a[..., 0].reshape(-1) if B_real > 0 else zi,
        b_j=bi_a[..., 1].reshape(-1) if B_real > 0 else zi,
        b_r0=bp_a[..., 0].reshape(-1) if B_real > 0 else zf,
        b_k=bp_a[..., 1].reshape(-1) if B_real > 0 else zf,
        b_msk=bm_a.reshape(-1) if B_real > 0 else zf,
        B_real=B_real, s_bi=s_bi, s_bp=s_bp, s_bm=s_bm,
        a_i=ai_a[..., 0].reshape(-1) if A_real > 0 else zi,
        a_j=ai_a[..., 1].reshape(-1) if A_real > 0 else zi,
        a_k=ai_a[..., 2].reshape(-1) if A_real > 0 else zi,
        a_th0=ap_a[..., 0].reshape(-1) if A_real > 0 else zf,
        a_kval=ap_a[..., 1].reshape(-1) if A_real > 0 else zf,
        a_msk=am_a.reshape(-1) if A_real > 0 else zf,
        A_real=A_real, s_ai=s_ai, s_ap=s_ap, s_am=s_am,
        d_i=di_a[..., 0].reshape(-1) if D_real > 0 else zi,
        d_j=di_a[..., 1].reshape(-1) if D_real > 0 else zi,
        d_k=di_a[..., 2].reshape(-1) if D_real > 0 else zi,
        d_l=di_a[..., 3].reshape(-1) if D_real > 0 else zi,
        d_p0=dp_a[..., 0].reshape(-1) if D_real > 0 else zf,
        d_p1=dp_a[..., 1].reshape(-1) if D_real > 0 else zf,
        d_p2=dp_a[..., 2].reshape(-1) if D_real > 0 else zf,
        d_msk=dm_a.reshape(-1) if D_real > 0 else zf,
        D_real=D_real, s_di=s_di, s_dp=s_dp, s_dm=s_dm,
        h_i=hi_a[..., 0].reshape(-1) if H_real > 0 else zi,
        h_j=hi_a[..., 1].reshape(-1) if H_real > 0 else zi,
        h_k=hi_a[..., 2].reshape(-1) if H_real > 0 else zi,
        h_l=hi_a[..., 3].reshape(-1) if H_real > 0 else zi,
        h_kval=hp_a[..., 0].reshape(-1) if H_real > 0 else zf,
        h_phi0=hp_a[..., 1].reshape(-1) if H_real > 0 else zf,
        h_msk=hm_a.reshape(-1) if H_real > 0 else zf,
        H_real=H_real, s_hi=s_hi, s_hp=s_hp, s_hm=s_hm,
        e_i=ep_a[..., 0].reshape(-1) if E_real > 0 else zi,
        e_j=ep_a[..., 1].reshape(-1) if E_real > 0 else zi,
        e_sig=es_a.reshape(-1) if E_real > 0 else zf,
        e_eps=ee_a.reshape(-1) if E_real > 0 else zf,
        e_qp=eq_a.reshape(-1) if E_real > 0 else zf,
        e_msk=em_a.reshape(-1) if E_real > 0 else zf,
        E_real=E_real, s_ep=s_ep, s_es=s_es, s_ee=s_ee, s_eq=s_eq, s_em=s_em,
        c_0=ct_a[..., 0].reshape(-1) if C_real > 0 and ct_a is not None else zi,
        c_1=ct_a[..., 1].reshape(-1) if C_real > 0 and ct_a is not None else zi,
        c_2=ct_a[..., 2].reshape(-1) if C_real > 0 and ct_a is not None else zi,
        c_3=ct_a[..., 3].reshape(-1) if C_real > 0 and ct_a is not None else zi,
        c_4=ct_a[..., 4].reshape(-1) if C_real > 0 and ct_a is not None else zi,
        c_midx=cmi_a.reshape(-1) if C_real > 0 and cmi_a is not None else zi,
        c_coeffs=cc_b.reshape(-1) if C_real > 0 and cc_b is not None else zf,
        c_msk=cm_a.reshape(-1) if C_real > 0 and cm_a is not None else zf,
        C_real=C_real, G_cmap=G_cmap, N_maps=N_maps, s_ct=s_ct, s_cmi=s_cmi, s_cc=s_cc, s_cm=s_cm,
    )


def _pallas_bonded_and_tile_pairs_soa(  # noqa: PLR0913
    B: int,
    px_m: jax.Array,
    py_m: jax.Array,
    pz_m: jax.Array,
    q_m: jax.Array,
    sig_m: jax.Array,
    eps_m: jax.Array,
    mask_m: jax.Array,
    inv_perm_flat: jax.Array,
    tp_i_flat: jax.Array,
    tp_j_flat: jax.Array,
    ef_flat: jax.Array,
    e14_flat: jax.Array,
    n_valid_flat: jax.Array,
    box_flat: jax.Array,
    lam_flat: jax.Array,
    bonded: FusedBondedBuffers,
    *,
    n_act: int,
    n_act_blocks: int,
    max_pairs: int,
    pme_alpha: float = 0.0,
    cutoff: float = 9.0,
    rf_dielectric: float | None = None,
    coulomb_constant: float = COULOMB_CONSTANT,
    lj_switch_width: float = 0.0,
    softcore_alpha: float = 0.5,
    softcore_exponent: int = 2,
    include_pme_excl_erf: bool = False,
    lj_combining_rule: str = "lorentz_berthelot",
    lj_pme_alpha: float = 0.0,
    include_ljpme_excl: bool = False,
    scale_14_vdw: float = 0.5,
    scale_14_elec: float = 1.0 / 1.2,
    dist_eps: float = 1e-10,
    b0_is_ji: bool = True,
    angle_regularization_mode: str = "regularized_cos",
    cmap_first_is_psi: bool = True,
    tp_group: int | None = None,
    compute_energy: bool = False,
    deterministic_forces: bool = False,
    separate_bonded_kernel: bool = True,
    is_triclinic: bool = False,
    is_unit_lam: bool = False,
    interpret: bool | None = None,
    pair_chunk_mask: jax.Array | None = None,
    electrostatic_splitting: str = "ewald",
    sig_eff_m_pre: jax.Array | None = None,
    sq_eps_m_pre: jax.Array | None = None,
    backend: str = "auto",
    cutoff_elec: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """MK-65/71 + v3.7/v3.8/v3.9: Morton 32x32 tile-pairs + 6 bonded CTA groups (ortho/triclinic, LB/geometric, SPME/Prolate/RF/LJ-PME, 2^20 det planes)."""
    comb_rule = _normalize_lj_combining_rule(lj_combining_rule)
    is_geom = comb_rule == "geometric"
    splitting_norm = _normalize_electrostatic_splitting(electrostatic_splitting)
    is_prolate_p1 = splitting_norm == "prolate_p1"
    eff_tri = bool(is_triclinic)
    unit_lam = bool(is_unit_lam) or (
        (not isinstance(lam_flat, jax.core.Tracer))
        and int(lam_flat.size) > 0
        and bool(np.all(np.asarray(lam_flat) == 1.0))
    )
    lj_alpha_f = float(lj_pme_alpha)
    has_ljpme = lj_alpha_f > 0.0
    inc_ljpme_ex = bool(include_ljpme_excl)
    has_fin_cut = float(cutoff) < 1.0e15
    cutoff_elec_f = _eff_cutoff_elec(cutoff, cutoff_elec)
    if is_prolate_p1 and (cutoff_elec_f <= 0.0 or not has_fin_cut):
        raise ValueError(
            f"electrostatic_splitting='prolate_p1' requires a finite positive cutoff, got {cutoff!r}."
        )
    l6_rc_f = _ewald_p6_lr_host(lj_alpha_f, float(cutoff) * float(cutoff)) if (has_ljpme and has_fin_cut) else 0.0
    keep_excl = bool(include_pme_excl_erf) or (has_ljpme and inc_ljpme_ex)
    interpret = ((not _triton_gpu_available()) if interpret is None else bool(interpret)) or in_export_context()
    det_f = bool(deterministic_forces)
    sep_b = bool(separate_bonded_kernel)
    in_exp = in_export_context()
    dtype = jnp.float64 if (interpret and (not det_f) and px_m.dtype == jnp.float64) else jnp.float32
    if dtype == jnp.float64:
        px_m = px_m.astype(dtype)
        py_m = py_m.astype(dtype)
        pz_m = pz_m.astype(dtype)
        q_m = q_m.astype(dtype)
        sig_m = sig_m.astype(dtype)
        eps_m = eps_m.astype(dtype)
        box_flat = box_flat.astype(dtype)
        lam_flat = lam_flat.astype(dtype)
    has_chunk_mask = pair_chunk_mask is not None
    cmask_flat = (
        pair_chunk_mask.reshape(B * max_pairs).astype(jnp.int32)
        if pair_chunk_mask is not None
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    if not has_ljpme:
        if (
            (not is_geom)
            and dtype == jnp.float32
            and sig_eff_m_pre is not None
            and sq_eps_m_pre is not None
        ):
            sig_eff_m = sig_eff_m_pre.astype(jnp.float32).reshape(-1)
            sq_eps_m = sq_eps_m_pre.astype(jnp.float32).reshape(-1)
        else:
            sig_eff_m = (
                jnp.sqrt(jnp.maximum(sig_m.astype(dtype), jnp.asarray(0.0, dtype=dtype)))
                if is_geom
                else (jnp.asarray(0.5, dtype=dtype) * sig_m.astype(dtype))
            )
            sq_eps_m = jnp.sqrt(jnp.maximum(eps_m.astype(dtype), jnp.asarray(0.0, dtype=dtype)))
    else:
        sig_eff_m = sig_m
        sq_eps_m = eps_m
    n_act_pad = n_act_blocks * _NB_BLOCK_N
    if tp_group is not None:
        eff_tp_group = max(1, int(tp_group))
    else:
        tot_cap = B * max_pairs
        if tot_cap >= 262144:
            eff_tp_group = 16
        elif tot_cap >= 32768:
            eff_tp_group = 8
        else:
            eff_tp_group = 4
    n_tp_blocks = max(1, (max_pairs + eff_tp_group - 1) // eff_tp_group)

    n_blk_b = (bonded.B_real + _BLOCK_B - 1) // _BLOCK_B if bonded.B_real > 0 else 0
    n_blk_a = (bonded.A_real + _BLOCK_B - 1) // _BLOCK_B if bonded.A_real > 0 else 0
    n_blk_d = (bonded.D_real + _BLOCK_B - 1) // _BLOCK_B if bonded.D_real > 0 else 0
    n_blk_h = (bonded.H_real + _BLOCK_B - 1) // _BLOCK_B if bonded.H_real > 0 else 0
    n_blk_e = (bonded.E_real + _BLOCK_B - 1) // _BLOCK_B if bonded.E_real > 0 else 0
    n_blk_c = (bonded.C_real + _BLOCK_B - 1) // _BLOCK_B if bonded.C_real > 0 else 0
    o_b0, o_b1 = 0, n_blk_b
    o_a0, o_a1 = o_b1, o_b1 + n_blk_a
    o_d0, o_d1 = o_a1, o_a1 + n_blk_d
    o_h0, o_h1 = o_d1, o_d1 + n_blk_h
    o_e0, o_e1 = o_h1, o_h1 + n_blk_e
    o_c0, o_c1 = o_e1, o_e1 + n_blk_c
    total_bonded_blocks = o_c1
    total_blocks = n_tp_blocks + total_bonded_blocks
    max_atom = max(n_act - 1, 0)

    s_q = n_act_pad if int(q_m.size) == B * n_act_pad and B > 1 else (n_act_pad if B == 1 else 0)
    s_sig = n_act_pad if int(sig_eff_m.size) == B * n_act_pad and B > 1 else (n_act_pad if B == 1 else 0)
    s_eps = n_act_pad if int(sq_eps_m.size) == B * n_act_pad and B > 1 else (n_act_pad if B == 1 else 0)
    s_msk = n_act_pad if int(mask_m.size) == B * n_act_pad and B > 1 else (n_act_pad if B == 1 else 0)
    s_inv = n_act_pad if int(inv_perm_flat.size) == B * n_act_pad and B > 1 else (n_act_pad if B == 1 else 0)
    box_elems = 9 if eff_tri else 3
    s_box = box_elems if int(box_flat.size) >= B * box_elems and B > 1 else (box_elems if B == 1 else 0)
    s_lam = 1 if int(lam_flat.size) == B and B > 1 else 0
    has_rf = (not is_prolate_p1) and (pme_alpha <= 0.0) and (rf_dielectric is not None)
    k_rf_f, c_rf_f = reaction_field_k_c(cutoff, rf_dielectric) if has_rf and rf_dielectric is not None else (0.0, 0.0)

    def _eval_tp_cta(  # noqa: PLR0913
        tp_pid: jax.Array,
        b_id: jax.Array,
        px_r: Any, py_r: Any, pz_r: Any,
        q_r: Any, sig_r: Any, eps_r: Any, msk_r: Any,
        tpi_r: Any, tpj_r: Any, ef_r: Any, e14_r: Any, nval_r: Any,
        box_r: Any, lam_r: Any, cmask_r: Any,
        f_out_refs: tuple[Any, ...],
    ) -> jax.Array:
        pos_base = b_id * n_act_pad
        f_base = b_id * n_act_pad
        z_idx = jnp.zeros((1,), dtype=jnp.int32)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        four = jnp.asarray(4.0, dtype=dtype)
        if eff_tri:
            bx = _pl_load(box_r, (b_id * s_box + z_idx,))[0]
            bx_t = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 3, dtype=jnp.int32),))[0]
            by = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 4, dtype=jnp.int32),))[0]
            cx_t = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 6, dtype=jnp.int32),))[0]
            cy_t = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 7, dtype=jnp.int32),))[0]
            bz = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 8, dtype=jnp.int32),))[0]
        else:
            bx = _pl_load(box_r, (b_id * s_box + z_idx,))[0]
            by = _pl_load(box_r, (b_id * s_box + jnp.ones((1,), dtype=jnp.int32),))[0]
            bz = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 2, dtype=jnp.int32),))[0]
            bx_t = cx_t = cy_t = zero
        lam_v = one if unit_lam else _pl_load(lam_r, (b_id * s_lam + z_idx,))[0]
        p0 = tp_pid * eff_tp_group
        n_val_b = _pl_load(nval_r, (b_id + z_idx,))[0]

        def _active_group(_):
            inv_bx = one / jnp.maximum(bx, jnp.asarray(1e-4, dtype=dtype))
            inv_by = one / jnp.maximum(by, jnp.asarray(1e-4, dtype=dtype))
            inv_bz = one / jnp.maximum(bz, jnp.asarray(1e-4, dtype=dtype))
            if unit_lam:
                soft_lj = zero
            else:
                _oml_tp = jnp.maximum(one - lam_v, zero)
                _oml_pow = one
                for _ in range(int(softcore_exponent)):
                    _oml_pow = _oml_pow * _oml_tp
                soft_lj = jnp.asarray(softcore_alpha, dtype=dtype) * _oml_pow
            s14_v = jnp.asarray(scale_14_vdw, dtype=dtype)
            s14_e = jnp.asarray(scale_14_elec, dtype=dtype)
            cut_lj_sq = jnp.asarray(cutoff * cutoff, dtype=dtype)
            cut_elec_sq = jnp.asarray(
                (cutoff_elec_f * cutoff_elec_f)
                if (cutoff_elec_f < float(cutoff))
                else (float(cutoff) * float(cutoff)),
                dtype=dtype,
            )
            coul_c = jnp.asarray(coulomb_constant, dtype=dtype)
            alpha_c = jnp.asarray(pme_alpha, dtype=dtype)
            a_twopi = jnp.asarray(float(pme_alpha) * 1.1283791670955126, dtype=dtype)
            k_rf_c = jnp.asarray(k_rf_f, dtype=dtype)
            two_k_rf_c = jnp.asarray(2.0 * k_rf_f, dtype=dtype)
            c_rf_c = jnp.asarray(c_rf_f, dtype=dtype)
            inv_rc_f = 1.0 / float(cutoff_elec_f) if is_prolate_p1 else 0.0
            inv_cut_sq_f = inv_rc_f * inv_rc_f
            inv_rc3_f = inv_rc_f * inv_cut_sq_f
            inv_rc_c = jnp.asarray(inv_rc_f, dtype=dtype)
            inv_cut_sq_c = jnp.asarray(inv_cut_sq_f, dtype=dtype)
            two_inv_rc3_c = jnp.asarray(2.0 * inv_rc3_f, dtype=dtype)
            lane32 = jnp.arange(_NB_BLOCK_N, dtype=jnp.int32)
            lane8 = jnp.arange(_NB_CHUNK_J, dtype=jnp.int32)
            n_j_chunks = _NB_BLOCK_N // _NB_CHUNK_J
            zv = (lane32 - lane32).astype(dtype)
            zi32 = lane32 - lane32
            base_tp = b_id * max_pairs
            base_ef = b_id * max_pairs * _NB_BLOCK_N

            def _flush_i_vecs(cti, m_i32, f_vecs):
                def _do_fl(z):
                    oi = cti * _NB_BLOCK_N + lane32
                    mi = m_i32 > 0
                    if det_f:
                        fx_hi_r, fy_hi_r, fz_hi_r, fx_lo_r, fy_lo_r, fz_lo_r = f_out_refs
                        ax_h, ay_h, az_h, ax_l, ay_l, az_l = f_vecs
                        _pl_atomic_add_i32_1d(fx_hi_r, f_base + oi, ax_h, mi, interpret)
                        _pl_atomic_add_i32_1d(fy_hi_r, f_base + oi, ay_h, mi, interpret)
                        _pl_atomic_add_i32_1d(fz_hi_r, f_base + oi, az_h, mi, interpret)
                        _pl_atomic_add_i32_1d(fx_lo_r, f_base + oi, ax_l, mi, interpret)
                        _pl_atomic_add_i32_1d(fy_lo_r, f_base + oi, ay_l, mi, interpret)
                        _pl_atomic_add_i32_1d(fz_lo_r, f_base + oi, az_l, mi, interpret)
                    else:
                        fx_out_r, fy_out_r, fz_out_r = f_out_refs
                        afx, afy, afz = f_vecs
                        _pl_atomic_add_1d(fx_out_r, f_base + oi, afx, mi, interpret)
                        _pl_atomic_add_1d(fy_out_r, f_base + oi, afy, mi, interpret)
                        _pl_atomic_add_1d(fz_out_r, f_base + oi, afz, mi, interpret)
                    return z

                _ = jax.lax.cond(cti >= 0, _do_fl, lambda z: z, (tp_pid - tp_pid).astype(jnp.int32))

            big_f = jnp.asarray(1e30, dtype=dtype)
            neg_big_f = jnp.asarray(-1e30, dtype=dtype)
            lim_mic_scale = jnp.asarray(0.499, dtype=dtype)
            max_mic_shift = jnp.asarray(1024.0, dtype=dtype)
            ck_idx4 = jnp.arange(n_j_chunks, dtype=jnp.int32)
            z4x8 = jnp.zeros((n_j_chunks, _NB_CHUNK_J), dtype=dtype)
            z2d = jnp.zeros((_NB_BLOCK_N, _NB_CHUNK_J), dtype=dtype)
            zero_i32 = (tp_pid - tp_pid).astype(jnp.int32)
            one_i32 = zero_i32 + jnp.int32(1)

            def _eval_chunk_pair_32x8(  # noqa: PLR0913
                pxi1, pyi1, pzi1, cqi1, sig_or_sq1, sq_ei1, bi1, mi_bool,
                i_bounds, stj, is_diag, fb_pre, b14_pre, ck, f_vecs_in, er_in,
                fj_acc_in, j_dirty_in, *, excl_enabled: bool, lj_enabled: bool,
            ):
                j_off = ck * _NB_CHUNK_J + lane8
                oj8 = stj * _NB_BLOCK_N + j_off
                pxj8 = _pl_load(px_r, (pos_base + oj8,))
                pyj8 = _pl_load(py_r, (pos_base + oj8,))
                pzj8 = _pl_load(pz_r, (pos_base + oj8,))
                mj8_bool = _pl_load(msk_r, (b_id * s_msk + oj8,)) > 0
                bit_sh8 = j_off[None, :]
                geom_ok = jnp.where(is_diag, lane32[:, None] < j_off[None, :], jnp.bool_(True))
                if (not excl_enabled) or keep_excl:
                    vp = mi_bool[:, None] & mj8_bool[None, :] & geom_ok
                else:
                    is_full_pre = ((fb_pre[:, None] >> bit_sh8) & jnp.int32(1)) != 0
                    vp = mi_bool[:, None] & mj8_bool[None, :] & geom_ok & (~is_full_pre)
                if eff_tri:
                    rdx = pxi1[:, None] - pxj8[None, :]
                    rdy = pyi1[:, None] - pyj8[None, :]
                    rdz = pzi1[:, None] - pzj8[None, :]
                    sz = jnp.floor(rdz * inv_bz + half)
                    dx1 = rdx - sz * cx_t
                    dy1 = rdy - sz * cy_t
                    dz = rdz - sz * bz
                    sy = jnp.floor(dy1 * inv_by + half)
                    dx2 = dx1 - sy * bx_t
                    dy = dy1 - sy * by
                    sx = jnp.floor(dx2 * inv_bx + half)
                    dx = dx2 - sx * bx
                else:
                    # Per-chunk exact integer MIC pre-shift on 8-element j-chunk:
                    # skips 3x 256-wide jnp.floor whenever max(|dx|,|dy|,|dz|) < 0.499 * box.
                    min_xi, max_xi, min_yi, max_yi, min_zi, max_zi = i_bounds
                    min_xj = jnp.min(jnp.where(mj8_bool, pxj8, big_f))
                    max_xj = jnp.max(jnp.where(mj8_bool, pxj8, neg_big_f))
                    min_yj = jnp.min(jnp.where(mj8_bool, pyj8, big_f))
                    max_yj = jnp.max(jnp.where(mj8_bool, pyj8, neg_big_f))
                    min_zj = jnp.min(jnp.where(mj8_bool, pzj8, big_f))
                    max_zj = jnp.max(jnp.where(mj8_bool, pzj8, neg_big_f))
                    sx_n = jnp.floor(half * ((min_xi - min_xj) + (max_xi - max_xj)) * inv_bx + half)
                    sy_n = jnp.floor(half * ((min_yi - min_yj) + (max_yi - max_yj)) * inv_by + half)
                    sz_n = jnp.floor(half * ((min_zi - min_zj) + (max_zi - max_zj)) * inv_bz + half)
                    sh_x = bx * sx_n
                    sh_y = by * sy_n
                    sh_z = bz * sz_n
                    no_mic = (
                        (jnp.abs(sx_n) < max_mic_shift)
                        & (jnp.abs(sy_n) < max_mic_shift)
                        & (jnp.abs(sz_n) < max_mic_shift)
                        & (
                            jnp.maximum(
                                jnp.abs(min_xi - (max_xj + sh_x)),
                                jnp.abs(max_xi - (min_xj + sh_x)),
                            )
                            < lim_mic_scale * bx
                        )
                        & (
                            jnp.maximum(
                                jnp.abs(min_yi - (max_yj + sh_y)),
                                jnp.abs(max_yi - (min_yj + sh_y)),
                            )
                            < lim_mic_scale * by
                        )
                        & (
                            jnp.maximum(
                                jnp.abs(min_zi - (max_zj + sh_z)),
                                jnp.abs(max_zi - (min_zj + sh_z)),
                            )
                            < lim_mic_scale * bz
                        )
                    )

                    def _dist_no_mic(_):
                        return (
                            pxi1[:, None] - (pxj8 + sh_x)[None, :],
                            pyi1[:, None] - (pyj8 + sh_y)[None, :],
                            pzi1[:, None] - (pzj8 + sh_z)[None, :],
                        )

                    def _dist_mic(_):
                        rdx_l = pxi1[:, None] - pxj8[None, :]
                        rdy_l = pyi1[:, None] - pyj8[None, :]
                        rdz_l = pzi1[:, None] - pzj8[None, :]
                        return (
                            rdx_l - bx * jnp.floor(rdx_l * inv_bx + half),
                            rdy_l - by * jnp.floor(rdy_l * inv_by + half),
                            rdz_l - bz * jnp.floor(rdz_l * inv_bz + half),
                        )

                    dx, dy, dz = jax.lax.cond(no_mic, _dist_no_mic, _dist_mic, None)
                r2_raw = dx * dx + dy * dy + dz * dz
                act_lj_geom = vp & (r2_raw < cut_lj_sq)
                act_elec = vp & (r2_raw < cut_elec_sq)
                if keep_excl and excl_enabled:
                    is_full_lim = ((fb_pre[:, None] >> bit_sh8) & jnp.int32(1)) != 0
                    is_14_lim = ((b14_pre[:, None] >> bit_sh8) & jnp.int32(1)) != 0
                    eval_elec = act_elec | (
                        (is_full_lim | is_14_lim) & vp & (r2_raw < cut_lj_sq)
                    )
                else:
                    eval_elec = act_elec
                act = eval_elec | (act_lj_geom if lj_enabled else jnp.zeros_like(eval_elec))

                def _eval_act_c(a_in):
                    f_cur, er_c, fj_cur, _jd_cur = a_in
                    qj8 = _pl_load(q_r, (b_id * s_q + oj8,))
                    sigj8 = _pl_load(sig_r, (b_id * s_sig + oj8,))
                    epsj8 = _pl_load(eps_r, (b_id * s_eps + oj8,))
                    if excl_enabled:
                        is_full = ((fb_pre[:, None] >> bit_sh8) & jnp.int32(1)) != 0
                        is_14 = ((b14_pre[:, None] >> bit_sh8) & jnp.int32(1)) != 0
                        w_v = jnp.where(is_full, zero, jnp.where(is_14, s14_v, one))
                        w_e = jnp.where(is_full, zero, jnp.where(is_14, s14_e, one))
                    else:
                        is_full = None
                        is_14 = None
                        w_v = one
                        w_e = one

                    r2 = r2_raw + jnp.asarray(1e-12, dtype=dtype)
                    if interpret:
                        dist = jnp.sqrt(r2)
                        inv_r = one / dist
                    else:
                        inv_r = jax.lax.rsqrt(r2)
                        dist = r2 * inv_r
                    inv_r2 = inv_r * inv_r

                    if has_ljpme:
                        sq_epsj8 = jnp.sqrt(jnp.maximum(epsj8, zero))
                        eps_ij = sq_ei1[:, None] * sq_epsj8[None, :]
                        if is_geom:
                            sq_sigj8 = jnp.sqrt(jnp.maximum(sigj8, zero))
                            sig_ij = sig_or_sq1[:, None] * sq_sigj8[None, :]
                        else:
                            sig_ij = half * (sig_or_sq1[:, None] + sigj8[None, :])
                    else:
                        sq_epsj8 = epsj8
                        eps_ij = sq_ei1[:, None] * epsj8[None, :]
                        if is_geom:
                            sig_ij = sig_or_sq1[:, None] * sigj8[None, :]
                        else:
                            sig_ij = sig_or_sq1[:, None] + sigj8[None, :]

                    if unit_lam and (not has_ljpme) and (lj_switch_width <= 0.0):
                        has_lj = (
                            (act_lj_geom & (sig_ij > zero) & (eps_ij > zero))
                            if lj_enabled
                            else jnp.zeros_like(act_lj_geom)
                        )
                        if excl_enabled and is_full is not None:
                            has_lj = has_lj & (~is_full)

                        def _calc_lj_f(_):
                            sr = jnp.minimum(
                                jnp.where(has_lj, sig_ij * inv_r, zero),
                                jnp.asarray(10.0, dtype=dtype),
                            )
                            sr2 = sr * sr
                            xi6 = sr2 * sr2 * sr2
                            xi6_2 = xi6 * xi6
                            w_lj = (
                                jnp.where(is_14, s14_v, one)
                                if (excl_enabled and is_14 is not None)
                                else one
                            )
                            return jnp.where(
                                has_lj,
                                w_lj * jnp.asarray(24.0, dtype=dtype) * eps_ij * (two * xi6_2 - xi6) * inv_r2,
                                zero,
                            )

                        def _calc_lj_ef(_):
                            sr = jnp.minimum(
                                jnp.where(has_lj, sig_ij * inv_r, zero),
                                jnp.asarray(10.0, dtype=dtype),
                            )
                            sr2 = sr * sr
                            xi6 = sr2 * sr2 * sr2
                            xi6_2 = xi6 * xi6
                            w_lj = (
                                jnp.where(is_14, s14_v, one)
                                if (excl_enabled and is_14 is not None)
                                else one
                            )
                            e_lj_v = jnp.where(has_lj, w_lj * four * eps_ij * (xi6_2 - xi6), zero)
                            nd_lj_v = jnp.where(
                                has_lj,
                                w_lj * jnp.asarray(24.0, dtype=dtype) * eps_ij * (two * xi6_2 - xi6) * inv_r2,
                                zero,
                            )
                            return e_lj_v, nd_lj_v

                        any_lj = jnp.max(has_lj.astype(jnp.int32)) > 0
                        if compute_energy:
                            e_lj, neg_de_lj_r = jax.lax.cond(
                                any_lj, _calc_lj_ef, lambda _: (z2d, z2d), None
                            )
                        else:
                            e_lj = zero
                            neg_de_lj_r = jax.lax.cond(
                                any_lj, _calc_lj_f, lambda _: z2d, None
                            )
                    else:
                        has_lj = (
                            (act_lj_geom & (sig_ij > zero) & (eps_ij > zero))
                            if lj_enabled
                            else jnp.zeros_like(act_lj_geom)
                        )
                        sig_s = jnp.where(has_lj, jnp.maximum(sig_ij, jnp.asarray(1e-4, dtype=dtype)), one)
                        _u_rat = dist / sig_s
                        _u2 = _u_rat * _u_rat
                        u6 = _u2 * _u2 * _u2
                        xi6 = one / jnp.maximum(soft_lj + u6, jnp.asarray(1e-6, dtype=dtype))
                        v_lj = jnp.where(has_lj, four * eps_ij * lam_v * (xi6 * xi6 - xi6), zero)
                        dv_lj = jnp.where(
                            has_lj,
                            jnp.asarray(-24.0, dtype=dtype)
                            * eps_ij
                            * lam_v
                            * (two * xi6 - one)
                            * (xi6 * xi6)
                            * u6
                            * inv_r,
                            zero,
                        )
                        if has_ljpme:
                            ej_pos = (epsj8 > zero) & (sigj8 > zero)
                            bj8 = jnp.where(
                                ej_pos,
                                two * sq_epsj8 * (sigj8 * sigj8 * sigj8),
                                zero,
                            )
                            b_prod = lam_v * bi1[:, None] * bj8[None, :]
                            l6_r, dl6_dr = _triton_ewald_p6_lr_and_deriv(
                                r2_raw, dist, inv_r, inv_r2, act_lj_geom, lj_alpha_f, dtype
                            )
                            w_lr = one if inc_ljpme_ex else w_v
                            if has_fin_cut:
                                rc_c = jnp.asarray(cutoff, dtype=dtype)
                                _uc_rat = rc_c / sig_s
                                _uc2 = _uc_rat * _uc_rat
                                u6_c = _uc2 * _uc2 * _uc2
                                xi6_c = one / jnp.maximum(soft_lj + u6_c, jnp.asarray(1e-6, dtype=dtype))
                                v_lj_rc = jnp.where(
                                    has_lj,
                                    four * eps_ij * lam_v * (xi6_c * xi6_c - xi6_c),
                                    zero,
                                )
                                l6_rc_c = jnp.asarray(l6_rc_f, dtype=dtype)
                                e_lj = w_v * (v_lj - v_lj_rc - b_prod * l6_rc_c) + w_lr * b_prod * l6_r
                            else:
                                e_lj = w_v * v_lj + w_lr * b_prod * l6_r
                            de_lj = w_v * dv_lj + w_lr * b_prod * dl6_dr
                            neg_de_lj_r = (zero - de_lj) * inv_r
                        elif lj_switch_width > 0.0:
                            sw, dsw = _lj_switch_weight_and_deriv(dist, cutoff, lj_switch_width)
                            e_lj = w_v * v_lj * sw
                            de_lj = w_v * (dv_lj * sw + v_lj * dsw)
                            neg_de_lj_r = (zero - de_lj) * inv_r
                        else:
                            e_lj = w_v * v_lj
                            neg_de_lj_r = (zero - w_v * dv_lj) * inv_r

                    qq = cqi1[:, None] * qj8[None, :]
                    if is_prolate_p1:
                        y = jnp.maximum(one - r2_raw * inv_cut_sq_c, zero)
                        p_val, dp_dy = _triton_prolate_p1_poly_and_dp_dy(y, dtype)
                        inv_r3 = inv_r * inv_r2
                        if excl_enabled:
                            if include_pme_excl_erf:
                                e_c = qq * (w_e * inv_r - inv_rc_c * p_val) if compute_energy else zero
                                neg_de_c_r = qq * (w_e * inv_r3 - two_inv_rc3_c * dp_dy)
                            else:
                                e_c = qq * w_e * (inv_r - inv_rc_c * p_val) if compute_energy else zero
                                neg_de_c_r = qq * w_e * (inv_r3 - two_inv_rc3_c * dp_dy)
                        else:
                            e_c = qq * (inv_r - inv_rc_c * p_val) if compute_energy else zero
                            neg_de_c_r = qq * (inv_r3 - two_inv_rc3_c * dp_dy)
                    elif pme_alpha > 0.0:
                        ar = alpha_c * dist
                        ex_t = jnp.exp(zero - ar * ar)
                        erfc_v = (
                            erfc(ar)
                            if (interpret and dtype == jnp.float64)
                            else _triton_erfc_from_exp(ar, ex_t)
                        )
                        if excl_enabled:
                            if include_pme_excl_erf:
                                ew = (w_e - one) + erfc_v
                                e_c = qq * ew * inv_r
                                neg_de_c_r = (e_c + qq * a_twopi * ex_t) * inv_r2
                            else:
                                e_c = qq * w_e * erfc_v * inv_r
                                neg_de_c_r = (e_c + qq * w_e * a_twopi * ex_t) * inv_r2
                        else:
                            e_c = qq * erfc_v * inv_r
                            neg_de_c_r = (e_c + qq * a_twopi * ex_t) * inv_r2
                    elif has_rf:
                        vc = dist >= jnp.asarray(1e-4, dtype=dtype)
                        if excl_enabled:
                            e_c = (
                                jnp.where(vc, qq * w_e * (inv_r + k_rf_c * r2_raw - c_rf_c), zero)
                                if compute_energy
                                else zero
                            )
                            de_c = jnp.where(vc, qq * w_e * (two_k_rf_c * dist - inv_r2), zero)
                        else:
                            e_c = (
                                jnp.where(vc, qq * (inv_r + k_rf_c * r2_raw - c_rf_c), zero)
                                if compute_energy
                                else zero
                            )
                            de_c = jnp.where(vc, qq * (two_k_rf_c * dist - inv_r2), zero)
                        neg_de_c_r = (zero - de_c) * inv_r
                    else:
                        vc = dist >= jnp.asarray(1e-4, dtype=dtype)
                        if excl_enabled:
                            e_c = jnp.where(vc, qq * w_e * inv_r, zero) if compute_energy else zero
                            neg_de_c_r = jnp.where(vc, qq * w_e * inv_r2 * inv_r, zero)
                        else:
                            e_c = jnp.where(vc, qq * inv_r, zero) if compute_energy else zero
                            neg_de_c_r = jnp.where(vc, qq * inv_r2 * inv_r, zero)

                    e_c = jnp.where(eval_elec, e_c, zero)
                    neg_de_c_r = jnp.where(eval_elec, neg_de_c_r, zero)
                    er_next = (
                        er_c + jnp.sum(jnp.where(has_lj, e_lj, zero) + e_c)
                        if compute_energy
                        else er_c
                    )
                    f_sc = jnp.where(has_lj, neg_de_lj_r, zero) + neg_de_c_r

                    fxm = f_sc * dx
                    fxi = jnp.sum(fxm, axis=1)
                    fxj8 = zero - jnp.sum(fxm, axis=0)
                    fym = f_sc * dy
                    fyi = jnp.sum(fym, axis=1)
                    fyj8 = zero - jnp.sum(fym, axis=0)
                    fzm = f_sc * dz
                    fzi = jnp.sum(fzm, axis=1)
                    fzj8 = zero - jnp.sum(fzm, axis=0)

                    if det_f:
                        fx_hi_r, fy_hi_r, fz_hi_r, fx_lo_r, fy_lo_r, fz_lo_r = f_out_refs
                        xh_i, yh_i, zh_i, xl_i, yl_i, zl_i = f_cur
                        ix_h, ix_l = _split_f32_to_hi_lo_i32(fxi, mi_bool)
                        iy_h, iy_l = _split_f32_to_hi_lo_i32(fyi, mi_bool)
                        iz_h, iz_l = _split_f32_to_hi_lo_i32(fzi, mi_bool)
                        jx_h, jx_l = _split_f32_to_hi_lo_i32(fxj8, mj8_bool)
                        jy_h, jy_l = _split_f32_to_hi_lo_i32(fyj8, mj8_bool)
                        jz_h, jz_l = _split_f32_to_hi_lo_i32(fzj8, mj8_bool)
                        _pl_atomic_add_i32_1d(fx_hi_r, f_base + oj8, jx_h, mj8_bool, interpret)
                        _pl_atomic_add_i32_1d(fy_hi_r, f_base + oj8, jy_h, mj8_bool, interpret)
                        _pl_atomic_add_i32_1d(fz_hi_r, f_base + oj8, jz_h, mj8_bool, interpret)
                        _pl_atomic_add_i32_1d(fx_lo_r, f_base + oj8, jx_l, mj8_bool, interpret)
                        _pl_atomic_add_i32_1d(fy_lo_r, f_base + oj8, jy_l, mj8_bool, interpret)
                        _pl_atomic_add_i32_1d(fz_lo_r, f_base + oj8, jz_l, mj8_bool, interpret)
                        f_next = (
                            xh_i + ix_h, yh_i + iy_h, zh_i + iz_h,
                            xl_i + ix_l, yl_i + iy_l, zl_i + iz_l,
                        )
                        return f_next, er_next, fj_cur, one_i32
                    ax_i, ay_i, az_i = f_cur
                    fxj_4x8, fyj_4x8, fzj_4x8 = fj_cur
                    ck_m = (ck_idx4 == ck)[:, None]
                    fj_next = (
                        jnp.where(ck_m, fxj8[None, :], fxj_4x8),
                        jnp.where(ck_m, fyj8[None, :], fyj_4x8),
                        jnp.where(ck_m, fzj8[None, :], fzj_4x8),
                    )
                    f_next = (ax_i + fxi, ay_i + fyi, az_i + fzi)
                    return f_next, er_next, fj_next, one_i32

                return jax.lax.cond(
                    jnp.max(act.astype(jnp.int32)) > 0,
                    _eval_act_c,
                    lambda a_in: a_in,
                    (f_vecs_in, er_in, fj_acc_in, j_dirty_in),
                )

            def _pair_step(step_k, carry):
                cti, pxi, pyi, pzi, cqi, sig_sqi, sq_ei, bi, mi_i32, i_bnd, f_vecs, er_acc = carry
                p_idx = p0 + step_k
                in_p = p_idx < n_val_b
                sp_idx = jnp.where(in_p, p_idx, 0)
                ti = _pl_load(tpi_r, (base_tp + sp_idx + z_idx,))[0]
                tj = _pl_load(tpj_r, (base_tp + sp_idx + z_idx,))[0]
                v_tp = in_p & (ti >= 0) & (tj >= 0) & (ti < n_act_blocks) & (tj < n_act_blocks)

                def _run_tp(c_in):
                    cti0, pxi0, pyi0, pzi0, cqi0, ssq0, sqe0, bi0, mi0, ib0, fv0, er0 = c_in
                    cmask = (
                        _pl_load(cmask_r, (base_tp + sp_idx + z_idx,))[0]
                        if has_chunk_mask
                        else jnp.int32(0x1F)
                    )
                    cmask_q = cmask & jnp.int32(0xF)
                    pair_has_lj = (
                        ((cmask & jnp.int32(CHUNK_MASK_HAS_LJ)) != jnp.int32(0))
                        if has_chunk_mask
                        else jnp.bool_(True)
                    )

                    def _run_nonempty(_):
                        sti = jnp.clip(ti, 0, n_act_blocks - 1)
                        stj = jnp.clip(tj, 0, n_act_blocks - 1)

                        def _reload_i(c_prev):
                            cti_p, _, _, _, _, _, _, _, mi_p, _, fv_p = c_prev
                            _flush_i_vecs(cti_p, mi_p, fv_p)
                            oi = sti * _NB_BLOCK_N + lane32
                            px_new = _pl_load(px_r, (pos_base + oi,))
                            py_new = _pl_load(py_r, (pos_base + oi,))
                            pz_new = _pl_load(pz_r, (pos_base + oi,))
                            sig_val = _pl_load(sig_r, (b_id * s_sig + oi,))
                            eps_val = _pl_load(eps_r, (b_id * s_eps + oi,))
                            mi_new = _pl_load(msk_r, (b_id * s_msk + oi,))
                            if has_ljpme:
                                sq_e = jnp.sqrt(jnp.maximum(eps_val, zero))
                                s_or_sq = jnp.sqrt(jnp.maximum(sig_val, zero)) if is_geom else sig_val
                                b_new = jnp.where(
                                    (eps_val > zero) & (sig_val > zero),
                                    two * sq_e * (sig_val * sig_val * sig_val),
                                    zero,
                                )
                            else:
                                sq_e = eps_val
                                s_or_sq = sig_val
                                b_new = c_prev[7]
                            if eff_tri:
                                ib_new = (zero, zero, zero, zero, zero, zero)
                            else:
                                mi_b = mi_new > 0
                                ib_new = (
                                    jnp.min(jnp.where(mi_b, px_new, big_f)),
                                    jnp.max(jnp.where(mi_b, px_new, neg_big_f)),
                                    jnp.min(jnp.where(mi_b, py_new, big_f)),
                                    jnp.max(jnp.where(mi_b, py_new, neg_big_f)),
                                    jnp.min(jnp.where(mi_b, pz_new, big_f)),
                                    jnp.max(jnp.where(mi_b, pz_new, neg_big_f)),
                                )
                            fv_zero = (
                                (zi32, zi32, zi32, zi32, zi32, zi32)
                                if det_f
                                else (zv, zv, zv)
                            )
                            return (
                                sti,
                                px_new,
                                py_new,
                                pz_new,
                                coul_c * _pl_load(q_r, (b_id * s_q + oi,)),
                                s_or_sq,
                                sq_e,
                                b_new,
                                mi_new,
                                ib_new,
                                fv_zero,
                            )

                        cti1, pxi1, pyi1, pzi1, cqi1, ssq1, sqe1, bi1, mi1, ib1, fv1 = jax.lax.cond(
                            sti != cti0,
                            _reload_i,
                            lambda c_prev: c_prev,
                            (cti0, pxi0, pyi0, pzi0, cqi0, ssq0, sqe0, bi0, mi0, ib0, fv0),
                        )
                        mi_bool = mi1 > 0
                        is_diag = sti == stj
                        fj_init = (zero, zero, zero) if det_f else (z4x8, z4x8, z4x8)

                        def _run_chunks(*, excl_enabled: bool, lj_enabled: bool):
                            if excl_enabled:
                                fb_pre = _pl_load(ef_r, (base_ef + sp_idx * _NB_BLOCK_N + lane32,))
                                b14_pre = _pl_load(e14_r, (base_ef + sp_idx * _NB_BLOCK_N + lane32,))
                            else:
                                fb_pre = zi32
                                b14_pre = zi32

                            def _chunk_step(ck, ch_c):
                                if has_chunk_mask:
                                    return jax.lax.cond(
                                        ((cmask_q >> ck) & jnp.int32(1)) != jnp.int32(0),
                                        lambda c: _eval_chunk_pair_32x8(
                                            pxi1, pyi1, pzi1, cqi1, ssq1, sqe1, bi1, mi_bool,
                                            ib1, stj, is_diag, fb_pre, b14_pre, ck,
                                            c[0], c[1], c[2], c[3],
                                            excl_enabled=excl_enabled,
                                            lj_enabled=lj_enabled,
                                        ),
                                        lambda c: c,
                                        ch_c,
                                    )
                                return _eval_chunk_pair_32x8(
                                    pxi1, pyi1, pzi1, cqi1, ssq1, sqe1, bi1, mi_bool,
                                    ib1, stj, is_diag, fb_pre, b14_pre, ck,
                                    ch_c[0], ch_c[1], ch_c[2], ch_c[3],
                                    excl_enabled=excl_enabled,
                                    lj_enabled=lj_enabled,
                                )

                            return jax.lax.fori_loop(
                                jnp.int32(0),
                                jnp.int32(n_j_chunks),
                                _chunk_step,
                                (fv1, er0, fj_init, zero_i32),
                            )

                        def _run_lj_or_coul(*, excl_enabled: bool):
                            if has_chunk_mask:
                                return jax.lax.cond(
                                    pair_has_lj,
                                    lambda _: _run_chunks(excl_enabled=excl_enabled, lj_enabled=True),
                                    lambda _: _run_chunks(excl_enabled=excl_enabled, lj_enabled=False),
                                    None,
                                )
                            return _run_chunks(excl_enabled=excl_enabled, lj_enabled=True)

                        if has_chunk_mask:
                            has_excl = (cmask & jnp.int32(CHUNK_MASK_HAS_EXCL)) != jnp.int32(0)
                            fv2, er2, fj2, jd2 = jax.lax.cond(
                                has_excl,
                                lambda _: _run_lj_or_coul(excl_enabled=True),
                                lambda _: _run_lj_or_coul(excl_enabled=False),
                                None,
                            )
                        else:
                            fv2, er2, fj2, jd2 = _run_chunks(excl_enabled=True, lj_enabled=True)

                        if not det_f:
                            def _flush_j(fv_in):
                                fxj32 = fj2[0].reshape((_NB_BLOCK_N,))
                                fyj32 = fj2[1].reshape((_NB_BLOCK_N,))
                                fzj32 = fj2[2].reshape((_NB_BLOCK_N,))

                                def _fold_diag(fv_d):
                                    ax_d, ay_d, az_d = fv_d
                                    return (ax_d + fxj32, ay_d + fyj32, az_d + fzj32)

                                def _atomic_offdiag(fv_o):
                                    oj32 = stj * _NB_BLOCK_N + lane32
                                    mj32 = _pl_load(msk_r, (b_id * s_msk + oj32,)) > 0
                                    fx_out_r, fy_out_r, fz_out_r = f_out_refs
                                    _pl_atomic_add_1d(fx_out_r, f_base + oj32, fxj32, mj32 & (fxj32 != zero), interpret)
                                    _pl_atomic_add_1d(fy_out_r, f_base + oj32, fyj32, mj32 & (fyj32 != zero), interpret)
                                    _pl_atomic_add_1d(fz_out_r, f_base + oj32, fzj32, mj32 & (fzj32 != zero), interpret)
                                    return fv_o

                                return jax.lax.cond(is_diag, _fold_diag, _atomic_offdiag, fv_in)

                            fv2 = jax.lax.cond(jd2 > zero_i32, _flush_j, lambda fv_in: fv_in, fv2)

                        return (cti1, pxi1, pyi1, pzi1, cqi1, ssq1, sqe1, bi1, mi1, ib1, fv2, er2)

                    if has_chunk_mask:
                        return jax.lax.cond(cmask_q != jnp.int32(0), _run_nonempty, lambda _: c_in, None)
                    return _run_nonempty(None)

                return jax.lax.cond(v_tp, _run_tp, lambda c_in: c_in, carry)

            bi_init = zv if has_ljpme else (tp_pid - tp_pid).astype(dtype)
            ib_init = (zero, zero, zero, zero, zero, zero)
            fv_init = (zi32, zi32, zi32, zi32, zi32, zi32) if det_f else (zv, zv, zv)
            er_init = (tp_pid - tp_pid).astype(dtype)
            init_carry = (
                (tp_pid - tp_pid) - jnp.int32(1),
                zv, zv, zv, zv, zv, zv, bi_init, zi32, ib_init, fv_init, er_init,
            )
            fin = jax.lax.fori_loop(jnp.int32(0), jnp.int32(eff_tp_group), _pair_step, init_carry)
            _flush_i_vecs(fin[0], fin[8], fin[10])
            return fin[11]

        return jax.lax.cond(p0 < n_val_b, _active_group, lambda z: z, (tp_pid - tp_pid).astype(dtype))

    def _eval_bonded_cta(  # noqa: PLR0913
        b_pid: jax.Array,
        b_id: jax.Array,
        px_r: Any, py_r: Any, pz_r: Any, inv_r: Any, box_r: Any, lam_r: Any,
        bi_r: Any, bj_r: Any, br0_r: Any, bk_r: Any, bm_r: Any,
        ai_r: Any, aj_r: Any, ak_r: Any, ath0_r: Any, akv_r: Any, am_r: Any,
        di_r: Any, dj_r: Any, dk_r: Any, dl_r: Any, dp0_r: Any, dp1_r: Any, dp2_r: Any, dm_r: Any,
        hi_r: Any, hj_r: Any, hk_r: Any, hl_r: Any, hkv_r: Any, hph_r: Any, hm_r: Any,
        ei_r: Any, ej_r: Any, es_r: Any, ee_r: Any, eq_r: Any, em_r: Any,
        c0_r: Any, c1_r: Any, c2_r: Any, c3_r: Any, c4_r: Any, cm_idx_r: Any, cc_r: Any, cm_r: Any,
        f_out_refs: tuple[Any, ...],
    ) -> jax.Array:
        pos_base = b_id * n_act_pad
        f_base = b_id * n_act_pad
        z_idx = jnp.zeros((1,), dtype=jnp.int32)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        four = jnp.asarray(4.0, dtype=dtype)
        six = jnp.asarray(6.0, dtype=dtype)
        pi = jnp.asarray(jnp.pi, dtype=dtype)
        two_pi = jnp.asarray(2.0 * jnp.pi, dtype=dtype)
        if eff_tri:
            ax_b = _pl_load(box_r, (b_id * s_box + z_idx,))[0]
            bx_tb = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 3, dtype=jnp.int32),))[0]
            by_b = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 4, dtype=jnp.int32),))[0]
            cx_tb = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 6, dtype=jnp.int32),))[0]
            cy_tb = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 7, dtype=jnp.int32),))[0]
            cz_b = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 8, dtype=jnp.int32),))[0]
            box_xyz: tuple[jax.Array, ...] = (ax_b, by_b, cz_b, bx_tb, cx_tb, cy_tb)
        else:
            bx = _pl_load(box_r, (b_id * s_box + z_idx,))[0]
            by = _pl_load(box_r, (b_id * s_box + jnp.ones((1,), dtype=jnp.int32),))[0]
            bz = _pl_load(box_r, (b_id * s_box + jnp.full((1,), 2, dtype=jnp.int32),))[0]
            box_xyz = (bx, by, bz)
        lam_v = _pl_load(lam_r, (b_id * s_lam + z_idx,))[0]

        def _map_m(s_atom, v_m):
            return _pl_load(inv_r, (b_id * s_inv + s_atom,), mask=v_m, other=0)

        def _load_r(m_idx):
            return (
                _pl_load(px_r, (pos_base + m_idx,)),
                _pl_load(py_r, (pos_base + m_idx,)),
                _pl_load(pz_r, (pos_base + m_idx,)),
            )

        def _add_f(m_idx, f_vec, v_m):
            if det_f:
                fx_hi_r, fy_hi_r, fz_hi_r, fx_lo_r, fy_lo_r, fz_lo_r = f_out_refs
                _pl_atomic_add_hi_lo_1d(fx_hi_r, fx_lo_r, f_base + m_idx, f_vec[0], v_m, interpret)
                _pl_atomic_add_hi_lo_1d(fy_hi_r, fy_lo_r, f_base + m_idx, f_vec[1], v_m, interpret)
                _pl_atomic_add_hi_lo_1d(fz_hi_r, fz_lo_r, f_base + m_idx, f_vec[2], v_m, interpret)
            else:
                fx_out_r, fy_out_r, fz_out_r = f_out_refs
                _pl_atomic_add_1d(fx_out_r, f_base + m_idx, f_vec[0], v_m, interpret)
                _pl_atomic_add_1d(fy_out_r, f_base + m_idx, f_vec[1], v_m, interpret)
                _pl_atomic_add_1d(fz_out_r, f_base + m_idx, f_vec[2], v_m, interpret)

        def _do_bonds(p_val):
            offs = (p_val - o_b0) * _BLOCK_B + jnp.arange(_BLOCK_B, dtype=jnp.int32)
            in_b = offs < bonded.B_real
            so = jnp.minimum(offs, max(bonded.B_real - 1, 0))
            mv = _pl_load(bm_r, (b_id * bonded.s_bm + so,), mask=in_b, other=zero)

            def _ev(_):
                ai = _pl_load(bi_r, (b_id * bonded.s_bi + so,), mask=in_b, other=-1)
                aj = _pl_load(bj_r, (b_id * bonded.s_bi + so,), mask=in_b, other=-1)
                v = in_b & (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act)
                me = jnp.where(v, mv, zero)
                mi = _map_m(jnp.where(v, jnp.clip(ai, 0, max_atom), 0), v)
                mj = _map_m(jnp.where(v, jnp.clip(aj, 0, max_atom), 0), v)
                dv = _min_image3(_sub3(_load_r(mi), _load_r(mj)), box_xyz, True)
                d2 = _dot3(dv, dv)
                dist = jnp.sqrt(d2 + jnp.asarray(dist_eps, dtype=dtype))
                r0 = _pl_load(br0_r, (b_id * bonded.s_bp + so,), mask=in_b, other=zero)
                kb = _pl_load(bk_r, (b_id * bonded.s_bp + so,), mask=in_b, other=zero)
                df = dist - r0
                fc = jnp.where(v & (dist > zero), (zero - me * kb * df) / jnp.maximum(dist, jnp.asarray(1e-12, dtype=dtype)), zero)
                fi = _scale3(fc, dv)
                _add_f(mi, fi, v)
                _add_f(mj, _scale3(zero - one, fi), v)
                return jnp.sum(half * me * kb * df * df)

            return jax.lax.cond(
                jnp.max((in_b & (mv > zero)).astype(jnp.int32)) > 0,
                _ev,
                lambda z: z,
                (p_val - p_val).astype(dtype),
            )

        def _do_angles(p_val):
            offs = (p_val - o_a0) * _BLOCK_B + jnp.arange(_BLOCK_B, dtype=jnp.int32)
            in_a = offs < bonded.A_real
            so = jnp.minimum(offs, max(bonded.A_real - 1, 0))
            mv = _pl_load(am_r, (b_id * bonded.s_am + so,), mask=in_a, other=zero)

            def _ev(_):
                ai = _pl_load(ai_r, (b_id * bonded.s_ai + so,), mask=in_a, other=-1)
                aj = _pl_load(aj_r, (b_id * bonded.s_ai + so,), mask=in_a, other=-1)
                ak = _pl_load(ak_r, (b_id * bonded.s_ai + so,), mask=in_a, other=-1)
                v = in_a & (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ak >= 0) & (ak < n_act)
                me = jnp.where(v, mv, zero)
                mi = _map_m(jnp.where(v, jnp.clip(ai, 0, max_atom), 0), v)
                mj = _map_m(jnp.where(v, jnp.clip(aj, 0, max_atom), 0), v)
                mk = _map_m(jnp.where(v, jnp.clip(ak, 0, max_atom), 0), v)
                rj = _load_r(mj)
                v_ji = _min_image3(_sub3(_load_r(mi), rj), box_xyz, True)
                v_jk = _min_image3(_sub3(_load_r(mk), rj), box_xyz, True)
                eps_v = jnp.asarray(max(dist_eps, 1e-20), dtype=dtype)
                d_ji2 = _dot3(v_ji, v_ji) + eps_v
                d_jk2 = _dot3(v_jk, v_jk) + eps_v
                d_ji = jnp.sqrt(d_ji2)
                d_jk = jnp.sqrt(d_jk2)
                dot_ik = _dot3(v_ji, v_jk)
                cp = _cross3(v_ji, v_jk)
                th0 = _pl_load(ath0_r, (b_id * bonded.s_ap + so,), mask=in_a, other=zero)
                ka = _pl_load(akv_r, (b_id * bonded.s_ap + so,), mask=in_a, other=zero)
                if angle_regularization_mode == "openmm_cross":
                    cp2 = _dot3(cp, cp)
                    rcp = jnp.sqrt(jnp.maximum(cp2, jnp.asarray(1e-24, dtype=dtype)))
                    dth = jnp.arctan2(rcp, dot_ik) - th0
                    nd = jnp.where(v & (cp2 > jnp.asarray(1e-24, dtype=dtype)), zero - me * ka * dth, zero)
                    rcp_d = rcp
                else:
                    den = d_ji * d_jk + jnp.asarray(1e-8, dtype=dtype)
                    cr = dot_ik / den
                    clim = jnp.asarray(0.999999, dtype=dtype)
                    cc = jnp.clip(cr, zero - clim, clim)
                    dth = jnp.arccos(cc) - th0
                    sth = jnp.sqrt(jnp.maximum(one - cc * cc, jnp.asarray(1e-12, dtype=dtype)))
                    nd = jnp.where(v & (cr > (zero - clim)) & (cr < clim), zero - me * ka * dth, zero)
                    rcp_d = den * sth
                fi = _scale3(nd / (d_ji2 * rcp_d), _cross3(v_ji, cp))
                fk = _scale3(nd / (d_jk2 * rcp_d), _cross3(cp, v_jk))
                _add_f(mi, fi, v)
                _add_f(mj, _scale3(zero - one, _add3(fi, fk)), v)
                _add_f(mk, fk, v)
                return jnp.sum(half * me * ka * dth * dth)

            return jax.lax.cond(
                jnp.max((in_a & (mv > zero)).astype(jnp.int32)) > 0,
                _ev,
                lambda z: z,
                (p_val - p_val).astype(dtype),
            )

        def _do_torsions(p_val):
            offs = (p_val - o_d0) * _BLOCK_B + jnp.arange(_BLOCK_B, dtype=jnp.int32)
            in_d = offs < bonded.D_real
            so = jnp.minimum(offs, max(bonded.D_real - 1, 0))
            mv = _pl_load(dm_r, (b_id * bonded.s_dm + so,), mask=in_d, other=zero)

            def _ev(_):
                ai = _pl_load(di_r, (b_id * bonded.s_di + so,), mask=in_d, other=-1)
                aj = _pl_load(dj_r, (b_id * bonded.s_di + so,), mask=in_d, other=-1)
                ak = _pl_load(dk_r, (b_id * bonded.s_di + so,), mask=in_d, other=-1)
                al = _pl_load(dl_r, (b_id * bonded.s_di + so,), mask=in_d, other=-1)
                v = in_d & (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ak >= 0) & (ak < n_act) & (al >= 0) & (al < n_act)
                me = jnp.where(v, mv, zero)
                mi = _map_m(jnp.where(v, jnp.clip(ai, 0, max_atom), 0), v)
                mj = _map_m(jnp.where(v, jnp.clip(aj, 0, max_atom), 0), v)
                mk = _map_m(jnp.where(v, jnp.clip(ak, 0, max_atom), 0), v)
                ml = _map_m(jnp.where(v, jnp.clip(al, 0, max_atom), 0), v)
                phi, gi, gj, gk, gl = _torsion_angle_and_atom_grads_vec3(
                    _load_r(mi), _load_r(mj), _load_r(mk), _load_r(ml), v, box_xyz, True, b0_is_ji
                )
                p0_d = _pl_load(dp0_r, (b_id * bonded.s_dp + so,), mask=in_d, other=zero)
                p1_d = _pl_load(dp1_r, (b_id * bonded.s_dp + so,), mask=in_d, other=zero)
                p2_d = _pl_load(dp2_r, (b_id * bonded.s_dp + so,), mask=in_d, other=zero)
                arg = p0_d * phi - p1_d
                ng = jnp.where(v, me * p2_d * p0_d * jnp.sin(arg), zero)
                for m_idx, gv in ((mi, gi), (mj, gj), (mk, gk), (ml, gl)):
                    _add_f(m_idx, _scale3(ng, gv), v)
                return jnp.sum(me * p2_d * (one + jnp.cos(arg)))

            return jax.lax.cond(
                jnp.max((in_d & (mv > zero)).astype(jnp.int32)) > 0,
                _ev,
                lambda z: z,
                (p_val - p_val).astype(dtype),
            )

        def _do_impropers(p_val):
            offs = (p_val - o_h0) * _BLOCK_B + jnp.arange(_BLOCK_B, dtype=jnp.int32)
            in_h = offs < bonded.H_real
            so = jnp.minimum(offs, max(bonded.H_real - 1, 0))
            mv = _pl_load(hm_r, (b_id * bonded.s_hm + so,), mask=in_h, other=zero)

            def _ev(_):
                ai = _pl_load(hi_r, (b_id * bonded.s_hi + so,), mask=in_h, other=-1)
                aj = _pl_load(hj_r, (b_id * bonded.s_hi + so,), mask=in_h, other=-1)
                ak = _pl_load(hk_r, (b_id * bonded.s_hi + so,), mask=in_h, other=-1)
                al = _pl_load(hl_r, (b_id * bonded.s_hi + so,), mask=in_h, other=-1)
                v = in_h & (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ak >= 0) & (ak < n_act) & (al >= 0) & (al < n_act)
                me = jnp.where(v, mv, zero)
                mi = _map_m(jnp.where(v, jnp.clip(ai, 0, max_atom), 0), v)
                mj = _map_m(jnp.where(v, jnp.clip(aj, 0, max_atom), 0), v)
                mk = _map_m(jnp.where(v, jnp.clip(ak, 0, max_atom), 0), v)
                ml = _map_m(jnp.where(v, jnp.clip(al, 0, max_atom), 0), v)
                phi, gi, gj, gk, gl = _torsion_angle_and_atom_grads_vec3(
                    _load_r(mi), _load_r(mj), _load_r(mk), _load_r(ml), v, box_xyz, True, b0_is_ji
                )
                kh = _pl_load(hkv_r, (b_id * bonded.s_hp + so,), mask=in_h, other=zero)
                ph0 = _pl_load(hph_r, (b_id * bonded.s_hp + so,), mask=in_h, other=zero)
                drw = phi - ph0 + pi
                dph = drw - two_pi * jnp.floor(drw / two_pi) - pi
                ng = jnp.where(v, zero - two * me * kh * dph, zero)
                for m_idx, gv in ((mi, gi), (mj, gj), (mk, gk), (ml, gl)):
                    _add_f(m_idx, _scale3(ng, gv), v)
                return jnp.sum(me * kh * dph * dph)

            return jax.lax.cond(
                jnp.max((in_h & (mv > zero)).astype(jnp.int32)) > 0,
                _ev,
                lambda z: z,
                (p_val - p_val).astype(dtype),
            )

        def _do_exc14(p_val):
            offs = (p_val - o_e0) * _BLOCK_B + jnp.arange(_BLOCK_B, dtype=jnp.int32)
            in_e = offs < bonded.E_real
            so = jnp.minimum(offs, max(bonded.E_real - 1, 0))
            mv = _pl_load(em_r, (b_id * bonded.s_em + so,), mask=in_e, other=zero)

            def _ev(_):
                coul = jnp.asarray(coulomb_constant, dtype=dtype)
                ai = _pl_load(ei_r, (b_id * bonded.s_ep + so,), mask=in_e, other=-1)
                aj = _pl_load(ej_r, (b_id * bonded.s_ep + so,), mask=in_e, other=-1)
                v = in_e & (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ai != aj)
                me = jnp.where(v, mv, zero)
                mi = _map_m(jnp.where(v, jnp.clip(ai, 0, max_atom), 0), v)
                mj = _map_m(jnp.where(v, jnp.clip(aj, 0, max_atom), 0), v)
                dv = _min_image3(_sub3(_load_r(mi), _load_r(mj)), box_xyz, True)
                r2 = _dot3(dv, dv) + jnp.asarray(1e-12, dtype=dtype)
                dist = jnp.sqrt(r2)
                se = _pl_load(es_r, (b_id * bonded.s_es + so,), mask=in_e, other=one)
                ee = _pl_load(ee_r, (b_id * bonded.s_ee + so,), mask=in_e, other=zero)
                qe = _pl_load(eq_r, (b_id * bonded.s_eq + so,), mask=in_e, other=zero)
                ss = jnp.where(v, jnp.maximum(se, jnp.asarray(1e-4, dtype=dtype)), one)
                _oml_e = jnp.maximum(one - lam_v, zero)
                _oml_e_pow = one
                for _ in range(int(softcore_exponent)):
                    _oml_e_pow = _oml_e_pow * _oml_e
                st = jnp.asarray(softcore_alpha, dtype=dtype) * _oml_e_pow
                _r_rat = dist / ss
                _r2_lj = _r_rat * _r_rat
                r6 = _r2_lj * _r2_lj * _r2_lj
                id1 = one / (st + r6 + jnp.asarray(1e-12, dtype=dtype))
                id2 = id1 * id1
                ec = coul * qe / dist
                de_r = (me / r2) * (four * ee * lam_v * (id2 - two * id2 * id1) * (six * r6) - ec)
                fi = _scale3(jnp.where(v, zero - de_r, zero), dv)
                _add_f(mi, fi, v)
                _add_f(mj, _scale3(zero - one, fi), v)
                return jnp.sum(me * (four * ee * lam_v * (id2 - id1) + ec))

            return jax.lax.cond(
                jnp.max((in_e & (mv > zero)).astype(jnp.int32)) > 0,
                _ev,
                lambda z: z,
                (p_val - p_val).astype(dtype),
            )

        def _do_cmap(p_val):
            offs = (p_val - o_c0) * _BLOCK_B + jnp.arange(_BLOCK_B, dtype=jnp.int32)
            in_c = offs < bonded.C_real
            so = jnp.minimum(offs, max(bonded.C_real - 1, 0))
            mv = _pl_load(cm_r, (b_id * bonded.s_cm + so,), mask=in_c, other=zero)

            def _ev(_):
                inv_del = one / jnp.asarray(2.0 * jnp.pi / bonded.G_cmap, dtype=dtype)
                i0 = _pl_load(c0_r, (b_id * bonded.s_ct + so,), mask=in_c, other=-1)
                i1 = _pl_load(c1_r, (b_id * bonded.s_ct + so,), mask=in_c, other=-1)
                i2 = _pl_load(c2_r, (b_id * bonded.s_ct + so,), mask=in_c, other=-1)
                i3 = _pl_load(c3_r, (b_id * bonded.s_ct + so,), mask=in_c, other=-1)
                i4 = _pl_load(c4_r, (b_id * bonded.s_ct + so,), mask=in_c, other=-1)
                v = in_c & (mv > zero) & (i0 >= 0) & (i0 < n_act) & (i1 >= 0) & (i1 < n_act) & (i2 >= 0) & (i2 < n_act) & (i3 >= 0) & (i3 < n_act) & (i4 >= 0) & (i4 < n_act)
                me = jnp.where(v, mv, zero)
                m0 = _map_m(jnp.where(v, jnp.clip(i0, 0, max_atom), 0), v)
                m1 = _map_m(jnp.where(v, jnp.clip(i1, 0, max_atom), 0), v)
                m2 = _map_m(jnp.where(v, jnp.clip(i2, 0, max_atom), 0), v)
                m3 = _map_m(jnp.where(v, jnp.clip(i3, 0, max_atom), 0), v)
                m4 = _map_m(jnp.where(v, jnp.clip(i4, 0, max_atom), 0), v)
                r0, r1, r2_p, r3, r4 = _load_r(m0), _load_r(m1), _load_r(m2), _load_r(m3), _load_r(m4)
                phi, dp0, dp1, dp2, dp3 = _torsion_angle_and_atom_grads_vec3(r0, r1, r2_p, r3, v, box_xyz, True, False)
                psi, ds1, ds2, ds3, ds4 = _torsion_angle_and_atom_grads_vec3(r1, r2_p, r3, r4, v, box_xyz, True, False)
                th1, th2 = (psi, phi) if cmap_first_is_psi else (phi, psi)
                t1s = th1 + two_pi
                t2s = th2 + two_pi
                q1 = (t1s - two_pi * jnp.floor(t1s / two_pi)) * inv_del
                q2 = (t2s - two_pi * jnp.floor(t2s / two_pi)) * inv_del
                g1r = jnp.floor(q1).astype(jnp.int32)
                g2r = jnp.floor(q2).astype(jnp.int32)
                ms = jnp.where(v, jnp.clip(_pl_load(cm_idx_r, (b_id * bonded.s_cmi + so,), mask=in_c, other=0), 0, max(bonded.N_maps - 1, 0)), 0)
                b_idx = (b_id * bonded.s_cc) + ((ms * bonded.G_cmap + (g1r % bonded.G_cmap)) * bonded.G_cmap + (g2r % bonded.G_cmap)) * 16
                ep, du, dv_c = _eval_cmap_horner_cell(cc_r, b_idx, q1 - g1r.astype(dtype), q2 - g2r.astype(dtype), dtype)
                dt1 = me * du * inv_del
                dt2 = me * dv_c * inv_del
                dph, dps = (dt2, dt1) if cmap_first_is_psi else (dt1, dt2)
                nph = jnp.where(v, zero - dph, zero)
                nps = jnp.where(v, zero - dps, zero)
                _add_f(m0, _scale3(nph, dp0), v)
                _add_f(m1, _add3(_scale3(nph, dp1), _scale3(nps, ds1)), v)
                _add_f(m2, _add3(_scale3(nph, dp2), _scale3(nps, ds2)), v)
                _add_f(m3, _add3(_scale3(nph, dp3), _scale3(nps, ds3)), v)
                _add_f(m4, _scale3(nps, ds4), v)
                return jnp.sum(me * ep)

            return jax.lax.cond(
                jnp.max((in_c & (mv > zero)).astype(jnp.int32)) > 0,
                _ev,
                lambda z: z,
                (p_val - p_val).astype(dtype),
            )

        groups = []
        if n_blk_b > 0:
            groups.append((o_b1, _do_bonds))
        if n_blk_a > 0:
            groups.append((o_a1, _do_angles))
        if n_blk_d > 0:
            groups.append((o_d1, _do_torsions))
        if n_blk_h > 0:
            groups.append((o_h1, _do_impropers))
        if n_blk_e > 0:
            groups.append((o_e1, _do_exc14))
        if n_blk_c > 0:
            groups.append((o_c1, _do_cmap))

        def _disp_b(gi: int, pv: jax.Array) -> jax.Array:
            if gi == len(groups) - 1:
                return groups[gi][1](pv)
            o_end, fn_g = groups[gi]
            return jax.lax.cond(pv < o_end, fn_g, lambda p: _disp_b(gi + 1, p), pv)

        return _disp_b(0, b_pid)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    n_f_planes = 6 if det_f else 3
    f_plane_dtype = jnp.int32 if det_f else dtype
    f_shape_structs = [jax.ShapeDtypeStruct((B * n_act_pad,), f_plane_dtype) for _ in range(n_f_planes)]
    bonded_args = (
        bonded.b_i, bonded.b_j, bonded.b_r0.astype(dtype), bonded.b_k.astype(dtype), bonded.b_msk.astype(dtype),
        bonded.a_i, bonded.a_j, bonded.a_k, bonded.a_th0.astype(dtype), bonded.a_kval.astype(dtype), bonded.a_msk.astype(dtype),
        bonded.d_i, bonded.d_j, bonded.d_k, bonded.d_l, bonded.d_p0.astype(dtype), bonded.d_p1.astype(dtype), bonded.d_p2.astype(dtype), bonded.d_msk.astype(dtype),
        bonded.h_i, bonded.h_j, bonded.h_k, bonded.h_l, bonded.h_kval.astype(dtype), bonded.h_phi0.astype(dtype), bonded.h_msk.astype(dtype),
        bonded.e_i, bonded.e_j, bonded.e_sig.astype(dtype), bonded.e_eps.astype(dtype), bonded.e_qp.astype(dtype), bonded.e_msk.astype(dtype),
        bonded.c_0, bonded.c_1, bonded.c_2, bonded.c_3, bonded.c_4, bonded.c_midx, bonded.c_coeffs.astype(dtype), bonded.c_msk.astype(dtype),
    )

    def _run_bonded_groups(f_in_planes: tuple[jax.Array, ...]) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        e_bnd_dim = total_bonded_blocks if compute_energy else 1

        def _bonded_groups_kernel(*refs):
            px_r, py_r, pz_r, inv_r, box_r, lam_r = refs[:6]
            b_refs = refs[6:46]
            e_out_r = refs[46 + n_f_planes]
            f_out_refs = refs[46 + n_f_planes + 1 :]
            b_id = pl.program_id(0)
            b_pid = pl.program_id(1)
            es = _eval_bonded_cta(
                b_pid, b_id, px_r, py_r, pz_r, inv_r, box_r, lam_r, *b_refs, f_out_refs=f_out_refs
            )
            if compute_energy:
                z_idx = jnp.zeros((1,), dtype=jnp.int32)
                _pl_store(e_out_r, (b_id * e_bnd_dim + b_pid + z_idx,), es[None])

        bnd_out = pl.pallas_call(
            _bonded_groups_kernel,
            out_shape=[jax.ShapeDtypeStruct((B * e_bnd_dim,), dtype), *f_shape_structs],
            in_specs=[any_spec] * (46 + n_f_planes),
            out_specs=[any_spec] * (1 + n_f_planes),
            grid=(B, total_bonded_blocks),
            input_output_aliases={46 + k: 1 + k for k in range(n_f_planes)},
            interpret=interpret,
            compiler_params=_tile_pairs_compiler_params(B * total_bonded_blocks) if not interpret else None,
            name="morton_bonded_groups",
        )(
            px_m, py_m, pz_m, inv_perm_flat, box_flat, lam_flat,
            *bonded_args,
            *f_in_planes,
        )
        return bnd_out[0], tuple(bnd_out[1:])

    if is_prolate_p1:
        elec_mode = ELEC_MODE_PROLATE_P1
    elif float(pme_alpha) > 0.0:
        elec_mode = ELEC_MODE_EWALD
    elif has_rf:
        elec_mode = ELEC_MODE_RF
    else:
        elec_mode = ELEC_MODE_COULOMB

    if backend == "cuda_ffi":
        require_ffi_nonbonded(
            interpret=interpret,
            in_export=in_exp,
            det_f=det_f,
            dtype=dtype,
            is_triclinic=eff_tri,
            unit_lam=unit_lam,
            has_ljpme=has_ljpme,
            lj_switch_width=float(lj_switch_width),
            elec_mode=elec_mode,
        )
        use_ffi = True
    else:
        use_ffi = can_use_ffi_nonbonded(
            interpret=interpret,
            in_export=in_exp,
            det_f=det_f,
            dtype=dtype,
            is_triclinic=eff_tri,
            unit_lam=unit_lam,
            has_ljpme=has_ljpme,
            lj_switch_width=float(lj_switch_width),
            elec_mode=elec_mode,
            backend=backend,
        )

    if use_ffi:
        ffi_flags = FLAG_UNIT_LAM
        if compute_energy:
            ffi_flags |= FLAG_COMPUTE_ENERGY
        if bool(include_pme_excl_erf):
            ffi_flags |= FLAG_INCLUDE_EXCL_ERF
        if is_geom:
            ffi_flags |= FLAG_IS_GEOM
        if has_chunk_mask:
            ffi_flags |= FLAG_HAS_CHUNK_MASK

        e_nb, fx_nb, fy_nb, fz_nb = ffi_nonbonded_tile_pairs_fwd(
            px_m, py_m, pz_m, q_m, sig_eff_m, sq_eps_m, mask_m,
            tp_i_flat, tp_j_flat, ef_flat, e14_flat, n_valid_flat, box_flat, lam_flat, cmask_flat,
            B=B,
            n_act_pad=n_act_pad,
            n_act_blocks=n_act_blocks,
            max_pairs=max_pairs,
            tp_group=eff_tp_group,
            s_q=s_q,
            s_sig=s_sig,
            s_eps=s_eps,
            s_msk=s_msk,
            s_box=s_box,
            s_lam=s_lam,
            elec_mode=elec_mode,
            flags=ffi_flags,
            pme_alpha=float(pme_alpha),
            cutoff=float(cutoff),
            coulomb_constant=float(coulomb_constant),
            lj_switch_width=float(lj_switch_width),
            softcore_alpha=float(softcore_alpha),
            softcore_exponent=int(softcore_exponent),
            lj_pme_alpha=lj_alpha_f,
            scale_14_vdw=float(scale_14_vdw),
            scale_14_elec=float(scale_14_elec),
            k_rf=float(k_rf_f),
            c_rf=float(c_rf_f),
            cutoff_elec=float(cutoff_elec_f),
        )
        f_planes: tuple[jax.Array, ...] = (fx_nb, fy_nb, fz_nb)
        if total_bonded_blocks > 0:
            e_bnd_blk, f_planes = _run_bonded_groups(f_planes)
            e_sum = (
                e_nb + jnp.sum(e_bnd_blk.reshape(B, total_bonded_blocks), axis=-1)
                if compute_energy
                else jnp.zeros((B,), dtype=dtype)
            )
        else:
            e_sum = e_nb if compute_energy else jnp.zeros((B,), dtype=dtype)
    elif sep_b:
        f_init_planes = tuple(jnp.zeros((B * n_act_pad,), dtype=f_plane_dtype) for _ in range(n_f_planes))
        e_tp_dim = n_tp_blocks if compute_energy else 1

        def _tile_pairs_kernel(*refs):
            (
                px_r, py_r, pz_r, q_r, sig_r, eps_r, msk_r,
                tpi_r, tpj_r, ef_r, e14_r, nval_r, box_r, lam_r, cmask_r,
            ) = refs[:15]
            e_out_r = refs[15 + n_f_planes]
            f_out_refs = refs[15 + n_f_planes + 1 :]
            b_id = pl.program_id(0)
            tp_pid = pl.program_id(1)
            e_tp = _eval_tp_cta(
                tp_pid, b_id, px_r, py_r, pz_r, q_r, sig_r, eps_r, msk_r,
                tpi_r, tpj_r, ef_r, e14_r, nval_r, box_r, lam_r, cmask_r, f_out_refs,
            )
            if compute_energy:
                z_idx = jnp.zeros((1,), dtype=jnp.int32)
                _pl_store(e_out_r, (b_id * e_tp_dim + tp_pid + z_idx,), e_tp[None])

        tp_out = pl.pallas_call(
            _tile_pairs_kernel,
            out_shape=[jax.ShapeDtypeStruct((B * e_tp_dim,), dtype), *f_shape_structs],
            in_specs=[any_spec] * (15 + n_f_planes),
            out_specs=[any_spec] * (1 + n_f_planes),
            grid=(B, n_tp_blocks),
            input_output_aliases={15 + k: 1 + k for k in range(n_f_planes)},
            interpret=interpret,
            compiler_params=_tile_pairs_compiler_params(B * n_tp_blocks) if not interpret else None,
            name="morton_tile_pairs_direct",
        )(
            px_m, py_m, pz_m, q_m, sig_eff_m, sq_eps_m, mask_m,
            tp_i_flat, tp_j_flat, ef_flat, e14_flat, n_valid_flat, box_flat, lam_flat, cmask_flat,
            *f_init_planes,
        )
        e_tp_blk = tp_out[0]
        f_planes = tuple(tp_out[1:])

        if total_bonded_blocks > 0:
            e_bnd_dim = total_bonded_blocks
            e_bnd_blk, f_planes = _run_bonded_groups(f_planes)
            e_all_blk = (
                jnp.concatenate(
                    [e_tp_blk.reshape(B, e_tp_dim), e_bnd_blk.reshape(B, e_bnd_dim)],
                    axis=-1,
                )
                if compute_energy
                else e_tp_blk.reshape(B, 1)
            )
        else:
            e_all_blk = e_tp_blk.reshape(B, e_tp_dim)
        e_sum = jnp.sum(e_all_blk, axis=-1) if compute_energy else jnp.zeros((B,), dtype=dtype)
    else:
        f_init_planes = tuple(jnp.zeros((B * n_act_pad,), dtype=f_plane_dtype) for _ in range(n_f_planes))
        e_out_dim = total_blocks if compute_energy else 1

        def _fused_kernel(*refs):
            (
                px_r, py_r, pz_r, q_r, sig_r, eps_r, msk_r, inv_r,
                tpi_r, tpj_r, ef_r, e14_r, nval_r, box_r, lam_r, cmask_r,
            ) = refs[:16]
            b_refs = refs[16:56]
            e_out_r = refs[56 + n_f_planes]
            f_out_refs = refs[56 + n_f_planes + 1 :]
            b_id = pl.program_id(0)
            pid = pl.program_id(1)
            z_idx = jnp.zeros((1,), dtype=jnp.int32)

            def _do_tp(tp_pid):
                e_tp = _eval_tp_cta(
                    tp_pid, b_id, px_r, py_r, pz_r, q_r, sig_r, eps_r, msk_r,
                    tpi_r, tpj_r, ef_r, e14_r, nval_r, box_r, lam_r, cmask_r, f_out_refs,
                )
                if compute_energy:
                    _pl_store(e_out_r, (b_id * e_out_dim + tp_pid + z_idx,), e_tp[None])
                return tp_pid - tp_pid

            def _do_bnd(b_pid):
                es = _eval_bonded_cta(
                    b_pid, b_id, px_r, py_r, pz_r, inv_r, box_r, lam_r, *b_refs, f_out_refs=f_out_refs
                )
                if compute_energy:
                    _pl_store(e_out_r, (b_id * e_out_dim + n_tp_blocks + b_pid + z_idx,), es[None])
                return b_pid - b_pid

            if total_bonded_blocks > 0:
                _ = jax.lax.cond(pid < n_tp_blocks, _do_tp, lambda p: _do_bnd(p - n_tp_blocks), pid)
            else:
                _ = _do_tp(pid)

        fused_out = pl.pallas_call(
            _fused_kernel,
            out_shape=[jax.ShapeDtypeStruct((B * e_out_dim,), dtype), *f_shape_structs],
            in_specs=[any_spec] * (56 + n_f_planes),
            out_specs=[any_spec] * (1 + n_f_planes),
            grid=(B, total_blocks),
            input_output_aliases={56 + k: 1 + k for k in range(n_f_planes)},
            interpret=interpret,
            compiler_params=_tile_pairs_compiler_params(B * total_blocks) if not interpret else None,
            name="morton_bonded_and_tile_pairs_fused" if in_exp else "pallas_bonded_and_tile_pairs_fused",
        )(
            px_m, py_m, pz_m, q_m, sig_eff_m, sq_eps_m, mask_m, inv_perm_flat,
            tp_i_flat, tp_j_flat, ef_flat, e14_flat, n_valid_flat, box_flat, lam_flat, cmask_flat,
            *bonded_args,
            *f_init_planes,
        )
        e_blk = fused_out[0]
        f_planes = fused_out[1:]
        e_sum = jnp.sum(e_blk.reshape(B, e_out_dim), axis=-1) if compute_energy else jnp.zeros((B,), dtype=dtype)

    if det_f:
        fx_m = _reconstruct_hi_lo_i32_to_f32(f_planes[0], f_planes[3])
        fy_m = _reconstruct_hi_lo_i32_to_f32(f_planes[1], f_planes[4])
        fz_m = _reconstruct_hi_lo_i32_to_f32(f_planes[2], f_planes[5])
    else:
        fx_m, fy_m, fz_m = f_planes[0], f_planes[1], f_planes[2]
    return e_sum, fx_m, fy_m, fz_m


def _box_to_6_batch(
    box: jax.Array,
    B: int,
    dtype: jax.typing.DTypeLike = jnp.float32,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Convert orthorhombic or lower-triangular triclinic ``box`` to ``(B, 6)`` ``[ax, by, cz, bx, cx, cy]``."""
    b_arr = jnp.asarray(box, dtype=dtype)
    if b_arr.ndim >= 1 and int(b_arr.shape[-1]) == 6:
        b2 = b_arr if b_arr.ndim == 2 else b_arr[None, :]
        return jnp.broadcast_to(b2, (B, 6))
    eff_tri = _infer_is_triclinic_tp(b_arr, B, is_triclinic)
    if eff_tri:
        mat_b = _normalize_tp_box_batch(b_arr, B, dtype, is_triclinic=True)
        return jnp.stack(
            [
                mat_b[:, 0, 0],
                mat_b[:, 1, 1],
                mat_b[:, 2, 2],
                mat_b[:, 1, 0],
                mat_b[:, 2, 0],
                mat_b[:, 2, 1],
            ],
            axis=-1,
        )
    vec_b = _normalize_tp_box_batch(b_arr, B, dtype, is_triclinic=False)
    return jnp.concatenate([vec_b, jnp.zeros_like(vec_b)], axis=-1)


def _box6_grad_to_input_shape(  # noqa: PLR0911
    d_box6_b: jax.Array,
    box_orig: jax.Array,
    B: int,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Project ``(B, 6)`` ``[d_ax, d_by, d_cz, d_bx, d_cx, d_cy]`` cotangents back onto ``box_orig.shape``."""
    out_dt = box_orig.dtype
    sh = box_orig.shape
    if len(sh) >= 1 and sh[-1] == 6:
        res = d_box6_b if (len(sh) == 2 and sh[0] == B) else jnp.sum(d_box6_b, axis=0).reshape(sh)
        return res.astype(out_dt)

    d_ax = d_box6_b[:, 0]
    d_by = d_box6_b[:, 1]
    d_cz = d_box6_b[:, 2]
    d_bx = d_box6_b[:, 3]
    d_cx = d_box6_b[:, 4]
    d_cy = d_box6_b[:, 5]
    z = jnp.zeros_like(d_ax)

    eff_tri = _infer_is_triclinic_tp(box_orig, B, is_triclinic)
    if len(sh) == 3 and sh[-2:] == (3, 3):
        mat_b = jnp.stack(
            [
                jnp.stack([d_ax, z, z], axis=-1),
                jnp.stack([d_bx, d_by, z], axis=-1),
                jnp.stack([d_cx, d_cy, d_cz], axis=-1),
            ],
            axis=-2,
        )
        res = mat_b if sh[0] == B else jnp.sum(mat_b, axis=0, keepdims=True)
        return res.astype(out_dt)
    if len(sh) == 2 and sh == (3, 3):
        if eff_tri:
            mat_b = jnp.stack(
                [
                    jnp.stack([d_ax, z, z], axis=-1),
                    jnp.stack([d_bx, d_by, z], axis=-1),
                    jnp.stack([d_cx, d_cy, d_cz], axis=-1),
                ],
                axis=-2,
            )
            return jnp.sum(mat_b, axis=0).astype(out_dt)
        d3 = jnp.stack([d_ax, d_by, d_cz], axis=-1)
        if B == 3:
            is_diag = (
                (box_orig[0, 1] == 0)
                & (box_orig[0, 2] == 0)
                & (box_orig[1, 0] == 0)
                & (box_orig[1, 2] == 0)
                & (box_orig[2, 0] == 0)
                & (box_orig[2, 1] == 0)
            )
            return jnp.where(is_diag, jnp.diag(jnp.sum(d3, axis=0)), d3).astype(out_dt)
        return jnp.diag(jnp.sum(d3, axis=0)).astype(out_dt)
    if len(sh) >= 1 and sh[-1] == 9:
        flat9 = jnp.stack([d_ax, z, z, d_bx, d_by, z, d_cx, d_cy, d_cz], axis=-1)
        res = flat9 if (len(sh) == 2 and sh[0] == B) else jnp.sum(flat9, axis=0).reshape(sh)
        return res.astype(out_dt)
    d3 = jnp.stack([d_ax, d_by, d_cz], axis=-1)
    res = d3 if (len(sh) == 2 and sh[0] == B) else jnp.sum(d3, axis=0).reshape(sh)
    return res.astype(out_dt)


def _pure_jax_bonded_box_grad(
    B: int,
    pos_b: jax.Array,
    inv_perm: jax.Array,
    box6_b: jax.Array,
    lam_arr: jax.Array,
    bonded: FusedBondedBuffers,
    g_b: jax.Array,
    *,
    n_act: int,
    coulomb_constant: float,
    softcore_alpha: float,
    softcore_exponent: int,
    dist_eps: float,
    b0_is_ji: bool,
    angle_regularization_mode: str,
    cmap_first_is_psi: bool,
) -> jax.Array:
    """Analytical ``(B, 6)`` ``dE_bonded / d(box6)`` for periodic bonded groups in O(N_bonded) memory."""
    has_any = (
        bonded.B_real + bonded.A_real + bonded.D_real + bonded.H_real + bonded.E_real + bonded.C_real
    ) > 0
    if not has_any:
        return jnp.zeros_like(box6_b)

    dtype = box6_b.dtype
    inv_b = inv_perm.reshape(B, -1) if int(inv_perm.size) >= B * pos_b.shape[1] else jnp.broadcast_to(inv_perm.reshape(1, -1), (B, pos_b.shape[1]))
    lam_b = jnp.broadcast_to(lam_arr.reshape(-1), (B,)).astype(dtype)
    max_atom = max(n_act - 1, 0)

    def _bonded_e_from_box6(b6_in: jax.Array) -> jax.Array:
        def _one_rep(b_idx: jax.Array) -> jax.Array:
            pos_r = pos_b[b_idx].astype(dtype)
            inv_r = inv_b[b_idx]
            bx6 = b6_in[b_idx]
            box_t = (bx6[0], bx6[1], bx6[2], bx6[3], bx6[4], bx6[5])
            lam_v = lam_b[b_idx]
            zero = jnp.asarray(0.0, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            half = jnp.asarray(0.5, dtype=dtype)
            four = jnp.asarray(4.0, dtype=dtype)
            pi = jnp.asarray(jnp.pi, dtype=dtype)
            two_pi = jnp.asarray(2.0 * jnp.pi, dtype=dtype)
            e_acc = zero

            def _ld_r(a_idx, v_m):
                m_i = jnp.where(v_m, inv_r[jnp.clip(a_idx, 0, max_atom)], 0)
                p = pos_r[m_i]
                return (p[..., 0], p[..., 1], p[..., 2])

            if bonded.B_real > 0:
                o_b = jnp.arange(bonded.B_real, dtype=jnp.int32)
                ai = bonded.b_i[b_idx * bonded.s_bi + o_b]
                aj = bonded.b_j[b_idx * bonded.s_bi + o_b]
                mv = bonded.b_msk[b_idx * bonded.s_bm + o_b].astype(dtype)
                r0 = bonded.b_r0[b_idx * bonded.s_bp + o_b].astype(dtype)
                kb = bonded.b_k[b_idx * bonded.s_bp + o_b].astype(dtype)
                v = (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act)
                dv = _min_image3(_sub3(_ld_r(ai, v), _ld_r(aj, v)), box_t, True)
                dist = jnp.sqrt(_dot3(dv, dv) + jnp.asarray(dist_eps, dtype=dtype))
                df = dist - r0
                e_acc = e_acc + jnp.sum(jnp.where(v, half * mv * kb * df * df, zero))

            if bonded.A_real > 0:
                o_a = jnp.arange(bonded.A_real, dtype=jnp.int32)
                ai = bonded.a_i[b_idx * bonded.s_ai + o_a]
                aj = bonded.a_j[b_idx * bonded.s_ai + o_a]
                ak = bonded.a_k[b_idx * bonded.s_ai + o_a]
                mv = bonded.a_msk[b_idx * bonded.s_am + o_a].astype(dtype)
                th0 = bonded.a_th0[b_idx * bonded.s_ap + o_a].astype(dtype)
                ka = bonded.a_kval[b_idx * bonded.s_ap + o_a].astype(dtype)
                v = (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ak >= 0) & (ak < n_act)
                rj = _ld_r(aj, v)
                v_ji = _min_image3(_sub3(_ld_r(ai, v), rj), box_t, True)
                v_jk = _min_image3(_sub3(_ld_r(ak, v), rj), box_t, True)
                eps_v = jnp.asarray(max(dist_eps, 1e-20), dtype=dtype)
                d_ji = jnp.sqrt(_dot3(v_ji, v_ji) + eps_v)
                d_jk = jnp.sqrt(_dot3(v_jk, v_jk) + eps_v)
                dot_ik = _dot3(v_ji, v_jk)
                if angle_regularization_mode == "openmm_cross":
                    cp = _cross3(v_ji, v_jk)
                    rcp = jnp.sqrt(jnp.maximum(_dot3(cp, cp), jnp.asarray(1e-24, dtype=dtype)))
                    dth = jnp.arctan2(rcp, dot_ik) - th0
                else:
                    cr = dot_ik / (d_ji * d_jk + jnp.asarray(1e-8, dtype=dtype))
                    clim = jnp.asarray(0.999999, dtype=dtype)
                    dth = jnp.arccos(jnp.clip(cr, zero - clim, clim)) - th0
                e_acc = e_acc + jnp.sum(jnp.where(v, half * mv * ka * dth * dth, zero))

            if bonded.D_real > 0:
                o_d = jnp.arange(bonded.D_real, dtype=jnp.int32)
                ai = bonded.d_i[b_idx * bonded.s_di + o_d]
                aj = bonded.d_j[b_idx * bonded.s_di + o_d]
                ak = bonded.d_k[b_idx * bonded.s_di + o_d]
                al = bonded.d_l[b_idx * bonded.s_di + o_d]
                mv = bonded.d_msk[b_idx * bonded.s_dm + o_d].astype(dtype)
                p0_d = bonded.d_p0[b_idx * bonded.s_dp + o_d].astype(dtype)
                p1_d = bonded.d_p1[b_idx * bonded.s_dp + o_d].astype(dtype)
                p2_d = bonded.d_p2[b_idx * bonded.s_dp + o_d].astype(dtype)
                v = (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ak >= 0) & (ak < n_act) & (al >= 0) & (al < n_act)
                phi, _, _, _, _ = _torsion_angle_and_atom_grads_vec3(
                    _ld_r(ai, v), _ld_r(aj, v), _ld_r(ak, v), _ld_r(al, v), v, box_t, True, b0_is_ji
                )
                e_acc = e_acc + jnp.sum(jnp.where(v, mv * p2_d * (one + jnp.cos(p0_d * phi - p1_d)), zero))

            if bonded.H_real > 0:
                o_h = jnp.arange(bonded.H_real, dtype=jnp.int32)
                ai = bonded.h_i[b_idx * bonded.s_hi + o_h]
                aj = bonded.h_j[b_idx * bonded.s_hi + o_h]
                ak = bonded.h_k[b_idx * bonded.s_hi + o_h]
                al = bonded.h_l[b_idx * bonded.s_hi + o_h]
                mv = bonded.h_msk[b_idx * bonded.s_hm + o_h].astype(dtype)
                kh = bonded.h_kval[b_idx * bonded.s_hp + o_h].astype(dtype)
                ph0 = bonded.h_phi0[b_idx * bonded.s_hp + o_h].astype(dtype)
                v = (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ak >= 0) & (ak < n_act) & (al >= 0) & (al < n_act)
                phi, _, _, _, _ = _torsion_angle_and_atom_grads_vec3(
                    _ld_r(ai, v), _ld_r(aj, v), _ld_r(ak, v), _ld_r(al, v), v, box_t, True, b0_is_ji
                )
                drw = phi - ph0 + pi
                dph = drw - two_pi * jnp.floor(drw / two_pi) - pi
                e_acc = e_acc + jnp.sum(jnp.where(v, mv * kh * dph * dph, zero))

            if bonded.E_real > 0:
                o_e = jnp.arange(bonded.E_real, dtype=jnp.int32)
                ai = bonded.e_i[b_idx * bonded.s_ep + o_e]
                aj = bonded.e_j[b_idx * bonded.s_ep + o_e]
                mv = bonded.e_msk[b_idx * bonded.s_em + o_e].astype(dtype)
                se = bonded.e_sig[b_idx * bonded.s_es + o_e].astype(dtype)
                ee = bonded.e_eps[b_idx * bonded.s_ee + o_e].astype(dtype)
                qe = bonded.e_qp[b_idx * bonded.s_eq + o_e].astype(dtype)
                v = (mv > zero) & (ai >= 0) & (ai < n_act) & (aj >= 0) & (aj < n_act) & (ai != aj)
                dv = _min_image3(_sub3(_ld_r(ai, v), _ld_r(aj, v)), box_t, True)
                dist = jnp.sqrt(_dot3(dv, dv) + jnp.asarray(1e-12, dtype=dtype))
                ss = jnp.where(v, jnp.maximum(se, jnp.asarray(1e-4, dtype=dtype)), one)
                oml = jnp.maximum(one - lam_v, zero)
                oml_p = one
                for _ in range(int(softcore_exponent)):
                    oml_p = oml_p * oml
                st = jnp.asarray(softcore_alpha, dtype=dtype) * oml_p
                r_rat = dist / ss
                r2_lj = r_rat * r_rat
                r6 = r2_lj * r2_lj * r2_lj
                id1 = one / (st + r6 + jnp.asarray(1e-12, dtype=dtype))
                ec = jnp.asarray(coulomb_constant, dtype=dtype) * qe / dist
                e_acc = e_acc + jnp.sum(jnp.where(v, mv * (four * ee * lam_v * (id1 * id1 - id1) + ec), zero))

            if bonded.C_real > 0:
                o_c = jnp.arange(bonded.C_real, dtype=jnp.int32)
                i0 = bonded.c_0[b_idx * bonded.s_ct + o_c]
                i1 = bonded.c_1[b_idx * bonded.s_ct + o_c]
                i2 = bonded.c_2[b_idx * bonded.s_ct + o_c]
                i3 = bonded.c_3[b_idx * bonded.s_ct + o_c]
                i4 = bonded.c_4[b_idx * bonded.s_ct + o_c]
                mv = bonded.c_msk[b_idx * bonded.s_cm + o_c].astype(dtype)
                v = (
                    (mv > zero)
                    & (i0 >= 0) & (i0 < n_act)
                    & (i1 >= 0) & (i1 < n_act)
                    & (i2 >= 0) & (i2 < n_act)
                    & (i3 >= 0) & (i3 < n_act)
                    & (i4 >= 0) & (i4 < n_act)
                )
                r0_c, r1_c, r2_c, r3_c, r4_c = (
                    _ld_r(i0, v), _ld_r(i1, v), _ld_r(i2, v), _ld_r(i3, v), _ld_r(i4, v)
                )
                phi, _, _, _, _ = _torsion_angle_and_atom_grads_vec3(r0_c, r1_c, r2_c, r3_c, v, box_t, True, False)
                psi, _, _, _, _ = _torsion_angle_and_atom_grads_vec3(r1_c, r2_c, r3_c, r4_c, v, box_t, True, False)
                th1, th2 = (psi, phi) if cmap_first_is_psi else (phi, psi)
                inv_del = one / jnp.asarray(2.0 * jnp.pi / bonded.G_cmap, dtype=dtype)
                q1 = ((th1 + two_pi) - two_pi * jnp.floor((th1 + two_pi) / two_pi)) * inv_del
                q2 = ((th2 + two_pi) - two_pi * jnp.floor((th2 + two_pi) / two_pi)) * inv_del
                g1r = jnp.floor(q1).astype(jnp.int32)
                g2r = jnp.floor(q2).astype(jnp.int32)
                ms = jnp.where(v, jnp.clip(bonded.c_midx[b_idx * bonded.s_cmi + o_c], 0, max(bonded.N_maps - 1, 0)), 0)
                base_c = (b_idx * bonded.s_cc) + ((ms * bonded.G_cmap + (g1r % bonded.G_cmap)) * bonded.G_cmap + (g2r % bonded.G_cmap)) * 16
                u_c = q1 - g1r.astype(dtype)
                v_c = q2 - g2r.astype(dtype)
                ep_c = zero
                for ii in range(3, -1, -1):
                    row_v = zero
                    for jj in range(3, -1, -1):
                        row_v = bonded.c_coeffs[base_c + ii * 4 + jj].astype(dtype) + v_c * row_v
                    ep_c = row_v + u_c * ep_c
                e_acc = e_acc + jnp.sum(jnp.where(v, mv * ep_c, zero))
            return e_acc

        e_vec = jax.vmap(_one_rep)(jnp.arange(B, dtype=jnp.int32))
        return jnp.sum(e_vec * g_b.astype(dtype))

    return jax.grad(_bonded_e_from_box6)(box6_b)


@overload
def pallas_tile_pairs_param_grads(
    B: int,
    in_b: tuple[bool, ...],
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    atom_mask: jax.Array,
    tile_pairs: jax.Array,
    excl_full_mask: jax.Array,
    excl_14_mask: jax.Array,
    box: jax.Array,
    lam_arr: jax.Array,
    upstream_g: jax.Array,
    *,
    has_box: bool,
    pme_alpha: float,
    cutoff: float,
    coulomb_constant: float,
    lj_switch_width: float,
    softcore_alpha: float,
    softcore_exponent: int,
    include_pme_excl_erf: bool,
    scale_14_vdw: float,
    scale_14_elec: float,
    rf_dielectric: float | None = None,
    lj_combining_rule: str = "lorentz_berthelot",
    lj_pme_alpha: float = 0.0,
    include_ljpme_excl: bool = False,
    is_triclinic: bool = False,
    return_box_grad: Literal[False] = False,
    interpret: bool | None = None,
    electrostatic_splitting: str = "ewald",
    cutoff_elec: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def pallas_tile_pairs_param_grads(
    B: int,
    in_b: tuple[bool, ...],
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    atom_mask: jax.Array,
    tile_pairs: jax.Array,
    excl_full_mask: jax.Array,
    excl_14_mask: jax.Array,
    box: jax.Array,
    lam_arr: jax.Array,
    upstream_g: jax.Array,
    *,
    has_box: bool,
    pme_alpha: float,
    cutoff: float,
    coulomb_constant: float,
    lj_switch_width: float,
    softcore_alpha: float,
    softcore_exponent: int,
    include_pme_excl_erf: bool,
    scale_14_vdw: float,
    scale_14_elec: float,
    rf_dielectric: float | None = None,
    lj_combining_rule: str = "lorentz_berthelot",
    lj_pme_alpha: float = 0.0,
    include_ljpme_excl: bool = False,
    is_triclinic: bool = False,
    return_box_grad: Literal[True],
    interpret: bool | None = None,
    electrostatic_splitting: str = "ewald",
    cutoff_elec: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


def pallas_tile_pairs_param_grads(  # noqa: PLR0913
    B: int,
    in_b: tuple[bool, ...],
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    atom_mask: jax.Array,
    tile_pairs: jax.Array,
    excl_full_mask: jax.Array,
    excl_14_mask: jax.Array,
    box: jax.Array,
    lam_arr: jax.Array,
    upstream_g: jax.Array,
    *,
    has_box: bool,
    pme_alpha: float,
    cutoff: float,
    coulomb_constant: float,
    lj_switch_width: float,
    softcore_alpha: float,
    softcore_exponent: int,
    include_pme_excl_erf: bool,
    scale_14_vdw: float,
    scale_14_elec: float,
    rf_dielectric: float | None = None,
    lj_combining_rule: str = "lorentz_berthelot",
    lj_pme_alpha: float = 0.0,
    include_ljpme_excl: bool = False,
    is_triclinic: bool = False,
    return_box_grad: bool = False,
    interpret: bool | None = None,
    electrostatic_splitting: str = "ewald",
    cutoff_elec: float | None = None,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
):
    """MK-73 + v3.9: Native O(N) memory 2D-grid Pallas parameter & box gradient kernel for 32x32 tile pairs."""
    comb_rule_bwd = _normalize_lj_combining_rule(lj_combining_rule)
    is_geom_bwd = comb_rule_bwd == "geometric"
    splitting_bwd = _normalize_electrostatic_splitting(electrostatic_splitting)
    is_prolate_p1_bwd = splitting_bwd == "prolate_p1"
    lj_alpha_bwd = float(lj_pme_alpha)
    has_ljpme_bwd = lj_alpha_bwd > 0.0
    inc_ljpme_ex_bwd = bool(include_ljpme_excl)
    has_fin_cut_bwd = float(cutoff) < 1.0e15
    cutoff_elec_bwd = _eff_cutoff_elec(cutoff, cutoff_elec)
    if is_prolate_p1_bwd and (cutoff_elec_bwd <= 0.0 or not has_fin_cut_bwd):
        raise ValueError(
            f"electrostatic_splitting='prolate_p1' requires a finite positive cutoff, got {cutoff!r}."
        )
    l6_rc_bwd = (
        _ewald_p6_lr_host(lj_alpha_bwd, float(cutoff) * float(cutoff))
        if (has_ljpme_bwd and has_fin_cut_bwd)
        else 0.0
    )
    keep_excl_bwd = bool(include_pme_excl_erf) or (has_ljpme_bwd and inc_ljpme_ex_bwd)
    interpret = ((not _triton_gpu_available()) if interpret is None else bool(interpret)) or in_export_context()
    b_pos, b_q, b_sig, b_eps, b_mask, b_tp, b_ef, b_e14, b_box, b_lam = in_b
    has_rf_bwd = (not is_prolate_p1_bwd) and (pme_alpha <= 0.0) and (rf_dielectric is not None)
    k_rf_bwd, c_rf_bwd = reaction_field_k_c(cutoff, rf_dielectric) if has_rf_bwd and rf_dielectric is not None else (0.0, 0.0)
    N_orig = int(positions.shape[1] if b_pos else positions.shape[0])
    M_pairs = int(tile_pairs.shape[1] if b_tp else tile_pairs.shape[0])
    n_blocks = max(1, (N_orig + _NB_BLOCK_N - 1) // _NB_BLOCK_N)
    N = n_blocks * _NB_BLOCK_N
    pad_n = N - N_orig
    dtype = jnp.float64 if (interpret and positions.dtype == jnp.float64) else jnp.float32

    def _pad_a(a, batched, fill=0):
        x = a if batched else a[None, ...]
        if pad_n > 0:
            pw = ((0, 0), (0, pad_n)) + ((0, 0),) * (x.ndim - 2)
            x = jnp.pad(x, pw, constant_values=fill)
        return x

    pos_p = _pad_a(positions.astype(dtype), b_pos, 0.0)
    q_p = _pad_a(charges.astype(dtype), b_q, 0.0)
    sig_p = _pad_a(sigmas.astype(dtype), b_sig, 1.0)
    eps_p = _pad_a(epsilons.astype(dtype), b_eps, 0.0)
    msk_p = _pad_a(atom_mask.astype(jnp.int32), b_mask, 0)
    tp_b = tile_pairs if b_tp else tile_pairs[None, ...]
    ef_b = excl_full_mask if b_ef else excl_full_mask[None, ...]
    e14_b = excl_14_mask if b_e14 else excl_14_mask[None, ...]
    box6_b = (
        _box_to_6_batch(box, B, dtype, is_triclinic=is_triclinic)
        if has_box
        else jnp.zeros((B, 6), dtype=dtype)
    )
    lam_b = (lam_arr.reshape(B) if b_lam else lam_arr.reshape(1)).astype(dtype)
    g_b = jnp.broadcast_to(jnp.asarray(upstream_g, dtype=dtype).reshape(-1), (B,))

    tp_grp = 4
    n_pblk = max(1, (M_pairs + tp_grp - 1) // tp_grp)
    z_dq = jnp.zeros((B * N,), dtype=dtype)
    z_ds = jnp.zeros((B * N,), dtype=dtype)
    z_de = jnp.zeros((B * N,), dtype=dtype)

    def _bwd_kernel(  # noqa: PLR0913
        px_r, py_r, pz_r, q_r, sig_r, eps_r, msk_r,
        tpi_r, tpj_r, ef_r, e14_r, box_r, lam_r, g_r,
        dq_in, ds_in, de_in,
        dq_out, ds_out, de_out, dl_out, dbx_out,
    ):
        del dq_in, ds_in, de_in
        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        z0 = jnp.zeros((1,), dtype=jnp.int32)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        four = jnp.asarray(4.0, dtype=dtype)
        two_sqrt_pi = jnp.asarray(1.1283791670955126, dtype=dtype)

        bp = (b_id if b_pos else 0) * N
        bq = (b_id if b_q else 0) * N
        bsg = (b_id if b_sig else 0) * N
        bep = (b_id if b_eps else 0) * N
        bmk = (b_id if b_mask else 0) * N
        btp = (b_id if b_tp else 0) * M_pairs
        bef = (b_id if b_ef else 0) * M_pairs * _NB_BLOCK_N
        be14 = (b_id if b_e14 else 0) * M_pairs * _NB_BLOCK_N
        bbx = b_id * 6
        blm = b_id if b_lam else 0
        out_b = b_id * N

        gv = _pl_load(g_r, (b_id + z0,))[0]
        ax = _pl_load(box_r, (bbx + z0,))[0]
        by = _pl_load(box_r, (bbx + jnp.ones((1,), dtype=jnp.int32),))[0]
        cz = _pl_load(box_r, (bbx + jnp.full((1,), 2, dtype=jnp.int32),))[0]
        bx_t = _pl_load(box_r, (bbx + jnp.full((1,), 3, dtype=jnp.int32),))[0]
        cx_t = _pl_load(box_r, (bbx + jnp.full((1,), 4, dtype=jnp.int32),))[0]
        cy_t = _pl_load(box_r, (bbx + jnp.full((1,), 5, dtype=jnp.int32),))[0]
        inv_ax = jnp.where(ax > zero, one / jnp.maximum(ax, jnp.asarray(1e-4, dtype=dtype)), zero) if has_box else zero
        inv_by = jnp.where(by > zero, one / jnp.maximum(by, jnp.asarray(1e-4, dtype=dtype)), zero) if has_box else zero
        inv_cz = jnp.where(cz > zero, one / jnp.maximum(cz, jnp.asarray(1e-4, dtype=dtype)), zero) if has_box else zero

        lam = _pl_load(lam_r, (blm + z0,))[0]
        oml = jnp.maximum(one - lam, zero)
        sc_p = int(softcore_exponent)
        oml_p = one
        oml_pm1 = one
        for _k in range(sc_p):
            if _k == sc_p - 1:
                oml_pm1 = oml_p
            oml_p = oml_p * oml
        soft_lj = jnp.asarray(softcore_alpha, dtype=dtype) * oml_p
        dsoft_dlam = (
            jnp.asarray(-float(softcore_alpha * sc_p), dtype=dtype) * oml_pm1
            if sc_p > 0
            else zero
        )
        s14_v = jnp.asarray(scale_14_vdw, dtype=dtype)
        s14_e = jnp.asarray(scale_14_elec, dtype=dtype)
        cut_lj_sq = jnp.asarray(cutoff * cutoff, dtype=dtype)
        cut_elec_sq = jnp.asarray(
            (cutoff_elec_bwd * cutoff_elec_bwd)
            if (cutoff_elec_bwd < float(cutoff))
            else (float(cutoff) * float(cutoff)),
            dtype=dtype,
        )
        coul_c = jnp.asarray(coulomb_constant, dtype=dtype)
        alpha_c = jnp.asarray(pme_alpha, dtype=dtype)
        inv_rc_bwd_f = 1.0 / float(cutoff_elec_bwd) if is_prolate_p1_bwd else 0.0
        inv_cut_sq_bwd_f = inv_rc_bwd_f * inv_rc_bwd_f
        inv_rc3_bwd_f = inv_rc_bwd_f * inv_cut_sq_bwd_f
        inv_rc_bwd_c = jnp.asarray(inv_rc_bwd_f, dtype=dtype)
        inv_cut_sq_bwd_c = jnp.asarray(inv_cut_sq_bwd_f, dtype=dtype)
        two_inv_rc3_bwd_c = jnp.asarray(2.0 * inv_rc3_bwd_f, dtype=dtype)
        lane32 = jnp.arange(_NB_BLOCK_N, dtype=jnp.int32)
        ut_mask = lane32[:, None] < lane32[None, :]
        bit_sh = lane32[None, :]

        def _step(sk, carry_acc):
            p_idx = pid * tp_grp + sk
            in_p = p_idx < M_pairs
            sp = jnp.where(in_p, p_idx, 0)
            ti = _pl_load(tpi_r, (btp + sp + z0,))[0]
            tj = _pl_load(tpj_r, (btp + sp + z0,))[0]
            v_tp = in_p & (ti >= 0) & (tj >= 0) & (ti < n_blocks) & (tj < n_blocks)

            def _do_p(c_in):
                sti = jnp.clip(ti, 0, n_blocks - 1)
                stj = jnp.clip(tj, 0, n_blocks - 1)
                oi = sti * _NB_BLOCK_N + lane32
                oj = stj * _NB_BLOCK_N + lane32
                mi = (_pl_load(msk_r, (bmk + oi,)) > 0) & (oi < N_orig)
                mj = (_pl_load(msk_r, (bmk + oj,)) > 0) & (oj < N_orig)
                pxi = _pl_load(px_r, (bp + oi,))
                pyi = _pl_load(py_r, (bp + oi,))
                pzi = _pl_load(pz_r, (bp + oi,))
                pxj = _pl_load(px_r, (bp + oj,))
                pyj = _pl_load(py_r, (bp + oj,))
                pzj = _pl_load(pz_r, (bp + oj,))
                fb = _pl_load(ef_r, (bef + sp * _NB_BLOCK_N + lane32,))
                is_full = ((fb[:, None] >> bit_sh) & jnp.int32(1)) != 0
                b14_lim = _pl_load(e14_r, (be14 + sp * _NB_BLOCK_N + lane32,))
                is_14_lim = ((b14_lim[:, None] >> bit_sh) & jnp.int32(1)) != 0
                is_diag = sti == stj
                vp = mi[:, None] & mj[None, :] & jnp.where(is_diag, ut_mask, jnp.bool_(True)) & (
                    True if keep_excl_bwd else (~is_full)
                )
                rdx = pxi[:, None] - pxj[None, :]
                rdy = pyi[:, None] - pyj[None, :]
                rdz = pzi[:, None] - pzj[None, :]
                if has_box:
                    sz = jnp.floor(rdz * inv_cz + half)
                    dxz = rdx - sz * cx_t
                    dyz = rdy - sz * cy_t
                    dz = rdz - sz * cz
                    sy = jnp.floor(dyz * inv_by + half)
                    dxy = dxz - sy * bx_t
                    dy = dyz - sy * by
                    sx = jnp.floor(dxy * inv_ax + half)
                    dx = dxy - sx * ax
                else:
                    sx = sy = sz = zero
                    dx, dy, dz = rdx, rdy, rdz
                r2_raw = dx * dx + dy * dy + dz * dz
                act_lj_geom = vp & (r2_raw < cut_lj_sq)
                act_elec = vp & (r2_raw < cut_elec_sq)
                if keep_excl_bwd:
                    eval_elec = act_elec | (
                        (is_full | is_14_lim) & vp & (r2_raw < cut_lj_sq)
                    )
                else:
                    eval_elec = act_elec
                act = eval_elec | act_lj_geom

                def _act_bwd(acc0):
                    dl0, db0, db1, db2, db3, db4, db5 = acc0
                    qi = _pl_load(q_r, (bq + oi,))
                    qj = _pl_load(q_r, (bq + oj,))
                    sigi = _pl_load(sig_r, (bsg + oi,))
                    sigj = _pl_load(sig_r, (bsg + oj,))
                    epsi = _pl_load(eps_r, (bep + oi,))
                    epsj = _pl_load(eps_r, (bep + oj,))
                    b14 = _pl_load(e14_r, (be14 + sp * _NB_BLOCK_N + lane32,))
                    is_14 = ((b14[:, None] >> bit_sh) & jnp.int32(1)) != 0

                    dist = jnp.sqrt(r2_raw + jnp.asarray(1e-12, dtype=dtype))
                    inv_r = jnp.where(act, one / dist, zero)
                    inv_r2_c = inv_r * inv_r
                    wv = jnp.where(is_full, zero, jnp.where(is_14, s14_v, one))
                    we = jnp.where(is_full, zero, jnp.where(is_14, s14_e, one))

                    if is_geom_bwd:
                        sig_prod = jnp.maximum(sigi[:, None] * sigj[None, :], zero)
                        sig_pos = sig_prod > zero
                        sig_ij = jnp.where(sig_pos, jnp.sqrt(jnp.where(sig_pos, sig_prod, one)), zero)
                    else:
                        sig_ij = half * (sigi[:, None] + sigj[None, :])
                    ep_prod = jnp.maximum(epsi[:, None] * epsj[None, :], zero)
                    has_ep = act_lj_geom & (epsi[:, None] > zero) & (epsj[None, :] > zero)
                    eps_ij = jnp.where(has_ep, jnp.sqrt(jnp.where(has_ep, ep_prod, one)), zero)
                    has_lj = has_ep & (sig_ij > zero)
                    sig_s = jnp.where(has_lj, jnp.maximum(sig_ij, jnp.asarray(1e-4, dtype=dtype)), one)

                    _u_bwd = dist / sig_s
                    _u2_bwd = _u_bwd * _u_bwd
                    u6 = _u2_bwd * _u2_bwd * _u2_bwd
                    xi6 = one / jnp.maximum(soft_lj + u6, jnp.asarray(1e-6, dtype=dtype))
                    x2_x_r = xi6 * xi6 - xi6
                    dx_dd_r = (zero - xi6 * xi6) * (two * xi6 - one)
                    v_lj_r = jnp.where(has_lj, four * eps_ij * lam * x2_x_r, zero)
                    dv_lj_r = jnp.where(
                        has_lj,
                        jnp.asarray(-24.0, dtype=dtype) * eps_ij * lam * (two * xi6 - one) * (xi6 * xi6) * u6 * inv_r,
                        zero,
                    )

                    if has_ljpme_bwd:
                        w_lj = jnp.where(has_lj, gv * wv, zero)
                        sw_f = dsw_f = zero
                        if has_fin_cut_bwd:
                            rc_c = jnp.asarray(cutoff, dtype=dtype)
                            _uc_bwd = rc_c / sig_s
                            _uc2_bwd = _uc_bwd * _uc_bwd
                            u6_c = _uc2_bwd * _uc2_bwd * _uc2_bwd
                            xi6_c = one / jnp.maximum(soft_lj + u6_c, jnp.asarray(1e-6, dtype=dtype))
                            x2_x_c = xi6_c * xi6_c - xi6_c
                            dx_dd_c = (zero - xi6_c * xi6_c) * (two * xi6_c - one)
                            x2_x = x2_x_r - x2_x_c
                            dx_du_sig = (
                                dx_dd_r * (jnp.asarray(-6.0, dtype=dtype) * u6 / sig_s)
                                - dx_dd_c * (jnp.asarray(-6.0, dtype=dtype) * u6_c / sig_s)
                            )
                            dx_dlam_term = (dx_dd_r - dx_dd_c) * dsoft_dlam
                        else:
                            x2_x = x2_x_r
                            dx_du_sig = dx_dd_r * (jnp.asarray(-6.0, dtype=dtype) * u6 / sig_s)
                            dx_dlam_term = dx_dd_r * dsoft_dlam
                    else:
                        sw_f, dsw_f = _lj_switch_weight_and_deriv(dist, cutoff, lj_switch_width)
                        w_lj = jnp.where(has_lj, gv * wv * sw_f, zero)
                        x2_x = x2_x_r
                        dx_du_sig = dx_dd_r * (jnp.asarray(-6.0, dtype=dtype) * u6 / sig_s)
                        dx_dlam_term = dx_dd_r * dsoft_dlam

                    # dE/dsigma, dE/deps, dE/dlam
                    de_dsij = w_lj * four * eps_ij * lam * dx_du_sig
                    if is_geom_bwd:
                        has_sig_pair = has_lj & (sigi[:, None] > zero) & (sigj[None, :] > zero)
                        inv_2sij = jnp.where(
                            has_sig_pair,
                            half / jnp.maximum(sig_ij, jnp.asarray(1e-15, dtype=dtype)),
                            zero,
                        )
                        dsi = jnp.sum(de_dsij * inv_2sij * sigj[None, :], axis=1)
                        dsj = jnp.sum(de_dsij * inv_2sij * sigi[:, None], axis=0)
                    else:
                        de_dsig_mat = de_dsij * half
                        dsi = jnp.sum(de_dsig_mat, axis=1)
                        dsj = jnp.sum(de_dsig_mat, axis=0)

                    inv_2eij = jnp.where(has_lj, half / jnp.maximum(eps_ij, jnp.asarray(1e-15, dtype=dtype)), zero)
                    base_de_deij = w_lj * four * lam * x2_x * inv_2eij
                    de_depsi = jnp.sum(base_de_deij * epsj[None, :], axis=1)
                    de_depsj = jnp.sum(base_de_deij * epsi[:, None], axis=0)
                    de_dlam_mat = w_lj * four * eps_ij * (x2_x + lam * dx_dlam_term)

                    if has_ljpme_bwd:
                        l6_r, dl6_dr = _triton_ewald_p6_lr_and_deriv(
                            r2_raw, dist, inv_r, inv_r2_c, act_lj_geom, lj_alpha_bwd, dtype
                        )
                        w_lr_bwd = one if inc_ljpme_ex_bwd else wv
                        l6_rc_bc = jnp.asarray(l6_rc_bwd, dtype=dtype)
                        c_disp = w_lr_bwd * l6_r - (wv * l6_rc_bc if has_fin_cut_bwd else zero)

                        ei_ok = (epsi > zero) & (sigi > zero)
                        ej_ok = (epsj > zero) & (sigj > zero)
                        sq_ei = jnp.where(ei_ok, jnp.sqrt(jnp.where(ei_ok, epsi, one)), one)
                        sq_ej = jnp.where(ej_ok, jnp.sqrt(jnp.where(ej_ok, epsj, one)), one)
                        si2 = sigi * sigi
                        sj2 = sigj * sigj
                        si3 = si2 * sigi
                        sj3 = sj2 * sigj
                        bi = jnp.where(ei_ok, two * sq_ei * si3, zero)
                        bj = jnp.where(ej_ok, two * sq_ej * sj3, zero)
                        dbi_dsig = jnp.where(ei_ok, jnp.asarray(6.0, dtype=dtype) * sq_ei * si2, zero)
                        dbj_dsig = jnp.where(ej_ok, jnp.asarray(6.0, dtype=dtype) * sq_ej * sj2, zero)
                        dbi_deps = jnp.where(
                            ei_ok, si3 / jnp.maximum(sq_ei, jnp.asarray(1e-15, dtype=dtype)), zero
                        )
                        dbj_deps = jnp.where(
                            ej_ok, sj3 / jnp.maximum(sq_ej, jnp.asarray(1e-15, dtype=dtype)), zero
                        )

                        m_disp = jnp.where(act_lj_geom, gv * lam * c_disp, zero)
                        sum_j_bj = jnp.sum(m_disp * bj[None, :], axis=1)
                        sum_i_bi = jnp.sum(m_disp * bi[:, None], axis=0)
                        dsi = dsi + dbi_dsig * sum_j_bj
                        dsj = dsj + dbj_dsig * sum_i_bi
                        de_depsi = de_depsi + dbi_deps * sum_j_bj
                        de_depsj = de_depsj + dbj_deps * sum_i_bi
                        de_dlam_mat = de_dlam_mat + jnp.where(
                            act_lj_geom, gv * bi[:, None] * bj[None, :] * c_disp, zero
                        )
                        de_lj_r = wv * dv_lj_r + w_lr_bwd * (lam * bi[:, None] * bj[None, :]) * dl6_dr
                    else:
                        de_lj_r = wv * (dv_lj_r * sw_f + v_lj_r * dsw_f)

                    # dE/dq & radial Coulomb derivative for analytical dE/d(box)
                    qq = coul_c * qi[:, None] * qj[None, :]
                    if is_prolate_p1_bwd:
                        y_b = jnp.maximum(one - r2_raw * inv_cut_sq_bwd_c, zero)
                        p_val_b, dp_dy_b = _triton_prolate_p1_poly_and_dp_dy(y_b, dtype)
                        if include_pme_excl_erf:
                            cfac = we * inv_r - inv_rc_bwd_c * p_val_b
                            de_c_r = qq * (two_inv_rc3_bwd_c * dp_dy_b * dist - we * inv_r2_c)
                        else:
                            cfac = we * (inv_r - inv_rc_bwd_c * p_val_b)
                            de_c_r = qq * we * (two_inv_rc3_bwd_c * dp_dy_b * dist - inv_r2_c)
                    elif pme_alpha > 0.0:
                        ar = alpha_c * dist
                        ex_t = jnp.exp(zero - ar * ar)
                        if include_pme_excl_erf:
                            erf_v = erf(ar) if (interpret and dtype == jnp.float64) else _triton_erf(ar)
                            ew = we - erf_v
                            cfac = ew * inv_r
                            de_c_r = qq * ((zero - ew) * inv_r2_c - (alpha_c * two_sqrt_pi * ex_t) * inv_r)
                        else:
                            erfc_v = erfc(ar) if (interpret and dtype == jnp.float64) else _triton_erfc(ar)
                            cfac = we * erfc_v * inv_r
                            de_c_r = qq * we * ((zero - erfc_v) * inv_r2_c - (alpha_c * two_sqrt_pi * ex_t) * inv_r)
                    elif has_rf_bwd:
                        k_rf_bc = jnp.asarray(k_rf_bwd, dtype=dtype)
                        two_k_rf_bc = jnp.asarray(2.0 * k_rf_bwd, dtype=dtype)
                        c_rf_bc = jnp.asarray(c_rf_bwd, dtype=dtype)
                        vc_b = dist >= jnp.asarray(1e-4, dtype=dtype)
                        cfac = jnp.where(vc_b, we * (inv_r + k_rf_bc * r2_raw - c_rf_bc), zero)
                        de_c_r = jnp.where(vc_b, qq * we * (two_k_rf_bc * dist - inv_r2_c), zero)
                    else:
                        vc_b = dist >= jnp.asarray(1e-4, dtype=dtype)
                        cfac = jnp.where(vc_b, we * inv_r, zero)
                        de_c_r = jnp.where(vc_b, (zero - qq) * we * inv_r2_c, zero)
                    c_mat = jnp.where(eval_elec, gv * coul_c * cfac, zero)
                    dqi = jnp.sum(c_mat * qj[None, :], axis=1)
                    dqj = jnp.sum(c_mat * qi[:, None], axis=0)

                    def _wr_diag(z):
                        _pl_atomic_add_1d(dq_out, out_b + oi, dqi + dqj, mi, interpret)
                        _pl_atomic_add_1d(ds_out, out_b + oi, dsi + dsj, mi, interpret)
                        _pl_atomic_add_1d(de_out, out_b + oi, de_depsi + de_depsj, mi, interpret)
                        return z

                    def _wr_off(z):
                        _pl_atomic_add_1d(dq_out, out_b + oi, dqi, mi, interpret)
                        _pl_atomic_add_1d(ds_out, out_b + oi, dsi, mi, interpret)
                        _pl_atomic_add_1d(de_out, out_b + oi, de_depsi, mi, interpret)
                        _pl_atomic_add_1d(dq_out, out_b + oj, dqj, mj, interpret)
                        _pl_atomic_add_1d(ds_out, out_b + oj, dsj, mj, interpret)
                        _pl_atomic_add_1d(de_out, out_b + oj, de_depsj, mj, interpret)
                        return z

                    _ = jax.lax.cond(is_diag, _wr_diag, _wr_off, (pid - pid).astype(jnp.int32))
                    if has_box and return_box_grad:
                        f_sc = (
                            jnp.where(has_lj, gv * (zero - de_lj_r) * inv_r, zero)
                            + jnp.where(eval_elec, gv * (zero - de_c_r) * inv_r, zero)
                        )
                        fxm = f_sc * dx
                        fym = f_sc * dy
                        fzm = f_sc * dz
                        ndb0 = db0 + jnp.sum(sx * fxm)
                        ndb1 = db1 + jnp.sum(sy * fym)
                        ndb2 = db2 + jnp.sum(sz * fzm)
                        ndb3 = db3 + jnp.sum(sy * fxm)
                        ndb4 = db4 + jnp.sum(sz * fxm)
                        ndb5 = db5 + jnp.sum(sz * fym)
                    else:
                        ndb0, ndb1, ndb2, ndb3, ndb4, ndb5 = db0, db1, db2, db3, db4, db5
                    return (dl0 + jnp.sum(de_dlam_mat), ndb0, ndb1, ndb2, ndb3, ndb4, ndb5)

                return jax.lax.cond(jnp.max(act.astype(jnp.int32)) > 0, _act_bwd, lambda d: d, c_in)

            return jax.lax.cond(v_tp, _do_p, lambda d: d, carry_acc)

        zf_s = (pid - pid).astype(dtype)
        fin_acc = jax.lax.fori_loop(
            jnp.int32(0),
            jnp.int32(tp_grp),
            _step,
            (zf_s, zf_s, zf_s, zf_s, zf_s, zf_s, zf_s),
        )
        p_off = b_id * n_pblk + pid
        _pl_store(dl_out, (p_off + z0,), fin_acc[0][None])
        db_base = p_off * 6
        for k_b in range(6):
            _pl_store(dbx_out, (db_base + jnp.full((1,), k_b, dtype=jnp.int32),), fin_acc[1 + k_b][None])

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    dq_f, ds_f, de_f, dl_f, dbx_f = pl.pallas_call(
        _bwd_kernel,
        out_shape=[
            jax.ShapeDtypeStruct((B * N,), dtype),
            jax.ShapeDtypeStruct((B * N,), dtype),
            jax.ShapeDtypeStruct((B * N,), dtype),
            jax.ShapeDtypeStruct((B * n_pblk,), dtype),
            jax.ShapeDtypeStruct((B * n_pblk * 6,), dtype),
        ],
        in_specs=[any_spec] * 17,
        out_specs=[any_spec] * 5,
        grid=(B, n_pblk),
        input_output_aliases={14: 0, 15: 1, 16: 2},
        interpret=interpret,
        compiler_params=_tile_pairs_compiler_params(B * n_pblk) if not interpret else None,
        name="morton_tile_pairs_param_grads" if in_export_context() else "pallas_tile_pairs_param_grads",
    )(
        pos_p[:, :, 0].reshape(-1), pos_p[:, :, 1].reshape(-1), pos_p[:, :, 2].reshape(-1),
        q_p.reshape(-1), sig_p.reshape(-1), eps_p.reshape(-1), msk_p.reshape(-1),
        tp_b[..., 0].reshape(-1), tp_b[..., 1].reshape(-1),
        ef_b.reshape(-1), e14_b.reshape(-1), box6_b.reshape(-1), lam_b.reshape(-1), g_b,
        z_dq, z_ds, z_de,
    )
    dq_out = dq_f.reshape(B, N)[:, :N_orig]
    ds_out = ds_f.reshape(B, N)[:, :N_orig]
    de_out = de_f.reshape(B, N)[:, :N_orig]
    dl_out = jnp.sum(dl_f.reshape(B, n_pblk), axis=-1)
    grad_q = (dq_out if b_q else jnp.sum(dq_out, axis=0)).astype(charges.dtype)
    grad_s = (ds_out if b_sig else jnp.sum(ds_out, axis=0)).astype(sigmas.dtype)
    grad_e = (de_out if b_eps else jnp.sum(de_out, axis=0)).astype(epsilons.dtype)
    grad_l = (dl_out.reshape(lam_arr.shape) if b_lam else jnp.sum(dl_out).reshape(lam_arr.shape)).astype(lam_arr.dtype)
    if return_box_grad:
        db6_b = jnp.sum(dbx_f.reshape(B, n_pblk, 6), axis=1)
        grad_box = _box6_grad_to_input_shape(db6_b, box, B, is_triclinic=is_triclinic)
        return grad_q, grad_s, grad_e, grad_l, grad_box
    return grad_q, grad_s, grad_e, grad_l


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(15, 45)))
def _pallas_bonded_and_tile_pairs_energy_diff(  # noqa: PLR0913
    positions_m: jax.Array,
    charges_m: jax.Array,
    sigmas_m: jax.Array,
    epsilons_m: jax.Array,
    mask_m: jax.Array,
    inv_perm: jax.Array,
    pair_ti: jax.Array,
    pair_tj: jax.Array,
    excl_full_bits: jax.Array,
    excl_14_bits: jax.Array,
    n_valid_pairs: jax.Array,
    pair_chunk_mask: jax.Array | None,
    box: jax.Array,
    lam_arr: jax.Array,
    bonded: FusedBondedBuffers,
    B: int,
    single_in: bool,
    n_act: int,
    n_act_blocks: int,
    max_pairs: int,
    pme_alpha: float,
    cutoff: float,
    rf_dielectric: float | None,
    coulomb_constant: float,
    lj_switch_width: float,
    softcore_alpha: float,
    softcore_exponent: int,
    include_pme_excl_erf: bool,
    lj_combining_rule: str,
    lj_pme_alpha: float,
    include_ljpme_excl: bool,
    scale_14_vdw: float,
    scale_14_elec: float,
    dist_eps: float,
    b0_is_ji: bool,
    angle_regularization_mode: str,
    cmap_first_is_psi: bool,
    tp_group: int | None,
    deterministic_forces: bool,
    separate_bonded_kernel: bool,
    is_triclinic: bool,
    interpret: bool,
    is_unit_lam: bool,
    electrostatic_splitting: str,
    cutoff_elec: float | None,
) -> jax.Array:
    n_act_pad = n_act_blocks * _NB_BLOCK_N
    pos_b = positions_m[None, ...] if single_in else positions_m
    work_dt = jnp.float64 if (interpret and (not deterministic_forces) and positions_m.dtype == jnp.float64) else jnp.float32
    box_norm = _normalize_tp_box_batch(box, B, work_dt, is_triclinic=is_triclinic)
    e_sum, _, _, _ = _pallas_bonded_and_tile_pairs_soa(
        B,
        pos_b[:, :, 0].reshape(B * n_act_pad).astype(work_dt),
        pos_b[:, :, 1].reshape(B * n_act_pad).astype(work_dt),
        pos_b[:, :, 2].reshape(B * n_act_pad).astype(work_dt),
        charges_m.reshape(-1).astype(work_dt),
        sigmas_m.reshape(-1).astype(work_dt),
        epsilons_m.reshape(-1).astype(work_dt),
        mask_m.reshape(-1).astype(jnp.int32),
        inv_perm.reshape(-1).astype(jnp.int32),
        pair_ti.reshape(B * max_pairs).astype(jnp.int32),
        pair_tj.reshape(B * max_pairs).astype(jnp.int32),
        excl_full_bits.reshape(B * max_pairs * _NB_BLOCK_N).astype(jnp.int32),
        excl_14_bits.reshape(B * max_pairs * _NB_BLOCK_N).astype(jnp.int32),
        n_valid_pairs.reshape(B).astype(jnp.int32),
        box_norm.reshape(-1).astype(work_dt),
        lam_arr.reshape(-1).astype(work_dt),
        bonded,
        n_act=n_act,
        n_act_blocks=n_act_blocks,
        max_pairs=max_pairs,
        pme_alpha=pme_alpha,
        cutoff=cutoff,
        rf_dielectric=rf_dielectric,
        coulomb_constant=coulomb_constant,
        lj_switch_width=lj_switch_width,
        softcore_alpha=softcore_alpha,
        softcore_exponent=softcore_exponent,
        include_pme_excl_erf=include_pme_excl_erf,
        lj_combining_rule=lj_combining_rule,
        lj_pme_alpha=lj_pme_alpha,
        include_ljpme_excl=include_ljpme_excl,
        scale_14_vdw=scale_14_vdw,
        scale_14_elec=scale_14_elec,
        dist_eps=dist_eps,
        b0_is_ji=b0_is_ji,
        angle_regularization_mode=angle_regularization_mode,
        cmap_first_is_psi=cmap_first_is_psi,
        tp_group=tp_group,
        compute_energy=True,
        deterministic_forces=deterministic_forces,
        separate_bonded_kernel=separate_bonded_kernel,
        is_triclinic=is_triclinic,
        is_unit_lam=is_unit_lam,
        interpret=interpret,
        pair_chunk_mask=pair_chunk_mask,
        electrostatic_splitting=electrostatic_splitting,
        cutoff_elec=cutoff_elec,
    )
    e_out = e_sum[0] if single_in else e_sum
    return e_out.astype(positions_m.dtype)


def _pallas_bonded_and_tile_pairs_energy_fwd(  # noqa: PLR0913
    positions_m: jax.Array,
    charges_m: jax.Array,
    sigmas_m: jax.Array,
    epsilons_m: jax.Array,
    mask_m: jax.Array,
    inv_perm: jax.Array,
    pair_ti: jax.Array,
    pair_tj: jax.Array,
    excl_full_bits: jax.Array,
    excl_14_bits: jax.Array,
    n_valid_pairs: jax.Array,
    pair_chunk_mask: jax.Array | None,
    box: jax.Array,
    lam_arr: jax.Array,
    bonded: FusedBondedBuffers,
    B: int,
    single_in: bool,
    n_act: int,
    n_act_blocks: int,
    max_pairs: int,
    pme_alpha: float,
    cutoff: float,
    rf_dielectric: float | None,
    coulomb_constant: float,
    lj_switch_width: float,
    softcore_alpha: float,
    softcore_exponent: int,
    include_pme_excl_erf: bool,
    lj_combining_rule: str,
    lj_pme_alpha: float,
    include_ljpme_excl: bool,
    scale_14_vdw: float,
    scale_14_elec: float,
    dist_eps: float,
    b0_is_ji: bool,
    angle_regularization_mode: str,
    cmap_first_is_psi: bool,
    tp_group: int | None,
    deterministic_forces: bool,
    separate_bonded_kernel: bool,
    is_triclinic: bool,
    interpret: bool,
    is_unit_lam: bool,
    electrostatic_splitting: str,
    cutoff_elec: float | None,
):
    n_act_pad = n_act_blocks * _NB_BLOCK_N
    pos_b = positions_m[None, ...] if single_in else positions_m
    work_dt = jnp.float64 if (interpret and (not deterministic_forces) and positions_m.dtype == jnp.float64) else jnp.float32
    box_norm = _normalize_tp_box_batch(box, B, work_dt, is_triclinic=is_triclinic)
    e_sum, fx_m, fy_m, fz_m = _pallas_bonded_and_tile_pairs_soa(
        B,
        pos_b[:, :, 0].reshape(B * n_act_pad).astype(work_dt),
        pos_b[:, :, 1].reshape(B * n_act_pad).astype(work_dt),
        pos_b[:, :, 2].reshape(B * n_act_pad).astype(work_dt),
        charges_m.reshape(-1).astype(work_dt),
        sigmas_m.reshape(-1).astype(work_dt),
        epsilons_m.reshape(-1).astype(work_dt),
        mask_m.reshape(-1).astype(jnp.int32),
        inv_perm.reshape(-1).astype(jnp.int32),
        pair_ti.reshape(B * max_pairs).astype(jnp.int32),
        pair_tj.reshape(B * max_pairs).astype(jnp.int32),
        excl_full_bits.reshape(B * max_pairs * _NB_BLOCK_N).astype(jnp.int32),
        excl_14_bits.reshape(B * max_pairs * _NB_BLOCK_N).astype(jnp.int32),
        n_valid_pairs.reshape(B).astype(jnp.int32),
        box_norm.reshape(-1).astype(work_dt),
        lam_arr.reshape(-1).astype(work_dt),
        bonded,
        n_act=n_act,
        n_act_blocks=n_act_blocks,
        max_pairs=max_pairs,
        pme_alpha=pme_alpha,
        cutoff=cutoff,
        rf_dielectric=rf_dielectric,
        coulomb_constant=coulomb_constant,
        lj_switch_width=lj_switch_width,
        softcore_alpha=softcore_alpha,
        softcore_exponent=softcore_exponent,
        include_pme_excl_erf=include_pme_excl_erf,
        lj_combining_rule=lj_combining_rule,
        lj_pme_alpha=lj_pme_alpha,
        include_ljpme_excl=include_ljpme_excl,
        scale_14_vdw=scale_14_vdw,
        scale_14_elec=scale_14_elec,
        dist_eps=dist_eps,
        b0_is_ji=b0_is_ji,
        angle_regularization_mode=angle_regularization_mode,
        cmap_first_is_psi=cmap_first_is_psi,
        tp_group=tp_group,
        compute_energy=True,
        deterministic_forces=deterministic_forces,
        separate_bonded_kernel=separate_bonded_kernel,
        is_triclinic=is_triclinic,
        is_unit_lam=is_unit_lam,
        interpret=interpret,
        pair_chunk_mask=pair_chunk_mask,
        electrostatic_splitting=electrostatic_splitting,
        cutoff_elec=cutoff_elec,
    )
    e_out = (e_sum[0] if single_in else e_sum).astype(positions_m.dtype)
    residuals = (
        positions_m,
        charges_m,
        sigmas_m,
        epsilons_m,
        mask_m,
        inv_perm,
        pair_ti,
        pair_tj,
        excl_full_bits,
        excl_14_bits,
        n_valid_pairs,
        box,
        lam_arr,
        fx_m,
        fy_m,
        fz_m,
        bonded,
    )
    return e_out, residuals


def _pallas_bonded_and_tile_pairs_energy_bwd(  # noqa: PLR0913
    B: int,
    single_in: bool,
    n_act: int,
    n_act_blocks: int,
    max_pairs: int,
    pme_alpha: float,
    cutoff: float,
    rf_dielectric: float | None,
    coulomb_constant: float,
    lj_switch_width: float,
    softcore_alpha: float,
    softcore_exponent: int,
    include_pme_excl_erf: bool,
    lj_combining_rule: str,
    lj_pme_alpha: float,
    include_ljpme_excl: bool,
    scale_14_vdw: float,
    scale_14_elec: float,
    dist_eps: float,
    b0_is_ji: bool,
    angle_regularization_mode: str,
    cmap_first_is_psi: bool,
    tp_group: int | None,
    deterministic_forces: bool,
    separate_bonded_kernel: bool,
    is_triclinic: bool,
    interpret: bool,
    is_unit_lam: bool,
    electrostatic_splitting: str,
    cutoff_elec: float | None,
    residuals: Any,
    g: jax.Array,
):
    del tp_group, deterministic_forces, separate_bonded_kernel, is_unit_lam
    (
        positions_m,
        charges_m,
        sigmas_m,
        epsilons_m,
        mask_m,
        inv_perm,
        pair_ti,
        pair_tj,
        excl_full_bits,
        excl_14_bits,
        n_valid_pairs,
        box,
        lam_arr,
        fx_m,
        fy_m,
        fz_m,
        bonded,
    ) = residuals
    n_act_pad = n_act_blocks * _NB_BLOCK_N
    work_dt = jnp.float64 if (interpret and positions_m.dtype == jnp.float64) else jnp.float32
    f_b = jnp.stack(
        [fx_m.reshape(B, n_act_pad), fy_m.reshape(B, n_act_pad), fz_m.reshape(B, n_act_pad)],
        axis=-1,
    )
    g_b = jnp.broadcast_to(jnp.asarray(g, dtype=work_dt).reshape(-1), (B,))
    d_pos_b = -g_b[:, None, None] * f_b
    d_pos = (d_pos_b[0] if single_in else d_pos_b).astype(positions_m.dtype)

    pos_b = positions_m[None, ...] if single_in else positions_m
    q_b = charges_m[None, :] if charges_m.ndim == 1 else charges_m
    sig_b = sigmas_m[None, :] if sigmas_m.ndim == 1 else sigmas_m
    eps_b = epsilons_m[None, :] if epsilons_m.ndim == 1 else epsilons_m
    msk_b = mask_m[None, :] if mask_m.ndim == 1 else mask_m
    ti_b = pair_ti.reshape(B, max_pairs)
    tj_b = pair_tj.reshape(B, max_pairs)
    nv_b = n_valid_pairs.reshape(B, 1)
    p_cols = jnp.arange(max_pairs, dtype=jnp.int32)[None, :]
    ti_masked = jnp.where(p_cols < nv_b, ti_b, jnp.int32(-1))
    tj_masked = jnp.where(p_cols < nv_b, tj_b, jnp.int32(-1))
    tp_pairs_b = jnp.stack([ti_masked, tj_masked], axis=-1)
    ef_b = excl_full_bits.reshape(B, max_pairs, _NB_BLOCK_N)
    e14_b = excl_14_bits.reshape(B, max_pairs, _NB_BLOCK_N)
    b_lam = int(lam_arr.size) == B and B > 1
    in_b = (
        True,
        charges_m.ndim > 1,
        sigmas_m.ndim > 1,
        epsilons_m.ndim > 1,
        mask_m.ndim > 1,
        True,
        True,
        True,
        True,
        b_lam,
    )
    grad_5 = pallas_tile_pairs_param_grads(
        B,
        in_b,
        pos_b,
        q_b if charges_m.ndim > 1 else charges_m,
        sig_b if sigmas_m.ndim > 1 else sigmas_m,
        eps_b if epsilons_m.ndim > 1 else epsilons_m,
        msk_b if mask_m.ndim > 1 else mask_m,
        tp_pairs_b,
        ef_b,
        e14_b,
        box,
        lam_arr,
        g_b,
        has_box=True,
        pme_alpha=pme_alpha,
        cutoff=cutoff,
        coulomb_constant=coulomb_constant,
        lj_switch_width=lj_switch_width,
        softcore_alpha=softcore_alpha,
        softcore_exponent=softcore_exponent,
        include_pme_excl_erf=include_pme_excl_erf,
        scale_14_vdw=scale_14_vdw,
        scale_14_elec=scale_14_elec,
        rf_dielectric=rf_dielectric,
        lj_combining_rule=lj_combining_rule,
        lj_pme_alpha=lj_pme_alpha,
        include_ljpme_excl=include_ljpme_excl,
        is_triclinic=is_triclinic,
        return_box_grad=True,
        interpret=interpret,
        electrostatic_splitting=electrostatic_splitting,
        cutoff_elec=cutoff_elec,
    )
    dq, dsig, deps, dlam, d_box_tp = grad_5
    box6_b = _box_to_6_batch(box, B, work_dt, is_triclinic=is_triclinic)
    d_box6_bnd = _pure_jax_bonded_box_grad(
        B,
        pos_b,
        inv_perm,
        box6_b,
        lam_arr,
        bonded,
        g_b,
        n_act=n_act,
        coulomb_constant=coulomb_constant,
        softcore_alpha=softcore_alpha,
        softcore_exponent=softcore_exponent,
        dist_eps=dist_eps,
        b0_is_ji=b0_is_ji,
        angle_regularization_mode=angle_regularization_mode,
        cmap_first_is_psi=cmap_first_is_psi,
    )
    d_box_bnd = _box6_grad_to_input_shape(d_box6_bnd, box, B, is_triclinic=is_triclinic)
    d_box = (d_box_tp.astype(work_dt) + d_box_bnd.astype(work_dt)).astype(box.dtype)
    return (
        d_pos,
        dq.reshape(charges_m.shape).astype(charges_m.dtype),
        dsig.reshape(sigmas_m.shape).astype(sigmas_m.dtype),
        deps.reshape(epsilons_m.shape).astype(epsilons_m.dtype),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        d_box,
        dlam.reshape(lam_arr.shape).astype(lam_arr.dtype),
        jax.tree.map(lambda _: None, bonded),
    )


_pallas_bonded_and_tile_pairs_energy_diff.defvjp(
    _pallas_bonded_and_tile_pairs_energy_fwd,
    _pallas_bonded_and_tile_pairs_energy_bwd,
)


def pallas_bonded_and_tile_pairs_fused(  # noqa: PLR0913
    positions_m: jax.Array,
    charges_m: jax.Array,
    sigmas_m: jax.Array,
    epsilons_m: jax.Array,
    mask_m: jax.Array,
    inv_perm: jax.Array,
    pair_ti: jax.Array,
    pair_tj: jax.Array,
    excl_full_bits: jax.Array,
    excl_14_bits: jax.Array,
    n_valid_pairs: jax.Array,
    box: jax.Array,
    bonded: FusedBondedBuffers | None = None,
    *,
    n_act: int | None = None,
    pme_alpha: float = 0.0,
    cutoff: float = 9.0,
    rf_dielectric: float | None = None,
    coulomb_constant: float = COULOMB_CONSTANT,
    lj_switch_width: float = 0.0,
    soft_core_lambda: float | jax.Array = 1.0,
    softcore_alpha: float = 0.5,
    softcore_exponent: int = 2,
    include_pme_excl_erf: bool = False,
    lj_combining_rule: str = "lorentz_berthelot",
    lj_pme_alpha: float = 0.0,
    include_ljpme_excl: bool = False,
    scale_14_vdw: float = 0.5,
    scale_14_elec: float = 1.0 / 1.2,
    dist_eps: float = 1e-10,
    b0_is_ji: bool = True,
    angle_regularization_mode: str = "regularized_cos",
    cmap_first_is_psi: bool = True,
    tp_group: int | None = None,
    deterministic_forces: bool = False,
    separate_bonded_kernel: bool = True,
    is_triclinic: bool = False,
    return_forces: bool = False,
    interpret: bool | None = None,
    pair_chunk_mask: jax.Array | None = None,
    electrostatic_splitting: str = "ewald",
    cutoff_elec: float | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Differentiable Morton 32x32 tile-pair + bonded evaluator with ortho/triclinic MIC, LB/geometric mixing, LJ-PME, Prolate P=1, and 2^20 deterministic planes."""
    comb_norm = _normalize_lj_combining_rule(lj_combining_rule)
    splitting_norm = _normalize_electrostatic_splitting(electrostatic_splitting)
    single_in = positions_m.ndim == 2
    pos_b = positions_m[None, ...] if single_in else positions_m
    B = int(pos_b.shape[0])
    eff_tri = _infer_is_triclinic_tp(box, B, is_triclinic)
    n_act_pad = int(pos_b.shape[1])
    n_act_blocks = max(1, n_act_pad // _NB_BLOCK_N)
    eff_n_act = int(n_act) if n_act is not None else n_act_pad
    max_pairs = int(pair_ti.size) // B
    eff_bonded = bonded if bonded is not None else prepare_fused_bonded_buffers(B)
    eff_interpret = (
        (not _triton_gpu_available()) if interpret is None else bool(interpret)
    ) or in_export_context()
    rfd = None if rf_dielectric is None else float(rf_dielectric)
    work_dt = (
        jnp.float64
        if (eff_interpret and (not deterministic_forces) and positions_m.dtype == jnp.float64)
        else jnp.float32
    )
    is_unit_lam = (
        (not isinstance(soft_core_lambda, jax.core.Tracer))
        and np.ndim(soft_core_lambda) == 0
        and float(np.asarray(soft_core_lambda)) == 1.0
    )
    lam_raw = jnp.asarray(soft_core_lambda, dtype=work_dt)
    lam_arr = lam_raw.reshape((1,)) if lam_raw.ndim == 0 else lam_raw.reshape((-1,))
    box_in = jnp.asarray(box)

    if return_forces:
        box_norm = _normalize_tp_box_batch(box_in, B, work_dt, is_triclinic=eff_tri)
        e_sum, fx_m, fy_m, fz_m = _pallas_bonded_and_tile_pairs_soa(
            B,
            pos_b[:, :, 0].reshape(B * n_act_pad).astype(work_dt),
            pos_b[:, :, 1].reshape(B * n_act_pad).astype(work_dt),
            pos_b[:, :, 2].reshape(B * n_act_pad).astype(work_dt),
            charges_m.reshape(-1).astype(work_dt),
            sigmas_m.reshape(-1).astype(work_dt),
            epsilons_m.reshape(-1).astype(work_dt),
            mask_m.reshape(-1).astype(jnp.int32),
            inv_perm.reshape(-1).astype(jnp.int32),
            pair_ti.reshape(B * max_pairs).astype(jnp.int32),
            pair_tj.reshape(B * max_pairs).astype(jnp.int32),
            excl_full_bits.reshape(B * max_pairs * _NB_BLOCK_N).astype(jnp.int32),
            excl_14_bits.reshape(B * max_pairs * _NB_BLOCK_N).astype(jnp.int32),
            n_valid_pairs.reshape(B).astype(jnp.int32),
            box_norm.reshape(-1).astype(work_dt),
            lam_arr,
            eff_bonded,
            n_act=eff_n_act,
            n_act_blocks=n_act_blocks,
            max_pairs=max_pairs,
            pme_alpha=float(pme_alpha),
            cutoff=float(cutoff),
            rf_dielectric=rfd,
            coulomb_constant=float(coulomb_constant),
            lj_switch_width=float(lj_switch_width),
            softcore_alpha=float(softcore_alpha),
            softcore_exponent=int(softcore_exponent),
            include_pme_excl_erf=bool(include_pme_excl_erf),
            lj_combining_rule=comb_norm,
            lj_pme_alpha=float(lj_pme_alpha),
            include_ljpme_excl=bool(include_ljpme_excl),
            scale_14_vdw=float(scale_14_vdw),
            scale_14_elec=float(scale_14_elec),
            dist_eps=float(dist_eps),
            b0_is_ji=bool(b0_is_ji),
            angle_regularization_mode=str(angle_regularization_mode),
            cmap_first_is_psi=bool(cmap_first_is_psi),
            tp_group=tp_group,
            compute_energy=True,
            deterministic_forces=bool(deterministic_forces),
            separate_bonded_kernel=bool(separate_bonded_kernel),
            is_triclinic=eff_tri,
            is_unit_lam=is_unit_lam,
            interpret=eff_interpret,
            pair_chunk_mask=pair_chunk_mask,
            electrostatic_splitting=splitting_norm,
            cutoff_elec=cutoff_elec,
        )
        f_b = jnp.stack(
            [fx_m.reshape(B, n_act_pad), fy_m.reshape(B, n_act_pad), fz_m.reshape(B, n_act_pad)],
            axis=-1,
        ).astype(positions_m.dtype)
        e_out = (e_sum[0] if single_in else e_sum).astype(positions_m.dtype)
        f_out = f_b[0] if single_in else f_b
        return e_out, f_out

    return _pallas_bonded_and_tile_pairs_energy_diff(
        positions_m,
        charges_m,
        sigmas_m,
        epsilons_m,
        mask_m,
        inv_perm,
        pair_ti,
        pair_tj,
        excl_full_bits,
        excl_14_bits,
        n_valid_pairs,
        pair_chunk_mask,
        box_in,
        lam_arr,
        eff_bonded,
        B,
        single_in,
        eff_n_act,
        n_act_blocks,
        max_pairs,
        float(pme_alpha),
        float(cutoff),
        rfd,
        float(coulomb_constant),
        float(lj_switch_width),
        float(softcore_alpha),
        int(softcore_exponent),
        bool(include_pme_excl_erf),
        comb_norm,
        float(lj_pme_alpha),
        bool(include_ljpme_excl),
        float(scale_14_vdw),
        float(scale_14_elec),
        float(dist_eps),
        bool(b0_is_ji),
        str(angle_regularization_mode),
        bool(cmap_first_is_psi),
        tp_group,
        bool(deterministic_forces),
        bool(separate_bonded_kernel),
        eff_tri,
        eff_interpret,
        is_unit_lam,
        splitting_norm,
        cutoff_elec,
    )


def pallas_morton_tile_pairs_energy(  # noqa: PLR0913
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    box: jax.Array,
    *,
    atom_mask: jax.Array | None = None,
    tile_state: MortonTilePairState | None = None,
    dedup_excl: DedupExclEdges | None = None,
    excl_indices: np.ndarray | jax.Array | None = None,
    excl_scales_vdw: np.ndarray | jax.Array | None = None,
    excl_scales_elec: np.ndarray | jax.Array | None = None,
    bonded: FusedBondedBuffers | None = None,
    n_act: int | None = None,
    max_pairs: int | None = None,
    pme_alpha: float = 0.0,
    cutoff: float = 9.0,
    skin: float = 2.0,
    rf_dielectric: float | None = None,
    coulomb_constant: float = COULOMB_CONSTANT,
    lj_switch_width: float = 0.0,
    soft_core_lambda: float | jax.Array = 1.0,
    softcore_alpha: float = 0.5,
    softcore_exponent: int = 2,
    include_pme_excl_erf: bool = False,
    lj_combining_rule: str = "lorentz_berthelot",
    lj_pme_alpha: float = 0.0,
    include_ljpme_excl: bool = False,
    scale_14_vdw: float | None = None,
    scale_14_elec: float | None = None,
    tp_group: int | None = None,
    deterministic_forces: bool = False,
    separate_bonded_kernel: bool = True,
    is_triclinic: bool = False,
    interpret: bool | None = None,
    electrostatic_splitting: str = "ewald",
    spatial_order: str = "auto",
    cutoff_elec: float | None = None,
    split_coulomb_only_tiles: bool = False,
    predictive_skin: bool = False,
    atom_skin_class: jax.Array | None = None,
) -> jax.Array:
    """Atom-order differentiable Morton 32x32 tile-pair energy (with ``@jax.custom_vjp`` wrt ``pos, q, sig, eps, box``)."""
    single_in = positions.ndim == 2
    pos_b = positions[None, ...] if single_in else positions
    B, n_atoms, _ = pos_b.shape
    eff_tri = _infer_is_triclinic_tp(box, B, is_triclinic)
    eff_n_act = min(int(n_act) if n_act is not None else n_atoms, n_atoms)
    eff_interpret = (
        (not _triton_gpu_available()) if interpret is None else bool(interpret)
    ) or in_export_context()

    eff_excl = (
        dedup_excl
        if dedup_excl is not None
        else precompute_dedup_excl_edges(
            excl_indices, excl_scales_vdw, excl_scales_elec, eff_n_act
        )
    )
    tp = (
        tile_state
        if tile_state is not None
        else build_tile_pair_neighbor_list(
            jax.lax.stop_gradient(positions),
            jax.lax.stop_gradient(box),
            charges=jax.lax.stop_gradient(charges),
            sigmas=jax.lax.stop_gradient(sigmas),
            epsilons=jax.lax.stop_gradient(epsilons),
            atom_mask=atom_mask,
            dedup_excl=eff_excl,
            n_act=eff_n_act,
            max_pairs=max_pairs,
            cutoff=cutoff,
            skin=skin,
            is_triclinic=eff_tri,
            interpret=eff_interpret,
            spatial_order=spatial_order,
            cutoff_elec=cutoff_elec,
            split_coulomb_only_tiles=split_coulomb_only_tiles,
            predictive_skin=predictive_skin,
            atom_skin_class=atom_skin_class,
        )
    )
    n_act_pad = tp.n_act_blocks * _NB_BLOCK_N
    pad = n_act_pad - tp.n_act
    q_b = jnp.broadcast_to(charges[None, :] if charges.ndim == 1 else charges, (B, n_atoms))
    sig_b = jnp.broadcast_to(sigmas[None, :] if sigmas.ndim == 1 else sigmas, (B, n_atoms))
    eps_b = jnp.broadcast_to(epsilons[None, :] if epsilons.ndim == 1 else epsilons, (B, n_atoms))

    pos_a = pos_b[:, : tp.n_act, :]
    q_a = q_b[:, : tp.n_act]
    sig_a = sig_b[:, : tp.n_act]
    eps_a = eps_b[:, : tp.n_act]
    if pad > 0:
        pos_a = jnp.pad(pos_a, ((0, 0), (0, pad), (0, 0)))
        q_a = jnp.pad(q_a, ((0, 0), (0, pad)))
        sig_a = jnp.pad(sig_a, ((0, 0), (0, pad)), constant_values=1.0)
        eps_a = jnp.pad(eps_a, ((0, 0), (0, pad)))

    pos_m = jnp.take_along_axis(pos_a, tp.perm[:, :, None], axis=1)
    q_m = jnp.take_along_axis(q_a, tp.perm, axis=1)
    sig_m = jnp.take_along_axis(sig_a, tp.perm, axis=1)
    eps_m = jnp.take_along_axis(eps_a, tp.perm, axis=1)

    s14_v = float(scale_14_vdw) if scale_14_vdw is not None else float(eff_excl.scale_14_vdw)
    s14_e = float(scale_14_elec) if scale_14_elec is not None else float(eff_excl.scale_14_elec)
    e_b = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        q_m,
        sig_m,
        eps_m,
        tp.mask_m,
        tp.inv_perm,
        tp.pair_ti,
        tp.pair_tj,
        tp.excl_full_bits,
        tp.excl_14_bits,
        tp.n_valid_pairs,
        box,
        bonded,
        n_act=tp.n_act,
        pme_alpha=pme_alpha,
        cutoff=cutoff,
        rf_dielectric=rf_dielectric,
        coulomb_constant=coulomb_constant,
        lj_switch_width=lj_switch_width,
        soft_core_lambda=soft_core_lambda,
        softcore_alpha=softcore_alpha,
        softcore_exponent=softcore_exponent,
        include_pme_excl_erf=include_pme_excl_erf,
        lj_combining_rule=lj_combining_rule,
        lj_pme_alpha=lj_pme_alpha,
        include_ljpme_excl=include_ljpme_excl,
        scale_14_vdw=s14_v,
        scale_14_elec=s14_e,
        tp_group=tp_group,
        deterministic_forces=deterministic_forces,
        separate_bonded_kernel=separate_bonded_kernel,
        is_triclinic=eff_tri,
        return_forces=False,
        interpret=eff_interpret,
        pair_chunk_mask=tp.pair_chunk_mask,
        electrostatic_splitting=electrostatic_splitting,
        cutoff_elec=cutoff_elec,
    )
    e_b_arr = cast("jax.Array", e_b)
    return (e_b_arr[0] if single_in else e_b_arr).astype(positions.dtype)


def pallas_morton_tile_pairs_forces(  # noqa: PLR0913
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    box: jax.Array,
    *,
    atom_mask: jax.Array | None = None,
    tile_state: MortonTilePairState | None = None,
    dedup_excl: DedupExclEdges | None = None,
    excl_indices: np.ndarray | jax.Array | None = None,
    excl_scales_vdw: np.ndarray | jax.Array | None = None,
    excl_scales_elec: np.ndarray | jax.Array | None = None,
    bonded: FusedBondedBuffers | None = None,
    n_act: int | None = None,
    max_pairs: int | None = None,
    pme_alpha: float = 0.0,
    cutoff: float = 9.0,
    skin: float = 2.0,
    rf_dielectric: float | None = None,
    coulomb_constant: float = COULOMB_CONSTANT,
    lj_switch_width: float = 0.0,
    soft_core_lambda: float | jax.Array = 1.0,
    softcore_alpha: float = 0.5,
    softcore_exponent: int = 2,
    include_pme_excl_erf: bool = False,
    lj_combining_rule: str = "lorentz_berthelot",
    lj_pme_alpha: float = 0.0,
    include_ljpme_excl: bool = False,
    scale_14_vdw: float | None = None,
    scale_14_elec: float | None = None,
    tp_group: int | None = None,
    deterministic_forces: bool = False,
    separate_bonded_kernel: bool = True,
    is_triclinic: bool = False,
    return_energy: bool = False,
    interpret: bool | None = None,
    electrostatic_splitting: str = "ewald",
    spatial_order: str = "auto",
    cutoff_elec: float | None = None,
    split_coulomb_only_tiles: bool = False,
    predictive_skin: bool = False,
    atom_skin_class: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Atom-order Morton 32x32 tile-pair forces (and optional energy, differentiable under ``jax.grad``)."""
    single_in = positions.ndim == 2
    pos_b = positions[None, ...] if single_in else positions
    B, n_atoms, _ = pos_b.shape
    eff_tri = _infer_is_triclinic_tp(box, B, is_triclinic)
    eff_n_act = min(int(n_act) if n_act is not None else n_atoms, n_atoms)
    eff_interpret = (
        (not _triton_gpu_available()) if interpret is None else bool(interpret)
    ) or in_export_context()

    eff_excl = (
        dedup_excl
        if dedup_excl is not None
        else precompute_dedup_excl_edges(
            excl_indices, excl_scales_vdw, excl_scales_elec, eff_n_act
        )
    )
    tp = (
        tile_state
        if tile_state is not None
        else build_tile_pair_neighbor_list(
            jax.lax.stop_gradient(positions),
            jax.lax.stop_gradient(box),
            charges=jax.lax.stop_gradient(charges),
            sigmas=jax.lax.stop_gradient(sigmas),
            epsilons=jax.lax.stop_gradient(epsilons),
            atom_mask=atom_mask,
            dedup_excl=eff_excl,
            n_act=eff_n_act,
            max_pairs=max_pairs,
            cutoff=cutoff,
            skin=skin,
            is_triclinic=eff_tri,
            interpret=eff_interpret,
            spatial_order=spatial_order,
            cutoff_elec=cutoff_elec,
            split_coulomb_only_tiles=split_coulomb_only_tiles,
            predictive_skin=predictive_skin,
            atom_skin_class=atom_skin_class,
        )
    )

    if return_energy and any(
        isinstance(x, jax.interpreters.ad.JVPTracer)
        or (isinstance(x, jax.core.Tracer) and type(x).__name__ in ("JVPTracer", "LinearizeTracer"))
        for x in (positions, charges, sigmas, epsilons, box)
    ):
        e_ad = pallas_morton_tile_pairs_energy(
            positions,
            charges,
            sigmas,
            epsilons,
            box,
            atom_mask=atom_mask,
            tile_state=tp,
            dedup_excl=eff_excl,
            bonded=bonded,
            n_act=eff_n_act,
            max_pairs=max_pairs,
            pme_alpha=pme_alpha,
            cutoff=cutoff,
            skin=skin,
            rf_dielectric=rf_dielectric,
            coulomb_constant=coulomb_constant,
            lj_switch_width=lj_switch_width,
            soft_core_lambda=soft_core_lambda,
            softcore_alpha=softcore_alpha,
            softcore_exponent=softcore_exponent,
            include_pme_excl_erf=include_pme_excl_erf,
            lj_combining_rule=lj_combining_rule,
            lj_pme_alpha=lj_pme_alpha,
            include_ljpme_excl=include_ljpme_excl,
            scale_14_vdw=scale_14_vdw,
            scale_14_elec=scale_14_elec,
            tp_group=tp_group,
            deterministic_forces=deterministic_forces,
            separate_bonded_kernel=separate_bonded_kernel,
            is_triclinic=eff_tri,
            interpret=eff_interpret,
            electrostatic_splitting=electrostatic_splitting,
            cutoff_elec=cutoff_elec,
            split_coulomb_only_tiles=split_coulomb_only_tiles,
            predictive_skin=predictive_skin,
            atom_skin_class=atom_skin_class,
        )
        g_pos = jax.grad(
            lambda p_: jnp.sum(
                pallas_morton_tile_pairs_energy(
                    p_,
                    jax.lax.stop_gradient(charges),
                    jax.lax.stop_gradient(sigmas),
                    jax.lax.stop_gradient(epsilons),
                    jax.lax.stop_gradient(box),
                    atom_mask=atom_mask,
                    tile_state=tp,
                    dedup_excl=eff_excl,
                    bonded=bonded,
                    n_act=eff_n_act,
                    max_pairs=max_pairs,
                    pme_alpha=pme_alpha,
                    cutoff=cutoff,
                    skin=skin,
                    rf_dielectric=rf_dielectric,
                    coulomb_constant=coulomb_constant,
                    lj_switch_width=lj_switch_width,
                    soft_core_lambda=jax.lax.stop_gradient(jnp.asarray(soft_core_lambda)),
                    softcore_alpha=softcore_alpha,
                    softcore_exponent=softcore_exponent,
                    include_pme_excl_erf=include_pme_excl_erf,
                    lj_combining_rule=lj_combining_rule,
                    lj_pme_alpha=lj_pme_alpha,
                    include_ljpme_excl=include_ljpme_excl,
                    scale_14_vdw=scale_14_vdw,
                    scale_14_elec=scale_14_elec,
                    tp_group=tp_group,
                    deterministic_forces=deterministic_forces,
                    separate_bonded_kernel=separate_bonded_kernel,
                    is_triclinic=eff_tri,
                    interpret=eff_interpret,
                    electrostatic_splitting=electrostatic_splitting,
                    cutoff_elec=cutoff_elec,
                    split_coulomb_only_tiles=split_coulomb_only_tiles,
                    predictive_skin=predictive_skin,
                    atom_skin_class=atom_skin_class,
                )
            )
        )(jax.lax.stop_gradient(positions))
        return e_ad, (-g_pos).astype(positions.dtype)

    n_act_pad = tp.n_act_blocks * _NB_BLOCK_N
    pad = n_act_pad - tp.n_act
    q_b = jnp.broadcast_to(charges[None, :] if charges.ndim == 1 else charges, (B, n_atoms))
    sig_b = jnp.broadcast_to(sigmas[None, :] if sigmas.ndim == 1 else sigmas, (B, n_atoms))
    eps_b = jnp.broadcast_to(epsilons[None, :] if epsilons.ndim == 1 else epsilons, (B, n_atoms))

    pos_a = pos_b[:, : tp.n_act, :]
    q_a = q_b[:, : tp.n_act]
    sig_a = sig_b[:, : tp.n_act]
    eps_a = eps_b[:, : tp.n_act]
    if pad > 0:
        pos_a = jnp.pad(pos_a, ((0, 0), (0, pad), (0, 0)))
        q_a = jnp.pad(q_a, ((0, 0), (0, pad)))
        sig_a = jnp.pad(sig_a, ((0, 0), (0, pad)), constant_values=1.0)
        eps_a = jnp.pad(eps_a, ((0, 0), (0, pad)))

    pos_m = jnp.take_along_axis(pos_a, tp.perm[:, :, None], axis=1)
    q_m = jnp.take_along_axis(q_a, tp.perm, axis=1)
    sig_m = jnp.take_along_axis(sig_a, tp.perm, axis=1)
    eps_m = jnp.take_along_axis(eps_a, tp.perm, axis=1)

    s14_v = float(scale_14_vdw) if scale_14_vdw is not None else float(eff_excl.scale_14_vdw)
    s14_e = float(scale_14_elec) if scale_14_elec is not None else float(eff_excl.scale_14_elec)
    res_ef = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        q_m,
        sig_m,
        eps_m,
        tp.mask_m,
        tp.inv_perm,
        tp.pair_ti,
        tp.pair_tj,
        tp.excl_full_bits,
        tp.excl_14_bits,
        tp.n_valid_pairs,
        box,
        bonded,
        n_act=tp.n_act,
        pme_alpha=pme_alpha,
        cutoff=cutoff,
        rf_dielectric=rf_dielectric,
        coulomb_constant=coulomb_constant,
        lj_switch_width=lj_switch_width,
        soft_core_lambda=soft_core_lambda,
        softcore_alpha=softcore_alpha,
        softcore_exponent=softcore_exponent,
        include_pme_excl_erf=include_pme_excl_erf,
        lj_combining_rule=lj_combining_rule,
        lj_pme_alpha=lj_pme_alpha,
        include_ljpme_excl=include_ljpme_excl,
        scale_14_vdw=s14_v,
        scale_14_elec=s14_e,
        tp_group=tp_group,
        deterministic_forces=deterministic_forces,
        separate_bonded_kernel=separate_bonded_kernel,
        is_triclinic=eff_tri,
        return_forces=True,
        interpret=eff_interpret,
        pair_chunk_mask=tp.pair_chunk_mask,
        electrostatic_splitting=electrostatic_splitting,
        cutoff_elec=cutoff_elec,
    )
    e_b, f_m_b = cast("tuple[jax.Array, jax.Array]", res_ef)
    inv_act = tp.inv_perm[:, : tp.n_act]
    f_act = jnp.take_along_axis(f_m_b, inv_act[:, :, None], axis=1)
    if tp.n_act < n_atoms:
        f_full = jnp.pad(f_act, ((0, 0), (0, n_atoms - tp.n_act), (0, 0)))
    else:
        f_full = f_act
    f_out = (f_full[0] if single_in else f_full).astype(positions.dtype)
    if return_energy:
        e_out = (e_b[0] if single_in else e_b).astype(positions.dtype)
        return e_out, f_out
    return f_out
