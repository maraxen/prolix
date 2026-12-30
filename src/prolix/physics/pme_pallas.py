"""Vectorized Pallas SPME B-spline spread/gather (ADR-006, R4.1).

Opt-in kernels. Default production path remains the XLA stencil in ``pme.py``.
Do not autodiff through ``atomic_add``; pair with the existing custom VJP.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import jax
import jax.numpy as jnp
import xtrax
from jax._src.pallas.primitives import load as _pl_load
from jax._src.pallas.primitives import store as _pl_store
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from prolix.constants import C2OSPLINE3_S_COEFFS
from prolix.export import in_export_context, resolve_pallas_compiler_params
from prolix.physics.pallas_bonded import _triton_gpu_available
from prolix.physics.pbc import invert_box_lower_triangular

BLOCK_N = 32
_SPME_BLOCK_N = 16


def _pme_compiler_params(grid_blocks: int) -> plt.CompilerParams:
    """MK-72: Optimal Pallas SPME Triton launch parameters.

    Uses ``num_warps=4, num_stages=1`` by default on Ada/Hopper/Blackwell to avoid
    Hopper/Blackwell pointer-loop register doubling from ``num_stages=2`` and halve
    per-thread register pressure across ``(_SPME_BLOCK_N, 64)`` / ``(_SPME_BLOCK_N, 16)``
    stencils while honoring explicit ``PROLIX_PALLAS_NUM_WARPS`` /
    ``PROLIX_PALLAS_NUM_STAGES`` environment overrides.
    """
    env_w = os.environ.get("PROLIX_PALLAS_NUM_WARPS", "").strip()
    env_s = os.environ.get("PROLIX_PALLAS_NUM_STAGES", "").strip()
    if env_w or env_s:
        return resolve_pallas_compiler_params("pme", grid_blocks=grid_blocks)
    return plt.CompilerParams(num_warps=4, num_stages=1)


def _bspline4_vec(u: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Order-4 cardinal B-spline weights for vector ``u`` of shape ``(B,)``."""
    dtype = u.dtype
    c1 = jnp.asarray(1.0, dtype=dtype)
    c3 = jnp.asarray(3.0, dtype=dtype)
    c4 = jnp.asarray(4.0, dtype=dtype)
    c6 = jnp.asarray(6.0, dtype=dtype)
    inv6 = jnp.asarray(1.0 / 6.0, dtype=dtype)
    u2 = u * u
    u3 = u2 * u
    w0 = (c1 - c3 * u + c3 * u2 - u3) * inv6
    w1 = (c4 - c6 * u2 + c3 * u3) * inv6
    w2 = (c1 + c3 * u + c3 * u2 - c3 * u3) * inv6
    w3 = u3 * inv6
    return (w0, w1, w2, w3)


def _bspline4_deriv_vec(u: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Order-4 cardinal B-spline derivatives for vector ``u`` of shape ``(B,)``."""
    dtype = u.dtype
    cm3 = jnp.asarray(-3.0, dtype=dtype)
    cm12 = jnp.asarray(-12.0, dtype=dtype)
    c3 = jnp.asarray(3.0, dtype=dtype)
    c6 = jnp.asarray(6.0, dtype=dtype)
    c9 = jnp.asarray(9.0, dtype=dtype)
    inv6 = jnp.asarray(1.0 / 6.0, dtype=dtype)
    u2 = u * u
    dw0 = (cm3 + c6 * u - c3 * u2) * inv6
    dw1 = (cm12 * u + c9 * u2) * inv6
    dw2 = (c3 + c6 * u - c9 * u2) * inv6
    dw3 = (c3 * u2) * inv6
    return (dw0, dw1, dw2, dw3)


def _select_stencil(
    w_tuple: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    offset: jax.Array,
) -> jax.Array:
    """Select B-spline weight per stencil offset without ``jnp.stack``."""
    w0, w1, w2, w3 = w_tuple
    zero = jnp.asarray(0.0, dtype=w0.dtype)
    return jnp.where(
        offset == 0,
        w0[:, None],
        jnp.where(
            offset == 1,
            w1[:, None],
            jnp.where(
                offset == 2,
                w2[:, None],
                jnp.where(offset == 3, w3[:, None], zero),
            ),
        ),
    )


# Order 5: a 5-wide stencil. The (y, z) plane has 25 points, padded to 32 lanes because Triton
# block shapes are powers of two; padded lanes carry zero weight and are masked out.
_SPME5_YZ = 32


def _bspline5_vec(u: jax.Array) -> tuple[jax.Array, ...]:
    """Order-5 cardinal B-spline weights for vector ``u`` of shape ``(B,)``."""
    dtype = u.dtype
    c1 = jnp.asarray(1.0, dtype=dtype)
    c2 = jnp.asarray(2.0, dtype=dtype)
    c3 = jnp.asarray(3.0, dtype=dtype)
    c4 = jnp.asarray(4.0, dtype=dtype)
    quarter = jnp.asarray(0.25, dtype=dtype)
    m0, m1, m2, m3 = _bspline4_vec(u)
    w0 = (c1 - u) * m0 * quarter
    w1 = ((u + c3) * m0 + (c2 - u) * m1) * quarter
    w2 = ((u + c2) * m1 + (c3 - u) * m2) * quarter
    w3 = ((u + c1) * m2 + (c4 - u) * m3) * quarter
    w4 = u * m3 * quarter
    return (w0, w1, w2, w3, w4)


def _bspline5_deriv_vec(u: jax.Array) -> tuple[jax.Array, ...]:
    """Order-5 cardinal B-spline derivatives for vector ``u`` of shape ``(B,)``."""
    m0, m1, m2, m3 = _bspline4_vec(u)
    zero = jnp.asarray(0.0, dtype=u.dtype)
    return (zero - m0, m0 - m1, m1 - m2, m2 - m3, m3)


def _select_stencil5(w_tuple: tuple[jax.Array, ...], offset: jax.Array) -> jax.Array:
    """Select the order-5 weight per stencil offset; zero outside ``0..4``."""
    w0, w1, w2, w3, w4 = w_tuple
    out = jnp.where(offset == 4, w4[:, None], jnp.asarray(0.0, dtype=w0.dtype))
    out = jnp.where(offset == 3, w3[:, None], out)
    out = jnp.where(offset == 2, w2[:, None], out)
    out = jnp.where(offset == 1, w1[:, None], out)
    return jnp.where(offset == 0, w0[:, None], out)


def _select_plane5(w_tuple: tuple[jax.Array, ...], plane: jax.Array) -> jax.Array:
    """Order-5 x weight of each lane for a scalar plane index."""
    w0, w1, w2, w3, w4 = w_tuple
    out = jnp.where(plane == 3, w3, w4)
    out = jnp.where(plane == 2, w2, out)
    out = jnp.where(plane == 1, w1, out)
    return jnp.where(plane == 0, w0, out)


def _yz_offsets5() -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(oy, oz, inside)`` for the padded 32-lane order-5 (y, z) plane."""
    s = jnp.arange(_SPME5_YZ, dtype=jnp.int32)
    oy = jnp.zeros((_SPME5_YZ,), dtype=jnp.int32)
    for k in range(1, 5):
        oy = oy + (s >= 5 * k).astype(jnp.int32)
    oz = s - jnp.int32(5) * oy
    return oy[None, :], oz[None, :], (s < 25)[None, :]


def _c2ospline3_vec(u: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Degree-10 C2OSpline<3> weights for vector ``u`` of shape ``(B,)``."""
    dtype = u.dtype
    c1 = jnp.asarray(1.0, dtype=dtype)
    c05 = jnp.asarray(0.5, dtype=dtype)
    cm05 = jnp.asarray(-0.5, dtype=dtype)
    c3 = jnp.asarray(C2OSPLINE3_S_COEFFS[0], dtype=dtype)
    c4 = jnp.asarray(C2OSPLINE3_S_COEFFS[1], dtype=dtype)
    c5 = jnp.asarray(C2OSPLINE3_S_COEFFS[2], dtype=dtype)
    s = u * (c1 - u)
    g = s * (cm05 + s * (cm05 + s * (c3 + s * (c4 + c5 * s))))
    w0 = c05 * (c1 - u) + g
    w2 = c05 * u + g
    w1 = c1 - w0 - w2
    return (w0, w1, w2)


def _c2ospline3_deriv_vec(u: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Degree-10 C2OSpline<3> derivatives wrt ``u`` for vector ``u`` of shape ``(B,)``."""
    dtype = u.dtype
    c1 = jnp.asarray(1.0, dtype=dtype)
    c2 = jnp.asarray(2.0, dtype=dtype)
    c05 = jnp.asarray(0.5, dtype=dtype)
    cm05 = jnp.asarray(-0.5, dtype=dtype)
    cm1 = jnp.asarray(-1.0, dtype=dtype)
    cm2 = jnp.asarray(-2.0, dtype=dtype)
    d3 = jnp.asarray(3.0 * C2OSPLINE3_S_COEFFS[0], dtype=dtype)
    d4 = jnp.asarray(4.0 * C2OSPLINE3_S_COEFFS[1], dtype=dtype)
    d5 = jnp.asarray(5.0 * C2OSPLINE3_S_COEFFS[2], dtype=dtype)
    s = u * (c1 - u)
    q_poly = cm05 + s * (cm1 + s * (d3 + s * (d4 + d5 * s)))
    dg = (c1 - c2 * u) * q_poly
    dw0 = cm05 + dg
    dw1 = cm2 * dg
    dw2 = c05 + dg
    return (dw0, dw1, dw2)


def _select_stencil3(
    w_tuple: tuple[jax.Array, jax.Array, jax.Array],
    offset: jax.Array,
) -> jax.Array:
    """Select C2OSpline<3> weight per stencil offset without ``jnp.stack``."""
    w0, w1, w2 = w_tuple
    zero = jnp.asarray(0.0, dtype=w0.dtype)
    return jnp.where(
        offset == 0,
        w0[:, None],
        jnp.where(
            offset == 1,
            w1[:, None],
            jnp.where(offset == 2, w2[:, None], zero),
        ),
    )


def _wrap_grid_idx(idx: jax.Array, K: int) -> jax.Array:
    """Wrap integer grid indices modulo ``K``, specializing powers of 2 to bitwise AND."""
    idx_i32 = idx.astype(jnp.int32)
    if K > 0 and (K & (K - 1)) == 0:
        return idx_i32 & jnp.int32(K - 1)
    return jnp.mod(idx_i32, jnp.int32(K))


def _infer_is_triclinic_pme(
    box_size: jax.Array,
    B: int,
    is_triclinic: bool = False,
) -> bool:
    """Resolve ``is_triclinic`` while preserving ``B == 3`` ``(3, 3)`` orthorhombic disambiguation."""
    if is_triclinic:
        return True
    box_arr = jnp.asarray(box_size)
    if box_arr.ndim >= 1 and int(box_arr.shape[-1]) == 9:
        return True
    if box_arr.ndim == 3 and box_arr.shape[-2:] == (3, 3):
        return True
    return bool(box_arr.ndim == 2 and box_arr.shape == (3, 3) and int(B) != 3)


def _extract_single_triclinic_box_mat(
    box_arr: jax.Array,
    dtype: jax.typing.DTypeLike,
) -> jax.Array:
    """Extract a single ``(3, 3)`` lower-triangular box matrix from ``box_arr``."""
    b = jnp.asarray(box_arr, dtype=dtype)
    if b.ndim == 3 and b.shape[-2:] == (3, 3):
        return b[0]
    if b.ndim == 2 and b.shape == (3, 3):
        return b
    if b.ndim == 2 and b.shape[-1] == 9:
        return b[0, :9].reshape(3, 3)
    if b.ndim == 1 and b.shape[0] == 9:
        return b.reshape(3, 3)
    d = b[0, :3] if b.ndim >= 2 else b[:3]
    return jnp.diag(d)


def compute_pme_spatial_perm(
    positions: jax.Array,
    box_size: jax.Array,
    grid_dims: tuple[int, int, int],
    atom_mask: jax.Array | None = None,
    *,
    is_triclinic: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """MK-53: Compute spatial 3D grid-cell permutation ``(perm, inv_perm)`` for SPME locality.

    Sorting atoms by their coarse 3D PME grid cell before ``spread_charges_pallas`` /
    ``gather_pallas`` groups spatially adjacent atoms into the same 32-atom Pallas CTA,
    maximizing L2 cache hit rate on the ``64^3`` PME mesh and pushing ghost atoms (`~atom_mask`)
    to the trailing CTAs where they exit in O(1).
    """
    B_in = int(positions.shape[0]) if positions.ndim == 3 else 1
    eff_tri = _infer_is_triclinic_pme(box_size, B_in, is_triclinic)
    pos_single = positions[0] if positions.ndim == 3 else positions
    box_arr = jnp.asarray(box_size, dtype=pos_single.dtype)
    Kx, Ky, Kz = int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2])
    k_vec = jnp.asarray([Kx, Ky, Kz], dtype=pos_single.dtype)
    if eff_tri:
        h_mat = _extract_single_triclinic_box_mat(box_arr, pos_single.dtype)
        b_inv = invert_box_lower_triangular(h_mat)
        s = jnp.matmul(pos_single, b_inv, precision=jax.lax.Precision.HIGHEST)
        frac = (s - jnp.floor(s)) * k_vec[None, :]
    else:
        if box_arr.ndim == 3:
            box_1 = jnp.diag(box_arr[0])
        elif box_arr.ndim == 2:
            box_1 = jnp.diag(box_arr) if (box_arr.shape == (3, 3) and B_in != 3) else box_arr[0, :3]
        else:
            box_1 = box_arr[:3]
        safe_box = jnp.where(box_1 > 0, box_1, jnp.ones_like(box_1))
        frac = jnp.mod(pos_single, safe_box[None, :]) * (k_vec / safe_box)[None, :]
    g_idx = jnp.clip(
        jnp.floor(frac).astype(jnp.int32),
        jnp.zeros((3,), dtype=jnp.int32),
        jnp.asarray([Kx - 1, Ky - 1, Kz - 1], dtype=jnp.int32),
    )
    # Sort by 4x4x4 sub-grid tiles so each 32-atom CTA lands in a compact L2-resident sub-volume
    cell_key = (
        (g_idx[:, 0] >> 2) * ((Ky // 4 + 1) * (Kz // 4 + 1))
        + (g_idx[:, 1] >> 2) * (Kz // 4 + 1)
        + (g_idx[:, 2] >> 2)
    ).astype(jnp.int32)
    if atom_mask is not None:
        m_single = atom_mask[0] if atom_mask.ndim == 2 else atom_mask
        sentinel = jnp.int32(Kx * Ky * Kz + 1)
        cell_key = jnp.where(jnp.asarray(m_single, dtype=jnp.bool_), cell_key, sentinel)
    perm = jnp.argsort(cell_key).astype(jnp.int32)
    inv_perm = jnp.argsort(perm).astype(jnp.int32)
    return perm, inv_perm


def _resolve_pme_active_atoms(
    n_active_atoms: int | None,
    n_atoms: int,
    atom_mask: jax.Array | None = None,
) -> int:
    del atom_mask
    if n_active_atoms is not None:
        return min(n_atoms, max(1, int(n_active_atoms)))
    raw = os.environ.get("PROLIX_ACTIVE_ATOMS", "").strip()
    if raw:
        try:
            return min(n_atoms, max(1, int(raw)))
        except ValueError:
            pass
    return n_atoms


def _normalize_pme_box_batch(  # noqa: PLR0911
    box_size: jax.Array,
    b_box: bool,
    B: int,
    dtype: jax.typing.DTypeLike,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Normalize orthorhombic box to ``(1_or_B, 3)`` or triclinic box to row-major ``(1_or_B, 9)``."""
    box_arr = jnp.asarray(box_size, dtype=dtype)
    if is_triclinic:
        if box_arr.ndim == 3 and box_arr.shape[-2:] == (3, 3):
            flat = box_arr.reshape(box_arr.shape[0], 9)
            return jnp.broadcast_to(flat, (B, 9)) if b_box else flat[:1]
        if box_arr.ndim == 2 and box_arr.shape == (3, 3):
            flat1 = box_arr.reshape(1, 9)
            return jnp.broadcast_to(flat1, (B, 9)) if b_box else flat1
        if box_arr.ndim == 2 and box_arr.shape[-1] == 9:
            return jnp.broadcast_to(box_arr[:, :9], (B, 9)) if b_box else box_arr[:1, :9]
        if box_arr.ndim == 1 and box_arr.shape[0] == 9:
            flat1 = box_arr[None, :9]
            return jnp.broadcast_to(flat1, (B, 9)) if b_box else flat1
        if box_arr.ndim == 2:
            d_b = jnp.broadcast_to(box_arr[:, :3], (B, 3)) if b_box else box_arr[:1, :3]
            return jax.vmap(jnp.diag)(d_b).reshape(d_b.shape[0], 9)
        d_1 = jnp.diag(box_arr[:3]).reshape(1, 9)
        return jnp.broadcast_to(d_1, (B, 9)) if b_box else d_1

    if b_box:
        if box_arr.ndim == 3:
            out = jnp.diagonal(box_arr, axis1=-2, axis2=-1)
        elif box_arr.ndim == 1:
            out = jnp.broadcast_to(box_arr[None, :3], (B, 3))
        elif box_arr.shape == (3, 3):
            is_diag = (
                (box_arr[0, 1] == 0)
                & (box_arr[0, 2] == 0)
                & (box_arr[1, 0] == 0)
                & (box_arr[1, 2] == 0)
                & (box_arr[2, 0] == 0)
                & (box_arr[2, 1] == 0)
            )
            diag_b = jnp.broadcast_to(jnp.diag(box_arr)[None, :], (B, 3))
            out = jnp.where(is_diag, diag_b, box_arr[:, :3]) if B == 3 else diag_b
        else:
            out = box_arr[:, :3]
        return out
    if box_arr.ndim == 3:
        d1 = jnp.diagonal(box_arr[0], axis1=-2, axis2=-1)
    elif box_arr.ndim == 2:
        d1 = jnp.diag(box_arr) if box_arr.shape == (3, 3) else box_arr[0, :3]
    else:
        d1 = box_arr[:3]
    return d1[None, :]


def _spread_charges_pallas_soa(
    B: int,
    in_batched: tuple[bool, bool, bool, bool],
    pos_x: jax.Array,
    pos_y: jax.Array,
    pos_z: jax.Array,
    q_flat: jax.Array,
    mask_flat: jax.Array,
    box_flat: jax.Array,
    grid_dims: tuple[int, int, int],
    n_stride: int,
    n_act: int,
    interpret: bool = False,
    *,
    is_triclinic: bool = False,
    order: int = 4,
) -> jax.Array:
    """Zero-glue SoA Pallas SPME charge spread with MK-70 8x8x8 register-brick coalescing."""
    if order == 3:
        return _spread_charges_3pt_pallas_soa(
            B,
            in_batched,
            pos_x,
            pos_y,
            pos_z,
            q_flat,
            mask_flat,
            box_flat,
            grid_dims,
            n_stride,
            n_act,
            interpret,
            is_triclinic=is_triclinic,
        )
    if order == 5:
        return _spread_charges_5pt_pallas_soa(
            B,
            in_batched,
            pos_x,
            pos_y,
            pos_z,
            q_flat,
            mask_flat,
            box_flat,
            grid_dims,
            n_stride,
            n_act,
            interpret,
            is_triclinic=is_triclinic,
        )
    if order != 4:
        raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")
    interpret = bool(interpret) or in_export_context()
    b_pos, b_q, b_m, b_box = in_batched
    box_stride = 9 if is_triclinic else 3
    eff_b_box = bool(b_box) and int(box_flat.size) >= B * box_stride
    Kx, Ky, Kz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    mesh_stride = Kx * Ky * Kz
    n_blocks = max(1, (n_act + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)
    dtype = pos_x.dtype
    mesh0_flat = jnp.zeros((B * mesh_stride,), dtype=dtype)
    use_brick = (not interpret) and (Kx >= 8) and (Ky >= 8) and (Kz >= 8) and (
        os.environ.get("PROLIX_PME_DISABLE_BRICK", "").strip() != "1"
    )

    def _spread_kernel(px_ref, py_ref, pz_ref, charges_ref, mask_ref, box_ref, mesh_in_ref, mesh_out_ref):
        del mesh_in_ref
        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        local_idx = jnp.arange(_SPME_BLOCK_N, dtype=jnp.int32)
        offs = pid * _SPME_BLOCK_N + local_idx

        pos_base = (b_id if b_pos else 0) * n_stride
        q_base = (b_id if b_q else 0) * n_stride
        m_base = (b_id if b_m else 0) * n_stride
        box_base = (b_id if eff_b_box else 0) * box_stride
        mesh_base = b_id * mesh_stride

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        in_bounds = offs < n_act
        is_real = (_pl_load(mask_ref, (m_base + offs,), mask=in_bounds, other=0) > 0) & in_bounds
        qi = _pl_load(charges_ref, (q_base + offs,), mask=is_real, other=zero)
        active_q = is_real & (jnp.abs(qi) > zero)

        def _do_spread(_):
            px = _pl_load(px_ref, (pos_base + offs,), mask=active_q, other=zero)
            py = _pl_load(py_ref, (pos_base + offs,), mask=active_q, other=zero)
            pz = _pl_load(pz_ref, (pos_base + offs,), mask=active_q, other=zero)

            kx = jnp.asarray(Kx, dtype=dtype)
            ky = jnp.asarray(Ky, dtype=dtype)
            kz = jnp.asarray(Kz, dtype=dtype)

            if is_triclinic:
                eps_b = jnp.asarray(1e-6, dtype=dtype)
                ax = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                bx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 3, dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.full((1,), 4, dtype=jnp.int32),))[0]
                cx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 6, dtype=jnp.int32),))[0]
                cy_t = _pl_load(box_ref, (box_base + jnp.full((1,), 7, dtype=jnp.int32),))[0]
                cz = _pl_load(box_ref, (box_base + jnp.full((1,), 8, dtype=jnp.int32),))[0]
                b00 = one / jnp.maximum(ax, eps_b)
                b11 = one / jnp.maximum(by, eps_b)
                b22 = one / jnp.maximum(cz, eps_b)
                b10 = (zero - bx_t) * b00 * b11
                b21 = (zero - cy_t) * b11 * b22
                b20 = (bx_t * cy_t - by * cx_t) * (b00 * b11 * b22)
                sx_raw = px * b00 + py * b10 + pz * b20
                sy_raw = py * b11 + pz * b21
                sz_raw = pz * b22
                frac_x = (sx_raw - jnp.floor(sx_raw)) * kx
                frac_y = (sy_raw - jnp.floor(sy_raw)) * ky
                frac_z = (sz_raw - jnp.floor(sz_raw)) * kz
            else:
                bx = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.ones((1,), dtype=jnp.int32),))[0]
                bz = _pl_load(box_ref, (box_base + jnp.full((1,), 2, dtype=jnp.int32),))[0]
                frac_x = px * (kx / bx)
                frac_y = py * (ky / by)
                frac_z = pz * (kz / bz)
            gx = jnp.floor(frac_x)
            gy = jnp.floor(frac_y)
            gz = jnp.floor(frac_z)
            ux = frac_x - gx
            uy = frac_y - gy
            uz = frac_z - gz

            wx = _bspline4_vec(ux)
            wy = _bspline4_vec(uy)
            wz = _bspline4_vec(uz)

            gxi = gx.astype(jnp.int32)
            gyi = gy.astype(jnp.int32)
            gzi = gz.astype(jnp.int32)
            ky_kz = Ky * Kz

            def _scatter_fallback(_):
                # MK-49 / MK-53: Separable (_SPME_BLOCK_N=16, 16) YZ-plane stencil streamed via fori_loop
                s_yz = jnp.arange(16, dtype=jnp.int32)
                oy = (s_yz >> 2)[None, :]
                oz = (s_yz & 3)[None, :]

                iy_16 = _wrap_grid_idx(gyi[:, None] + oy - 1, Ky)
                iz_16 = _wrap_grid_idx(gzi[:, None] + oz - 1, Kz)
                iyz_16 = mesh_base + iy_16 * Kz + iz_16

                wy_16 = _select_stencil(wy, oy)
                wz_16 = _select_stencil(wz, oz)
                q_wyz_16 = jnp.where(active_q[:, None], qi[:, None] * (wy_16 * wz_16), zero)
                mask_16 = jnp.broadcast_to(active_q[:, None], (_SPME_BLOCK_N, 16)).reshape(
                    _SPME_BLOCK_N * 16
                )

                def _ox_step(ox_i, _):
                    ix_plane = _wrap_grid_idx(gxi + (ox_i - jnp.int32(1)), Kx)[:, None] * jnp.int32(
                        ky_kz
                    )
                    flat_idx_16 = (ix_plane + iyz_16).reshape(_SPME_BLOCK_N * 16)
                    wx_i = jnp.where(
                        ox_i == 0,
                        wx[0],
                        jnp.where(ox_i == 1, wx[1], jnp.where(ox_i == 2, wx[2], wx[3])),
                    )
                    w_16 = (wx_i[:, None] * q_wyz_16).astype(dtype).reshape(_SPME_BLOCK_N * 16)
                    if interpret:
                        def _serial_atomic(k, _, idx_vec=flat_idx_16, w_vec=w_16):
                            plt.atomic_add(mesh_out_ref, (idx_vec[k],), w_vec[k])

                        jax.lax.fori_loop(0, _SPME_BLOCK_N * 16, _serial_atomic, None)
                    else:
                        plt.atomic_add(mesh_out_ref, (flat_idx_16,), w_16, mask=mask_16)

                jax.lax.fori_loop(0, 4, _ox_step, None)

            if use_brick:
                # MK-70: Coalesced 8x8x8 local register brick when all 16 Morton-sorted atoms'
                # 4x4x4 stencils lie within an 8x8x8 sub-brick (span <= 4 cells per axis).
                first_lane = jnp.min(
                    jnp.where(active_q, local_idx, jnp.int32(_SPME_BLOCK_N))
                ).astype(jnp.int32)
                is_first = local_idx == first_lane
                g0_x = jnp.sum(jnp.where(is_first, gxi, jnp.int32(0)), dtype=jnp.int32).astype(jnp.int32)
                g0_y = jnp.sum(jnp.where(is_first, gyi, jnp.int32(0)), dtype=jnp.int32).astype(jnp.int32)
                g0_z = jnp.sum(jnp.where(is_first, gzi, jnp.int32(0)), dtype=jnp.int32).astype(jnp.int32)

                rel_x = jnp.where(
                    active_q,
                    _wrap_grid_idx(gxi - g0_x + jnp.int32(Kx // 2), Kx) - jnp.int32(Kx // 2),
                    jnp.int32(0),
                ).astype(jnp.int32)
                rel_y = jnp.where(
                    active_q,
                    _wrap_grid_idx(gyi - g0_y + jnp.int32(Ky // 2), Ky) - jnp.int32(Ky // 2),
                    jnp.int32(0),
                ).astype(jnp.int32)
                rel_z = jnp.where(
                    active_q,
                    _wrap_grid_idx(gzi - g0_z + jnp.int32(Kz // 2), Kz) - jnp.int32(Kz // 2),
                    jnp.int32(0),
                ).astype(jnp.int32)

                min_rx = jnp.min(rel_x).astype(jnp.int32)
                max_rx = jnp.max(rel_x).astype(jnp.int32)
                min_ry = jnp.min(rel_y).astype(jnp.int32)
                max_ry = jnp.max(rel_y).astype(jnp.int32)
                min_rz = jnp.min(rel_z).astype(jnp.int32)
                max_rz = jnp.max(rel_z).astype(jnp.int32)

                fits_brick = (
                    ((max_rx - min_rx) <= 4)
                    & ((max_ry - min_ry) <= 4)
                    & ((max_rz - min_rz) <= 4)
                )

                def _brick_spread(_):
                    dx = (rel_x - min_rx).astype(jnp.int32)
                    dy = (rel_y - min_ry).astype(jnp.int32)
                    dz = (rel_z - min_rz).astype(jnp.int32)
                    u8 = jnp.arange(8, dtype=jnp.int32)[None, :]

                    wy_8 = jnp.where(active_q[:, None], _select_stencil(wy, u8 - dy[:, None]), zero)
                    wz_8 = jnp.where(active_q[:, None], _select_stencil(wz, u8 - dz[:, None]), zero)

                    u8_1d = jnp.arange(8, dtype=jnp.int32)
                    iy_8 = _wrap_grid_idx(g0_y + min_ry - jnp.int32(1) + u8_1d, Ky)
                    iz_8 = _wrap_grid_idx(g0_z + min_rz - jnp.int32(1) + u8_1d, Kz)
                    iyz_64 = (
                        mesh_base + (iy_8[:, None] * jnp.int32(Kz) + iz_8[None, :]).reshape(64)
                    ).astype(jnp.int32)

                    def _ux_step(ux_i, _):
                        off_x = (ux_i - dx).astype(jnp.int32)
                        wx_u = jnp.where(
                            off_x == 0,
                            wx[0],
                            jnp.where(
                                off_x == 1,
                                wx[1],
                                jnp.where(
                                    off_x == 2,
                                    wx[2],
                                    jnp.where(off_x == 3, wx[3], zero),
                                ),
                            ),
                        )
                        q_wx_u = jnp.where(active_q, qi * wx_u, zero)
                        q_wxy_8 = q_wx_u[:, None] * wy_8
                        brick_plane = jnp.sum(
                            (q_wxy_8[:, :, None] * wz_8[:, None, :]).reshape(_SPME_BLOCK_N, 64),
                            axis=0,
                        ).astype(dtype)
                        ix_u = _wrap_grid_idx(
                            g0_x + min_rx - jnp.int32(1) + ux_i, Kx
                        )
                        flat_idx_64 = (ix_u * jnp.int32(ky_kz) + iyz_64).astype(jnp.int32)
                        nz_mask = jnp.abs(brick_plane) > zero
                        if interpret:
                            def _serial_b(k, _, idx_v=flat_idx_64, p_v=brick_plane):
                                plt.atomic_add(mesh_out_ref, (idx_v[k],), p_v[k])

                            jax.lax.fori_loop(0, 64, _serial_b, None)
                        else:
                            plt.atomic_add(mesh_out_ref, (flat_idx_64,), brick_plane, mask=nz_mask)

                    jax.lax.fori_loop(0, 8, _ux_step, None)

                jax.lax.cond(fits_brick, _brick_spread, _scatter_fallback, None)
            else:
                _scatter_fallback(None)

        jax.lax.cond(
            jnp.max(active_q.astype(jnp.int32)) > 0,
            _do_spread,
            lambda _: None,
            None,
        )

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    mesh_flat = pl.pallas_call(
        _spread_kernel,
        out_shape=jax.ShapeDtypeStruct((B * mesh_stride,), dtype),
        in_specs=[any_spec] * 7,
        out_specs=any_spec,
        grid=(B, n_blocks),
        interpret=interpret,
        compiler_params=_pme_compiler_params(B * n_blocks) if not interpret else None,
        input_output_aliases={6: 0},
        name="pme_charge_spread",
    )(pos_x, pos_y, pos_z, q_flat, mask_flat, box_flat, mesh0_flat)
    return mesh_flat.reshape((B, Kx, Ky, Kz))


def _spread_charges_3pt_pallas_soa(
    B: int,
    in_batched: tuple[bool, bool, bool, bool],
    pos_x: jax.Array,
    pos_y: jax.Array,
    pos_z: jax.Array,
    q_flat: jax.Array,
    mask_flat: jax.Array,
    box_flat: jax.Array,
    grid_dims: tuple[int, int, int],
    n_stride: int,
    n_act: int,
    interpret: bool = False,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Zero-glue SoA Pallas C2OSpline<3> charge spread with MK-70 8x8x8 register-brick coalescing."""
    in_export = in_export_context()
    interpret = bool(interpret) or in_export
    b_pos, b_q, b_m, b_box = in_batched
    box_stride = 9 if is_triclinic else 3
    eff_b_box = bool(b_box) and int(box_flat.size) >= B * box_stride
    Kx, Ky, Kz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    mesh_stride = Kx * Ky * Kz
    n_blocks = max(1, (n_act + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)
    dtype = pos_x.dtype
    mesh0_flat = jnp.zeros((B * mesh_stride,), dtype=dtype)
    force_brick = (not in_export) and (
        os.environ.get("PROLIX_PME_FORCE_BRICK", "").strip() == "1"
    )
    disable_brick = os.environ.get("PROLIX_PME_DISABLE_BRICK", "").strip() == "1"
    use_brick = (
        ((not interpret) or force_brick)
        and (Kx >= 8)
        and (Ky >= 8)
        and (Kz >= 8)
        and (not disable_brick)
    )

    def _spread3_kernel(
        px_ref, py_ref, pz_ref, charges_ref, mask_ref, box_ref, mesh_in_ref, mesh_out_ref
    ):
        del mesh_in_ref
        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        local_idx = jnp.arange(_SPME_BLOCK_N, dtype=jnp.int32)
        offs = pid * _SPME_BLOCK_N + local_idx

        pos_base = (b_id if b_pos else 0) * n_stride
        q_base = (b_id if b_q else 0) * n_stride
        m_base = (b_id if b_m else 0) * n_stride
        box_base = (b_id if eff_b_box else 0) * box_stride
        mesh_base = b_id * mesh_stride

        zero = jnp.asarray(0.0, dtype=dtype)
        c05 = jnp.asarray(0.5, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        in_bounds = offs < n_act
        is_real = (_pl_load(mask_ref, (m_base + offs,), mask=in_bounds, other=0) > 0) & in_bounds
        qi = _pl_load(charges_ref, (q_base + offs,), mask=is_real, other=zero)
        active_q = is_real & (jnp.abs(qi) > zero)

        def _do_spread(_):
            px = _pl_load(px_ref, (pos_base + offs,), mask=active_q, other=zero)
            py = _pl_load(py_ref, (pos_base + offs,), mask=active_q, other=zero)
            pz = _pl_load(pz_ref, (pos_base + offs,), mask=active_q, other=zero)

            kx = jnp.asarray(Kx, dtype=dtype)
            ky = jnp.asarray(Ky, dtype=dtype)
            kz = jnp.asarray(Kz, dtype=dtype)

            if is_triclinic:
                eps_b = jnp.asarray(1e-6, dtype=dtype)
                ax = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                bx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 3, dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.full((1,), 4, dtype=jnp.int32),))[0]
                cx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 6, dtype=jnp.int32),))[0]
                cy_t = _pl_load(box_ref, (box_base + jnp.full((1,), 7, dtype=jnp.int32),))[0]
                cz = _pl_load(box_ref, (box_base + jnp.full((1,), 8, dtype=jnp.int32),))[0]
                b00 = one / jnp.maximum(ax, eps_b)
                b11 = one / jnp.maximum(by, eps_b)
                b22 = one / jnp.maximum(cz, eps_b)
                b10 = (zero - bx_t) * b00 * b11
                b21 = (zero - cy_t) * b11 * b22
                b20 = (bx_t * cy_t - by * cx_t) * (b00 * b11 * b22)
                sx_raw = px * b00 + py * b10 + pz * b20
                sy_raw = py * b11 + pz * b21
                sz_raw = pz * b22
                frac_x = (sx_raw - jnp.floor(sx_raw)) * kx
                frac_y = (sy_raw - jnp.floor(sy_raw)) * ky
                frac_z = (sz_raw - jnp.floor(sz_raw)) * kz
            else:
                bx = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.ones((1,), dtype=jnp.int32),))[0]
                bz = _pl_load(box_ref, (box_base + jnp.full((1,), 2, dtype=jnp.int32),))[0]
                frac_x = px * (kx / bx)
                frac_y = py * (ky / by)
                frac_z = pz * (kz / bz)

            gx = jnp.floor(frac_x + c05)
            gy = jnp.floor(frac_y + c05)
            gz = jnp.floor(frac_z + c05)
            ux = frac_x - gx + c05
            uy = frac_y - gy + c05
            uz = frac_z - gz + c05

            wx = _c2ospline3_vec(ux)
            wy = _c2ospline3_vec(uy)
            wz = _c2ospline3_vec(uz)

            gxi = gx.astype(jnp.int32)
            gyi = gy.astype(jnp.int32)
            gzi = gz.astype(jnp.int32)
            ky_kz = Ky * Kz

            def _scatter_fallback(_):
                # Separable (_SPME_BLOCK_N=16, 16) YZ-plane stencil (9 active 3x3 points)
                # streamed across 3 X-planes via fori_loop to keep peak live regs minimal.
                s_yz = jnp.arange(16, dtype=jnp.int32)
                in_yz = s_yz < 9
                oy_1d = jnp.where(
                    s_yz < 3,
                    jnp.int32(0),
                    jnp.where(s_yz < 6, jnp.int32(1), jnp.int32(2)),
                )
                oz_1d = s_yz - jnp.int32(3) * oy_1d
                oy = oy_1d[None, :]
                oz = oz_1d[None, :]

                iy_16 = _wrap_grid_idx(gyi[:, None] + oy - 1, Ky)
                iz_16 = _wrap_grid_idx(gzi[:, None] + oz - 1, Kz)
                iyz_16 = mesh_base + iy_16 * jnp.int32(Kz) + iz_16

                wy_16 = _select_stencil3(wy, oy)
                wz_16 = _select_stencil3(wz, oz)
                active_yz = active_q[:, None] & in_yz[None, :]
                q_wyz_16 = jnp.where(active_yz, qi[:, None] * (wy_16 * wz_16), zero)
                mask_16 = active_yz.reshape(_SPME_BLOCK_N * 16)

                def _ox_step(ox_i, _):
                    ix_plane = _wrap_grid_idx(gxi + (ox_i - jnp.int32(1)), Kx)[:, None] * jnp.int32(
                        ky_kz
                    )
                    flat_idx_16 = (ix_plane + iyz_16).reshape(_SPME_BLOCK_N * 16)
                    wx_i = jnp.where(
                        ox_i == 0,
                        wx[0],
                        jnp.where(ox_i == 1, wx[1], wx[2]),
                    )
                    w_16 = (wx_i[:, None] * q_wyz_16).astype(dtype).reshape(_SPME_BLOCK_N * 16)
                    if interpret:
                        def _serial_atomic(k, _, idx_vec=flat_idx_16, w_vec=w_16, m_vec=mask_16):
                            def _add(_a):
                                plt.atomic_add(mesh_out_ref, (idx_vec[k],), w_vec[k])

                            jax.lax.cond(m_vec[k], _add, lambda _a: None, None)

                        jax.lax.fori_loop(0, _SPME_BLOCK_N * 16, _serial_atomic, None)
                    else:
                        plt.atomic_add(mesh_out_ref, (flat_idx_16,), w_16, mask=mask_16)

                jax.lax.fori_loop(jnp.int32(0), jnp.int32(3), _ox_step, None)

            if use_brick:
                # Track C3 / MK-70: Coalesced 8x8x8 local register brick when all 16
                # spatially sorted atoms' 3x3x3 C2OSpline<3> stencils lie within an
                # 8x8x8 sub-brick (center span <= 5 cells per axis, active X-planes <= 8).
                first_lane = jnp.min(
                    jnp.where(active_q, local_idx, jnp.int32(_SPME_BLOCK_N))
                ).astype(jnp.int32)
                is_first = local_idx == first_lane
                g0_x = jnp.sum(jnp.where(is_first, gxi, jnp.int32(0)), dtype=jnp.int32).astype(
                    jnp.int32
                )
                g0_y = jnp.sum(jnp.where(is_first, gyi, jnp.int32(0)), dtype=jnp.int32).astype(
                    jnp.int32
                )
                g0_z = jnp.sum(jnp.where(is_first, gzi, jnp.int32(0)), dtype=jnp.int32).astype(
                    jnp.int32
                )

                rel_x = jnp.where(
                    active_q,
                    _wrap_grid_idx(gxi - g0_x + jnp.int32(Kx // 2), Kx) - jnp.int32(Kx // 2),
                    jnp.int32(0),
                ).astype(jnp.int32)
                rel_y = jnp.where(
                    active_q,
                    _wrap_grid_idx(gyi - g0_y + jnp.int32(Ky // 2), Ky) - jnp.int32(Ky // 2),
                    jnp.int32(0),
                ).astype(jnp.int32)
                rel_z = jnp.where(
                    active_q,
                    _wrap_grid_idx(gzi - g0_z + jnp.int32(Kz // 2), Kz) - jnp.int32(Kz // 2),
                    jnp.int32(0),
                ).astype(jnp.int32)

                min_rx = jnp.min(rel_x).astype(jnp.int32)
                max_rx = jnp.max(rel_x).astype(jnp.int32)
                min_ry = jnp.min(rel_y).astype(jnp.int32)
                max_ry = jnp.max(rel_y).astype(jnp.int32)
                min_rz = jnp.min(rel_z).astype(jnp.int32)
                max_rz = jnp.max(rel_z).astype(jnp.int32)

                fits_brick = (
                    ((max_rx - min_rx) <= 5)
                    & ((max_ry - min_ry) <= 5)
                    & ((max_rz - min_rz) <= 5)
                )

                def _brick_spread(_):
                    dx = (rel_x - min_rx).astype(jnp.int32)
                    dy = (rel_y - min_ry).astype(jnp.int32)
                    dz = (rel_z - min_rz).astype(jnp.int32)
                    u8 = jnp.arange(8, dtype=jnp.int32)[None, :]

                    wy_8 = jnp.where(
                        active_q[:, None], _select_stencil3(wy, u8 - dy[:, None]), zero
                    )
                    wz_8 = jnp.where(
                        active_q[:, None], _select_stencil3(wz, u8 - dz[:, None]), zero
                    )

                    u8_1d = jnp.arange(8, dtype=jnp.int32)
                    iy_8 = _wrap_grid_idx(g0_y + min_ry - jnp.int32(1) + u8_1d, Ky)
                    iz_8 = _wrap_grid_idx(g0_z + min_rz - jnp.int32(1) + u8_1d, Kz)
                    iyz_64 = (
                        mesh_base + (iy_8[:, None] * jnp.int32(Kz) + iz_8[None, :]).reshape(64)
                    ).astype(jnp.int32)

                    ix_base = (g0_x + min_rx - jnp.int32(1)).astype(jnp.int32)
                    n_x_planes = (max_rx - min_rx + jnp.int32(3)).astype(jnp.int32)

                    def _ux_step(ux_i, _):
                        off_x = (ux_i - dx).astype(jnp.int32)
                        wx_u = jnp.where(
                            off_x == 0,
                            wx[0],
                            jnp.where(
                                off_x == 1,
                                wx[1],
                                jnp.where(off_x == 2, wx[2], zero),
                            ),
                        )
                        q_wx_u = jnp.where(active_q, qi * wx_u, zero)
                        q_wxy_8 = q_wx_u[:, None] * wy_8
                        brick_plane = jnp.sum(
                            (q_wxy_8[:, :, None] * wz_8[:, None, :]).reshape(_SPME_BLOCK_N, 64),
                            axis=0,
                        ).astype(dtype)
                        ix_u = _wrap_grid_idx(ix_base + ux_i, Kx)
                        flat_idx_64 = (ix_u * jnp.int32(ky_kz) + iyz_64).astype(jnp.int32)
                        nz_mask = jnp.abs(brick_plane) > zero
                        if interpret:
                            def _serial_b(k, _, idx_v=flat_idx_64, p_v=brick_plane, m_v=nz_mask):
                                def _add(_a):
                                    plt.atomic_add(mesh_out_ref, (idx_v[k],), p_v[k])

                                jax.lax.cond(m_v[k], _add, lambda _a: None, None)

                            jax.lax.fori_loop(0, 64, _serial_b, None)
                        else:
                            plt.atomic_add(mesh_out_ref, (flat_idx_64,), brick_plane, mask=nz_mask)

                    jax.lax.fori_loop(jnp.int32(0), n_x_planes, _ux_step, None)

                jax.lax.cond(fits_brick, _brick_spread, _scatter_fallback, None)
            else:
                _scatter_fallback(None)

        jax.lax.cond(
            jnp.max(active_q.astype(jnp.int32)) > 0,
            _do_spread,
            lambda _: None,
            None,
        )

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    mesh_flat = pl.pallas_call(
        _spread3_kernel,
        out_shape=jax.ShapeDtypeStruct((B * mesh_stride,), dtype),
        in_specs=[any_spec] * 7,
        out_specs=any_spec,
        grid=(B, n_blocks),
        interpret=interpret,
        compiler_params=_pme_compiler_params(B * n_blocks) if not interpret else None,
        input_output_aliases={6: 0},
        name="pme_charge_spread_3pt",
    )(pos_x, pos_y, pos_z, q_flat, mask_flat, box_flat, mesh0_flat)
    return mesh_flat.reshape((B, Kx, Ky, Kz))


def _spread_charges_5pt_pallas_soa(
    B: int,
    in_batched: tuple[bool, bool, bool, bool],
    pos_x: jax.Array,
    pos_y: jax.Array,
    pos_z: jax.Array,
    q_flat: jax.Array,
    mask_flat: jax.Array,
    box_flat: jax.Array,
    grid_dims: tuple[int, int, int],
    n_stride: int,
    n_act: int,
    interpret: bool = False,
    *,
    is_triclinic: bool = False,
) -> jax.Array:
    """Order-5 Pallas SPME charge spread with 8x8x8 register-brick coalescing."""
    in_export = in_export_context()
    interpret = bool(interpret) or in_export
    b_pos, b_q, b_m, b_box = in_batched
    box_stride = 9 if is_triclinic else 3
    eff_b_box = bool(b_box) and int(box_flat.size) >= B * box_stride
    Kx, Ky, Kz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    mesh_stride = Kx * Ky * Kz
    n_blocks = max(1, (n_act + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)
    dtype = pos_x.dtype
    mesh0_flat = jnp.zeros((B * mesh_stride,), dtype=dtype)
    force_brick = (not in_export) and (
        os.environ.get("PROLIX_PME_FORCE_BRICK", "").strip() == "1"
    )
    disable_brick = os.environ.get("PROLIX_PME_DISABLE_BRICK", "").strip() == "1"
    use_brick = (
        ((not interpret) or force_brick)
        and (Kx >= 8)
        and (Ky >= 8)
        and (Kz >= 8)
        and (not disable_brick)
    )

    def _spread5_kernel(
        px_ref, py_ref, pz_ref, charges_ref, mask_ref, box_ref, mesh_in_ref, mesh_out_ref
    ):
        del mesh_in_ref
        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        local_idx = jnp.arange(_SPME_BLOCK_N, dtype=jnp.int32)
        offs = pid * _SPME_BLOCK_N + local_idx

        pos_base = (b_id if b_pos else 0) * n_stride
        q_base = (b_id if b_q else 0) * n_stride
        m_base = (b_id if b_m else 0) * n_stride
        box_base = (b_id if eff_b_box else 0) * box_stride
        mesh_base = b_id * mesh_stride

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        in_bounds = offs < n_act
        is_real = (_pl_load(mask_ref, (m_base + offs,), mask=in_bounds, other=0) > 0) & in_bounds
        qi = _pl_load(charges_ref, (q_base + offs,), mask=is_real, other=zero)
        active_q = is_real & (jnp.abs(qi) > zero)

        def _do_spread(_):
            px = _pl_load(px_ref, (pos_base + offs,), mask=active_q, other=zero)
            py = _pl_load(py_ref, (pos_base + offs,), mask=active_q, other=zero)
            pz = _pl_load(pz_ref, (pos_base + offs,), mask=active_q, other=zero)

            kx = jnp.asarray(Kx, dtype=dtype)
            ky = jnp.asarray(Ky, dtype=dtype)
            kz = jnp.asarray(Kz, dtype=dtype)

            if is_triclinic:
                eps_b = jnp.asarray(1e-6, dtype=dtype)
                ax = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                bx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 3, dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.full((1,), 4, dtype=jnp.int32),))[0]
                cx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 6, dtype=jnp.int32),))[0]
                cy_t = _pl_load(box_ref, (box_base + jnp.full((1,), 7, dtype=jnp.int32),))[0]
                cz = _pl_load(box_ref, (box_base + jnp.full((1,), 8, dtype=jnp.int32),))[0]
                b00 = one / jnp.maximum(ax, eps_b)
                b11 = one / jnp.maximum(by, eps_b)
                b22 = one / jnp.maximum(cz, eps_b)
                b10 = (zero - bx_t) * b00 * b11
                b21 = (zero - cy_t) * b11 * b22
                b20 = (bx_t * cy_t - by * cx_t) * (b00 * b11 * b22)
                sx_raw = px * b00 + py * b10 + pz * b20
                sy_raw = py * b11 + pz * b21
                sz_raw = pz * b22
                frac_x = (sx_raw - jnp.floor(sx_raw)) * kx
                frac_y = (sy_raw - jnp.floor(sy_raw)) * ky
                frac_z = (sz_raw - jnp.floor(sz_raw)) * kz
            else:
                bx = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.ones((1,), dtype=jnp.int32),))[0]
                bz = _pl_load(box_ref, (box_base + jnp.full((1,), 2, dtype=jnp.int32),))[0]
                frac_x = px * (kx / bx)
                frac_y = py * (ky / by)
                frac_z = pz * (kz / bz)

            gx = jnp.floor(frac_x)
            gy = jnp.floor(frac_y)
            gz = jnp.floor(frac_z)
            wx = _bspline5_vec(frac_x - gx)
            wy = _bspline5_vec(frac_y - gy)
            wz = _bspline5_vec(frac_z - gz)

            gxi = gx.astype(jnp.int32)
            gyi = gy.astype(jnp.int32)
            gzi = gz.astype(jnp.int32)
            ky_kz = Ky * Kz

            def _scatter_fallback(_):
                oy, oz, inside = _yz_offsets5()
                iy_32 = _wrap_grid_idx(gyi[:, None] + oy - 1, Ky)
                iz_32 = _wrap_grid_idx(gzi[:, None] + oz - 1, Kz)
                iyz_32 = mesh_base + iy_32 * jnp.int32(Kz) + iz_32

                active_yz = active_q[:, None] & inside
                q_wyz = jnp.where(
                    active_yz,
                    qi[:, None] * (_select_stencil5(wy, oy) * _select_stencil5(wz, oz)),
                    zero,
                )
                mask_32 = active_yz.reshape(_SPME_BLOCK_N * _SPME5_YZ)

                def _ox_step(ox_i, _):
                    ix_plane = _wrap_grid_idx(gxi + (ox_i - jnp.int32(1)), Kx)[:, None] * jnp.int32(
                        ky_kz
                    )
                    flat_idx = (ix_plane + iyz_32).reshape(_SPME_BLOCK_N * _SPME5_YZ)
                    wx_i = _select_plane5(wx, ox_i)
                    w_32 = (wx_i[:, None] * q_wyz).astype(dtype).reshape(_SPME_BLOCK_N * _SPME5_YZ)
                    if interpret:
                        def _serial_atomic(k, _, idx_vec=flat_idx, w_vec=w_32, m_vec=mask_32):
                            def _add(_a):
                                plt.atomic_add(mesh_out_ref, (idx_vec[k],), w_vec[k])

                            jax.lax.cond(m_vec[k], _add, lambda _a: None, None)

                        jax.lax.fori_loop(0, _SPME_BLOCK_N * _SPME5_YZ, _serial_atomic, None)
                    else:
                        plt.atomic_add(mesh_out_ref, (flat_idx,), w_32, mask=mask_32)

                jax.lax.fori_loop(0, 5, _ox_step, None)

            if use_brick:
                # All 16 atoms' 5x5x5 stencils fit an 8x8x8 sub-brick when the span of their
                # base cells is <= 3 per axis (8 - order).
                first_lane = jnp.min(
                    jnp.where(active_q, local_idx, jnp.int32(_SPME_BLOCK_N))
                ).astype(jnp.int32)
                is_first = local_idx == first_lane

                def _rel(gi, K):
                    g0 = jnp.sum(jnp.where(is_first, gi, jnp.int32(0)), dtype=jnp.int32).astype(
                        jnp.int32
                    )
                    rel = jnp.where(
                        active_q,
                        _wrap_grid_idx(gi - g0 + jnp.int32(K // 2), K) - jnp.int32(K // 2),
                        jnp.int32(0),
                    ).astype(jnp.int32)
                    return g0, rel

                g0_x, rel_x = _rel(gxi, Kx)
                g0_y, rel_y = _rel(gyi, Ky)
                g0_z, rel_z = _rel(gzi, Kz)
                min_rx = jnp.min(rel_x).astype(jnp.int32)
                min_ry = jnp.min(rel_y).astype(jnp.int32)
                min_rz = jnp.min(rel_z).astype(jnp.int32)
                fits_brick = (
                    ((jnp.max(rel_x).astype(jnp.int32) - min_rx) <= 3)
                    & ((jnp.max(rel_y).astype(jnp.int32) - min_ry) <= 3)
                    & ((jnp.max(rel_z).astype(jnp.int32) - min_rz) <= 3)
                )

                def _brick_spread(_):
                    dx = (rel_x - min_rx).astype(jnp.int32)
                    dy = (rel_y - min_ry).astype(jnp.int32)
                    dz = (rel_z - min_rz).astype(jnp.int32)
                    u8 = jnp.arange(8, dtype=jnp.int32)[None, :]

                    wy_8 = jnp.where(
                        active_q[:, None], _select_stencil5(wy, u8 - dy[:, None]), zero
                    )
                    wz_8 = jnp.where(
                        active_q[:, None], _select_stencil5(wz, u8 - dz[:, None]), zero
                    )

                    u8_1d = jnp.arange(8, dtype=jnp.int32)
                    iy_8 = _wrap_grid_idx(g0_y + min_ry - jnp.int32(1) + u8_1d, Ky)
                    iz_8 = _wrap_grid_idx(g0_z + min_rz - jnp.int32(1) + u8_1d, Kz)
                    iyz_64 = (
                        mesh_base + (iy_8[:, None] * jnp.int32(Kz) + iz_8[None, :]).reshape(64)
                    ).astype(jnp.int32)

                    def _ux_step(ux_i, _):
                        off_x = (ux_i - dx).astype(jnp.int32)
                        wx_u = jnp.where(off_x == 4, wx[4], zero)
                        wx_u = jnp.where(off_x == 3, wx[3], wx_u)
                        wx_u = jnp.where(off_x == 2, wx[2], wx_u)
                        wx_u = jnp.where(off_x == 1, wx[1], wx_u)
                        wx_u = jnp.where(off_x == 0, wx[0], wx_u)
                        q_wx_u = jnp.where(active_q, qi * wx_u, zero)
                        q_wxy_8 = q_wx_u[:, None] * wy_8
                        brick_plane = jnp.sum(
                            (q_wxy_8[:, :, None] * wz_8[:, None, :]).reshape(_SPME_BLOCK_N, 64),
                            axis=0,
                        ).astype(dtype)
                        ix_u = _wrap_grid_idx(g0_x + min_rx - jnp.int32(1) + ux_i, Kx)
                        flat_idx_64 = (ix_u * jnp.int32(ky_kz) + iyz_64).astype(jnp.int32)
                        nz_mask = jnp.abs(brick_plane) > zero
                        if interpret:
                            def _serial_b(k, _, idx_v=flat_idx_64, p_v=brick_plane, m_v=nz_mask):
                                def _add(_a):
                                    plt.atomic_add(mesh_out_ref, (idx_v[k],), p_v[k])

                                jax.lax.cond(m_v[k], _add, lambda _a: None, None)

                            jax.lax.fori_loop(0, 64, _serial_b, None)
                        else:
                            plt.atomic_add(mesh_out_ref, (flat_idx_64,), brick_plane, mask=nz_mask)

                    jax.lax.fori_loop(0, 8, _ux_step, None)

                jax.lax.cond(fits_brick, _brick_spread, _scatter_fallback, None)
            else:
                _scatter_fallback(None)

        jax.lax.cond(
            jnp.max(active_q.astype(jnp.int32)) > 0,
            _do_spread,
            lambda _: None,
            None,
        )

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    mesh_flat = pl.pallas_call(
        _spread5_kernel,
        out_shape=jax.ShapeDtypeStruct((B * mesh_stride,), dtype),
        in_specs=[any_spec] * 7,
        out_specs=any_spec,
        grid=(B, n_blocks),
        interpret=interpret,
        compiler_params=_pme_compiler_params(B * n_blocks) if not interpret else None,
        input_output_aliases={6: 0},
        name="pme_charge_spread_5pt",
    )(pos_x, pos_y, pos_z, q_flat, mask_flat, box_flat, mesh0_flat)
    return mesh_flat.reshape((B, Kx, Ky, Kz))


def _stencil5_pure_jax(
    pos_1: jax.Array,
    box_1: jax.Array,
    dims: tuple[int, int, int],
    is_triclinic: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array]:
    """Order-5 grid indices ``(N, 125)``, fractional offsets, box inverse (or None) and box."""
    dtype = pos_1.dtype
    K_arr = jnp.array(dims, dtype=dtype)
    box_arr = jnp.asarray(box_1, dtype=dtype)
    b_inv = None
    if is_triclinic or (box_arr.ndim == 2 and box_arr.shape == (3, 3)) or box_arr.shape[-1] == 9:
        b_inv = invert_box_lower_triangular(_extract_single_triclinic_box_mat(box_arr, dtype))
        s = jnp.matmul(pos_1, b_inv, precision=jax.lax.Precision.HIGHEST)
    else:
        s = pos_1 / box_arr[:3]
    frac = (s - jnp.floor(s)) * K_arr
    grid_idx = jnp.floor(frac).astype(jnp.int32)
    u = frac - grid_idx.astype(dtype)
    return grid_idx, u, K_arr, b_inv, box_arr


def _offsets5_3d() -> tuple[jax.Array, jax.Array, jax.Array]:
    s_idx = jnp.arange(125, dtype=jnp.int32)
    return (s_idx // 25)[None, :], ((s_idx // 5) % 5)[None, :], (s_idx % 5)[None, :]


def _spread_5pt_pure_jax_one(
    pos_1: jax.Array,
    q_1: jax.Array,
    mask_1: jax.Array,
    box_1: jax.Array,
    dims: tuple[int, int, int],
    is_triclinic: bool,
) -> jax.Array:
    dtype = pos_1.dtype
    grid_idx, u, _, _, _ = _stencil5_pure_jax(pos_1, box_1, dims, is_triclinic)
    wx, wy, wz = (_bspline5_vec(u[:, a]) for a in range(3))
    ox, oy, oz = _offsets5_3d()
    ix = (grid_idx[:, None, 0] + ox - 1) % dims[0]
    iy = (grid_idx[:, None, 1] + oy - 1) % dims[1]
    iz = (grid_idx[:, None, 2] + oz - 1) % dims[2]
    w = (_select_stencil5(wx, ox) * _select_stencil5(wy, oy) * _select_stencil5(wz, oz)) * (
        q_1 * (mask_1 > 0).astype(q_1.dtype)
    ).astype(dtype)[:, None]
    return jnp.zeros(dims, dtype=dtype).at[ix, iy, iz].add(w)


def _gather_5pt_pure_jax_one(
    pos_1: jax.Array,
    q_1: jax.Array,
    mask_1: jax.Array,
    box_1: jax.Array,
    theta_1: jax.Array,
    dims: tuple[int, int, int],
    is_triclinic: bool,
    compute_dq: bool,
    force_scale: float,
    pot_scale: float,
) -> tuple[jax.Array, jax.Array]:
    dtype = pos_1.dtype
    grid_idx, u, K_arr, b_inv, box_arr = _stencil5_pure_jax(pos_1, box_1, dims, is_triclinic)
    wx, wy, wz = (_bspline5_vec(u[:, a]) for a in range(3))
    dwx, dwy, dwz = (_bspline5_deriv_vec(u[:, a]) for a in range(3))
    ox, oy, oz = _offsets5_3d()
    ix = (grid_idx[:, None, 0] + ox - 1) % dims[0]
    iy = (grid_idx[:, None, 1] + oy - 1) % dims[1]
    iz = (grid_idx[:, None, 2] + oz - 1) % dims[2]
    t_val = theta_1[ix, iy, iz]
    wx_s, wy_s, wz_s = (
        _select_stencil5(wx, ox), _select_stencil5(wy, oy), _select_stencil5(wz, oz)
    )  # fmt: skip
    pot = (
        jnp.where(
            mask_1 > 0,
            jnp.sum(wx_s * wy_s * wz_s * t_val, axis=1) * jnp.asarray(pot_scale, dtype=dtype),
            0.0,
        ).astype(dtype)
        if compute_dq
        else jnp.zeros_like(q_1, dtype=dtype)
    )
    q_masked = (q_1 * (mask_1 > 0).astype(q_1.dtype)).astype(dtype) * jnp.asarray(
        force_scale, dtype=dtype
    )
    du_x = jnp.sum(_select_stencil5(dwx, ox) * wy_s * wz_s * t_val, axis=1)
    du_y = jnp.sum(wx_s * _select_stencil5(dwy, oy) * wz_s * t_val, axis=1)
    du_z = jnp.sum(wx_s * wy_s * _select_stencil5(dwz, oz) * t_val, axis=1)
    if b_inv is not None:
        gs = jnp.stack([du_x * K_arr[0], du_y * K_arr[1], du_z * K_arr[2]], axis=-1)
        f_vec = q_masked[:, None] * jnp.matmul(gs, b_inv.T, precision=jax.lax.Precision.HIGHEST)
        return f_vec.astype(dtype), pot
    scale = K_arr / box_arr[:3]
    fx = q_masked * scale[0] * du_x
    fy = q_masked * scale[1] * du_y
    fz = q_masked * scale[2] * du_z
    return jnp.stack([fx, fy, fz], axis=-1).astype(dtype), pot


def _pure_spread_for(order: int):
    """Pure-JAX single-system spread for ``order``; unknown orders raise."""
    if order == 3:
        return _spread_3pt_pure_jax_one
    if order == 4:
        return _spread_pure_jax_one
    if order == 5:
        return _spread_5pt_pure_jax_one
    raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")


def _pure_gather_for(order: int):
    """Pure-JAX single-system gather for ``order``; unknown orders raise."""
    if order == 3:
        return _gather_3pt_pure_jax_one
    if order == 4:
        return _gather_pure_jax_one
    if order == 5:
        return _gather_5pt_pure_jax_one
    raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")


def _spread_pure_jax_one(
    pos_1: jax.Array,
    q_1: jax.Array,
    mask_1: jax.Array,
    box_1: jax.Array,
    dims: tuple[int, int, int],
    is_triclinic: bool,
) -> jax.Array:
    dtype = pos_1.dtype
    K_arr = jnp.array(dims, dtype=dtype)
    box_arr = jnp.asarray(box_1, dtype=dtype)
    if is_triclinic or (box_arr.ndim == 2 and box_arr.shape == (3, 3)) or box_arr.shape[-1] == 9:
        h_mat = _extract_single_triclinic_box_mat(box_arr, dtype)
        b_inv = invert_box_lower_triangular(h_mat)
        s = jnp.matmul(pos_1, b_inv, precision=jax.lax.Precision.HIGHEST)
        frac = (s - jnp.floor(s)) * K_arr
    else:
        b_vec = box_arr[:3]
        s = pos_1 / b_vec
        frac = (s - jnp.floor(s)) * K_arr
    grid_idx = jnp.floor(frac).astype(jnp.int32)
    u = frac - grid_idx.astype(dtype)
    wx = _bspline4_vec(u[:, 0])
    wy = _bspline4_vec(u[:, 1])
    wz = _bspline4_vec(u[:, 2])
    s_idx = jnp.arange(64, dtype=jnp.int32)
    ox = (s_idx // 16)[None, :]
    oy = ((s_idx // 4) % 4)[None, :]
    oz = (s_idx % 4)[None, :]
    ix = (grid_idx[:, None, 0] + ox - 1) % dims[0]
    iy = (grid_idx[:, None, 1] + oy - 1) % dims[1]
    iz = (grid_idx[:, None, 2] + oz - 1) % dims[2]
    w = (_select_stencil(wx, ox) * _select_stencil(wy, oy) * _select_stencil(wz, oz)) * (
        q_1 * (mask_1 > 0).astype(q_1.dtype)
    ).astype(dtype)[:, None]
    return jnp.zeros(dims, dtype=dtype).at[ix, iy, iz].add(w)


def _gather_pure_jax_one(
    pos_1: jax.Array,
    q_1: jax.Array,
    mask_1: jax.Array,
    box_1: jax.Array,
    theta_1: jax.Array,
    dims: tuple[int, int, int],
    is_triclinic: bool,
    compute_dq: bool,
    force_scale: float,
    pot_scale: float,
) -> tuple[jax.Array, jax.Array]:
    dtype = pos_1.dtype
    K_arr = jnp.array(dims, dtype=dtype)
    box_arr = jnp.asarray(box_1, dtype=dtype)
    use_tri = is_triclinic or (box_arr.ndim == 2 and box_arr.shape == (3, 3)) or box_arr.shape[-1] == 9
    if use_tri:
        h_mat = _extract_single_triclinic_box_mat(box_arr, dtype)
        b_inv = invert_box_lower_triangular(h_mat)
        s = jnp.matmul(pos_1, b_inv, precision=jax.lax.Precision.HIGHEST)
        frac = (s - jnp.floor(s)) * K_arr
    else:
        b_inv = None
        b_vec = box_arr[:3]
        s = pos_1 / b_vec
        frac = (s - jnp.floor(s)) * K_arr
    grid_idx = jnp.floor(frac).astype(jnp.int32)
    u = frac - grid_idx.astype(dtype)
    wx = _bspline4_vec(u[:, 0])
    wy = _bspline4_vec(u[:, 1])
    wz = _bspline4_vec(u[:, 2])
    dwx = _bspline4_deriv_vec(u[:, 0])
    dwy = _bspline4_deriv_vec(u[:, 1])
    dwz = _bspline4_deriv_vec(u[:, 2])
    s_idx = jnp.arange(64, dtype=jnp.int32)
    ox = (s_idx // 16)[None, :]
    oy = ((s_idx // 4) % 4)[None, :]
    oz = (s_idx % 4)[None, :]
    ix = (grid_idx[:, None, 0] + ox - 1) % dims[0]
    iy = (grid_idx[:, None, 1] + oy - 1) % dims[1]
    iz = (grid_idx[:, None, 2] + oz - 1) % dims[2]
    t_val = theta_1[ix, iy, iz]
    wx_s = _select_stencil(wx, ox)
    wy_s = _select_stencil(wy, oy)
    wz_s = _select_stencil(wz, oz)
    dwx_s = _select_stencil(dwx, ox)
    dwy_s = _select_stencil(dwy, oy)
    dwz_s = _select_stencil(dwz, oz)
    pot = (
        jnp.where(
            mask_1 > 0,
            jnp.sum(wx_s * wy_s * wz_s * t_val, axis=1) * jnp.asarray(pot_scale, dtype=dtype),
            0.0,
        ).astype(dtype)
        if compute_dq
        else jnp.zeros_like(q_1, dtype=dtype)
    )
    q_masked = (q_1 * (mask_1 > 0).astype(q_1.dtype)).astype(dtype) * jnp.asarray(force_scale, dtype=dtype)
    du_x = jnp.sum(dwx_s * wy_s * wz_s * t_val, axis=1)
    du_y = jnp.sum(wx_s * dwy_s * wz_s * t_val, axis=1)
    du_z = jnp.sum(wx_s * wy_s * dwz_s * t_val, axis=1)
    if use_tri and b_inv is not None:
        gs = jnp.stack([du_x * K_arr[0], du_y * K_arr[1], du_z * K_arr[2]], axis=-1)
        f_vec = q_masked[:, None] * jnp.matmul(gs, b_inv.T, precision=jax.lax.Precision.HIGHEST)
        return f_vec.astype(dtype), pot
    scale = K_arr / box_arr[:3]
    fx = q_masked * scale[0] * du_x
    fy = q_masked * scale[1] * du_y
    fz = q_masked * scale[2] * du_z
    return jnp.stack([fx, fy, fz], axis=-1).astype(dtype), pot


def _spread_3pt_pure_jax_one(
    pos_1: jax.Array,
    q_1: jax.Array,
    mask_1: jax.Array,
    box_1: jax.Array,
    dims: tuple[int, int, int],
    is_triclinic: bool,
) -> jax.Array:
    """Pure-JAX fallback for 27-point C2OSpline<3> charge spread."""
    dtype = pos_1.dtype
    K_arr = jnp.array(dims, dtype=dtype)
    box_arr = jnp.asarray(box_1, dtype=dtype)
    if is_triclinic or (box_arr.ndim == 2 and box_arr.shape == (3, 3)) or box_arr.shape[-1] == 9:
        h_mat = _extract_single_triclinic_box_mat(box_arr, dtype)
        b_inv = invert_box_lower_triangular(h_mat)
        s = jnp.matmul(pos_1, b_inv, precision=jax.lax.Precision.HIGHEST)
        frac = (s - jnp.floor(s)) * K_arr
    else:
        b_vec = box_arr[:3]
        s = pos_1 / b_vec
        frac = (s - jnp.floor(s)) * K_arr
    half = jnp.asarray(0.5, dtype=dtype)
    grid_idx = jnp.floor(frac + half).astype(jnp.int32)
    u = frac - grid_idx.astype(dtype) + half
    wx = _c2ospline3_vec(u[:, 0])
    wy = _c2ospline3_vec(u[:, 1])
    wz = _c2ospline3_vec(u[:, 2])
    s_idx = jnp.arange(27, dtype=jnp.int32)
    ox = (s_idx // 9)[None, :]
    oy = ((s_idx // 3) % 3)[None, :]
    oz = (s_idx % 3)[None, :]
    ix = (grid_idx[:, None, 0] + ox - 1) % dims[0]
    iy = (grid_idx[:, None, 1] + oy - 1) % dims[1]
    iz = (grid_idx[:, None, 2] + oz - 1) % dims[2]
    w = (_select_stencil3(wx, ox) * _select_stencil3(wy, oy) * _select_stencil3(wz, oz)) * (
        q_1 * (mask_1 > 0).astype(q_1.dtype)
    ).astype(dtype)[:, None]
    return jnp.zeros(dims, dtype=dtype).at[ix, iy, iz].add(w)


def _gather_3pt_pure_jax_one(
    pos_1: jax.Array,
    q_1: jax.Array,
    mask_1: jax.Array,
    box_1: jax.Array,
    theta_1: jax.Array,
    dims: tuple[int, int, int],
    is_triclinic: bool,
    compute_dq: bool,
    force_scale: float,
    pot_scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX fallback for 27-point C2OSpline<3> force/potential gather."""
    dtype = pos_1.dtype
    K_arr = jnp.array(dims, dtype=dtype)
    box_arr = jnp.asarray(box_1, dtype=dtype)
    use_tri = is_triclinic or (box_arr.ndim == 2 and box_arr.shape == (3, 3)) or box_arr.shape[-1] == 9
    if use_tri:
        h_mat = _extract_single_triclinic_box_mat(box_arr, dtype)
        b_inv = invert_box_lower_triangular(h_mat)
        s = jnp.matmul(pos_1, b_inv, precision=jax.lax.Precision.HIGHEST)
        frac = (s - jnp.floor(s)) * K_arr
    else:
        b_inv = None
        b_vec = box_arr[:3]
        s = pos_1 / b_vec
        frac = (s - jnp.floor(s)) * K_arr
    half = jnp.asarray(0.5, dtype=dtype)
    grid_idx = jnp.floor(frac + half).astype(jnp.int32)
    u = frac - grid_idx.astype(dtype) + half
    wx = _c2ospline3_vec(u[:, 0])
    wy = _c2ospline3_vec(u[:, 1])
    wz = _c2ospline3_vec(u[:, 2])
    dwx = _c2ospline3_deriv_vec(u[:, 0])
    dwy = _c2ospline3_deriv_vec(u[:, 1])
    dwz = _c2ospline3_deriv_vec(u[:, 2])
    s_idx = jnp.arange(27, dtype=jnp.int32)
    ox = (s_idx // 9)[None, :]
    oy = ((s_idx // 3) % 3)[None, :]
    oz = (s_idx % 3)[None, :]
    ix = (grid_idx[:, None, 0] + ox - 1) % dims[0]
    iy = (grid_idx[:, None, 1] + oy - 1) % dims[1]
    iz = (grid_idx[:, None, 2] + oz - 1) % dims[2]
    t_val = theta_1[ix, iy, iz]
    wx_s = _select_stencil3(wx, ox)
    wy_s = _select_stencil3(wy, oy)
    wz_s = _select_stencil3(wz, oz)
    dwx_s = _select_stencil3(dwx, ox)
    dwy_s = _select_stencil3(dwy, oy)
    dwz_s = _select_stencil3(dwz, oz)
    pot = (
        jnp.where(
            mask_1 > 0,
            jnp.sum(wx_s * wy_s * wz_s * t_val, axis=1) * jnp.asarray(pot_scale, dtype=dtype),
            0.0,
        ).astype(dtype)
        if compute_dq
        else jnp.zeros_like(q_1, dtype=dtype)
    )
    q_masked = (q_1 * (mask_1 > 0).astype(q_1.dtype)).astype(dtype) * jnp.asarray(force_scale, dtype=dtype)
    du_x = jnp.sum(dwx_s * wy_s * wz_s * t_val, axis=1)
    du_y = jnp.sum(wx_s * dwy_s * wz_s * t_val, axis=1)
    du_z = jnp.sum(wx_s * wy_s * dwz_s * t_val, axis=1)
    if use_tri and b_inv is not None:
        gs = jnp.stack([du_x * K_arr[0], du_y * K_arr[1], du_z * K_arr[2]], axis=-1)
        f_vec = q_masked[:, None] * jnp.matmul(gs, b_inv.T, precision=jax.lax.Precision.HIGHEST)
        return f_vec.astype(dtype), pot
    scale = K_arr / box_arr[:3]
    fx = q_masked * scale[0] * du_x
    fy = q_masked * scale[1] * du_y
    fz = q_masked * scale[2] * du_z
    return jnp.stack([fx, fy, fz], axis=-1).astype(dtype), pot


def _spread_charges_pallas_batch(
    B: int,
    in_batched: tuple[bool, bool, bool, bool],
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box_size: jax.Array,
    grid_dims: tuple[int, int, int],
    interpret: bool,
    n_active_atoms: int | None = None,
    *,
    is_triclinic: bool = False,
    order: int = 4,
) -> jax.Array:
    eff_tri = _infer_is_triclinic_pme(box_size, B, is_triclinic)
    interpret = bool(interpret) or in_export_context()
    b_pos, b_q, b_m, b_box = in_batched
    n_atoms = int(positions.shape[1] if b_pos else positions.shape[0])
    n_act = _resolve_pme_active_atoms(n_active_atoms, n_atoms, atom_mask)
    n_blocks = max(1, (n_act + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)
    n_pad = n_blocks * _SPME_BLOCK_N
    pad = n_pad - n_act

    orig_dtype = positions.dtype
    dtype = orig_dtype if (interpret and orig_dtype == jnp.float64) else jnp.float32
    pos_in = positions.astype(dtype)
    q_in = charges.astype(dtype)
    mask_in = jnp.asarray(atom_mask, dtype=jnp.int32)
    box_in = _normalize_pme_box_batch(box_size, b_box, B, dtype, is_triclinic=eff_tri)

    if not b_pos:
        pos_in = pos_in[None, ...]
    if not b_q:
        q_in = q_in[None, ...]
    if not b_m:
        mask_in = mask_in[None, ...]

    # MK-62: On GPU (interpret=False), pass unpadded (B, n_atoms) buffers directly using
    # masked pointer loads so zero global-memory slice/pad kernels execute per step.
    if interpret:
        if n_act < n_atoms:
            pos_in = pos_in[:, :n_act, :]
            q_in = q_in[:, :n_act]
            mask_in = mask_in[:, :n_act]
        if pad > 0:
            pos_in = jnp.pad(pos_in, ((0, 0), (0, pad), (0, 0)), constant_values=0.0)
            q_in = jnp.pad(q_in, ((0, 0), (0, pad)), constant_values=0.0)
            mask_in = jnp.pad(mask_in, ((0, 0), (0, pad)), constant_values=0)
        n_stride = n_pad
    else:
        n_stride = n_atoms

    pos_x = jnp.asarray(pos_in[:, :, 0], dtype=dtype).reshape(-1)
    pos_y = jnp.asarray(pos_in[:, :, 1], dtype=dtype).reshape(-1)
    pos_z = jnp.asarray(pos_in[:, :, 2], dtype=dtype).reshape(-1)
    q_flat = q_in.reshape(-1)
    mask_flat = mask_in.reshape(-1)
    box_flat = box_in.reshape(-1)

    mesh_f32 = _spread_charges_pallas_soa(
        B,
        in_batched,
        pos_x,
        pos_y,
        pos_z,
        q_flat,
        mask_flat,
        box_flat,
        grid_dims,
        n_stride,
        n_act,
        interpret,
        is_triclinic=eff_tri,
        order=order,
    )
    return mesh_f32.astype(orig_dtype)


def _spread_charges_pallas_single(
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box_size: jax.Array,
    grid_dims: tuple[int, int, int],
    interpret: bool,
    n_active_atoms: int | None = None,
    *,
    is_triclinic: bool = False,
    order: int = 4,
) -> jax.Array:
    extra_kw: dict[str, int | bool] = {"is_triclinic": bool(is_triclinic), "order": int(order)}
    if n_active_atoms is not None:
        extra_kw["n_active_atoms"] = n_active_atoms
    out = _spread_charges_pallas_batch(
        1,
        (False, False, False, False),
        positions,
        charges,
        atom_mask,
        box_size,
        grid_dims,
        interpret,
        **extra_kw,  # type: ignore[arg-type]
    )
    return out[0]


def spread_charges_pallas(
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box_size: jax.Array,
    grid_dims: tuple[int, int, int],
    order: int = 4,
    *,
    atom_perm: jax.Array | None = None,
    interpret: bool | None = None,
    n_active_atoms: int | None = None,
    is_triclinic: bool = False,
) -> jax.Array:
    """Spread charges onto the PME mesh (order-4/5 ``B-spline`` or order-3 ``C2OSpline<3>``)."""
    if order not in (3, 4, 5):
        raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")
    grid_tuple = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    B_top = int(positions.shape[0]) if positions.ndim == 3 else 1
    eff_tri = _infer_is_triclinic_pme(box_size, B_top, is_triclinic)

    if in_export_context():
        spread_one = _pure_spread_for(order)
        if positions.ndim == 3:
            b_q_e = charges.ndim == 2
            b_m_e = atom_mask.ndim == 2
            box_norm_e = _normalize_pme_box_batch(
                box_size, jnp.asarray(box_size).ndim >= 2, B_top, positions.dtype, is_triclinic=eff_tri
            )
            b_bx_e = int(box_norm_e.shape[0]) == B_top
            return jax.vmap(
                lambda b: spread_one(
                    positions[b],
                    charges[b] if b_q_e else charges,
                    atom_mask[b] if b_m_e else atom_mask,
                    box_norm_e[b] if b_bx_e else box_norm_e[0],
                    grid_tuple,
                    eff_tri,
                )
            )(jnp.arange(B_top))
        return spread_one(positions, charges, atom_mask, box_size, grid_tuple, eff_tri)

    extra_kw: dict[str, int | bool] = {"is_triclinic": eff_tri, "order": int(order)}
    if n_active_atoms is not None:
        extra_kw["n_active_atoms"] = n_active_atoms
    if atom_perm is None and os.environ.get("PROLIX_PME_SPATIAL_SORT", "").strip() == "1":
        atom_perm, _ = compute_pme_spatial_perm(
            positions, box_size, grid_tuple, atom_mask=atom_mask, is_triclinic=eff_tri
        )
    if atom_perm is not None:
        perm = jnp.asarray(atom_perm, dtype=jnp.int32)
        if positions.ndim == 3:
            positions = positions[:, perm, :]
            if charges.ndim == 2:
                charges = charges[:, perm]
            else:
                charges = charges[perm]
            if atom_mask.ndim == 2:
                atom_mask = atom_mask[:, perm]
            else:
                atom_mask = atom_mask[perm]
        else:
            positions = positions[perm]
            charges = charges[perm]
            atom_mask = atom_mask[perm]

    interp = (not _triton_gpu_available()) if interpret is None else bool(interpret)

    @jax.custom_batching.custom_vmap
    def _vmappable(pos, q, mask, box):
        return _spread_charges_pallas_single(
            pos,
            q,
            mask,
            box,
            grid_tuple,
            interp,
            n_active_atoms=n_active_atoms,
            is_triclinic=eff_tri,
            order=order,
        )

    @_vmappable.def_vmap
    def _vmap_rule(axis_size, in_batched, pos, q, mask, box):
        v_tri = _infer_is_triclinic_pme(box, int(axis_size), is_triclinic)
        v_kw: dict[str, int | bool] = {"is_triclinic": v_tri, "order": int(order)}
        if n_active_atoms is not None:
            v_kw["n_active_atoms"] = n_active_atoms
        out = _spread_charges_pallas_batch(
            int(axis_size),
            (bool(in_batched[0]), bool(in_batched[1]), bool(in_batched[2]), bool(in_batched[3])),
            pos,
            q,
            mask,
            box,
            grid_tuple,
            interp,
            **v_kw,  # type: ignore[arg-type]
        )
        return out, True

    if positions.ndim == 3:
        B = positions.shape[0]
        b_q = charges.ndim == 2
        b_m = atom_mask.ndim == 2
        b_box = jnp.asarray(box_size).ndim >= 2
        return _spread_charges_pallas_batch(
            int(B),
            (True, b_q, b_m, b_box),
            positions,
            charges,
            atom_mask,
            box_size,
            grid_tuple,
            interp,
            **extra_kw,  # type: ignore[arg-type]
        )

    return _vmappable(positions, charges, atom_mask, box_size)


def _gather_pallas_soa(  # noqa: PLR0913
    B: int,
    in_batched: tuple[bool, bool, bool, bool, bool],
    pos_x: jax.Array,
    pos_y: jax.Array,
    pos_z: jax.Array,
    q_flat: jax.Array,
    mask_flat: jax.Array,
    box_flat: jax.Array,
    theta_flat: jax.Array,
    grid_dims: tuple[int, int, int],
    n_stride: int,
    n_act: int,
    n_blocks_out: int,
    interpret: bool = False,
    *,
    compute_dq: bool = False,
    force_scale: float = 1.0,
    pot_scale: float = 1.0,
    force_accum: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    is_triclinic: bool = False,
    order: int = 4,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Zero-glue SoA Pallas SPME force/potential gather with optional in-place force accumulation."""
    if order == 3:
        return _gather_3pt_pallas_soa(
            B,
            in_batched,
            pos_x,
            pos_y,
            pos_z,
            q_flat,
            mask_flat,
            box_flat,
            theta_flat,
            grid_dims,
            n_stride,
            n_act,
            n_blocks_out,
            interpret,
            compute_dq=compute_dq,
            force_scale=force_scale,
            pot_scale=pot_scale,
            force_accum=force_accum,
            is_triclinic=is_triclinic,
        )
    if order == 5:
        return _gather_5pt_pallas_soa(
            B,
            in_batched,
            pos_x,
            pos_y,
            pos_z,
            q_flat,
            mask_flat,
            box_flat,
            theta_flat,
            grid_dims,
            n_stride,
            n_act,
            n_blocks_out,
            interpret,
            compute_dq=compute_dq,
            force_scale=force_scale,
            pot_scale=pot_scale,
            force_accum=force_accum,
            is_triclinic=is_triclinic,
        )
    if order != 4:
        raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")
    interpret = bool(interpret) or in_export_context()
    b_pos, b_q, b_m, b_box, b_mesh = in_batched
    box_stride = 9 if is_triclinic else 3
    eff_b_box = bool(b_box) and int(box_flat.size) >= B * box_stride
    Kx, Ky, Kz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    mesh_stride = Kx * Ky * Kz
    dtype = pos_x.dtype
    has_accum = force_accum is not None
    del n_blocks_out
    eff_n_blocks_out = max(1, (n_stride + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)

    def _gather_kernel(*refs):
        px_ref, py_ref, pz_ref, charges_ref, mask_ref, box_ref, theta_flat_ref = refs[:7]
        if has_accum:
            fx_in_ref, fy_in_ref, fz_in_ref = refs[7:10]
            out_refs = refs[10:]
        else:
            fx_in_ref = fy_in_ref = fz_in_ref = None
            out_refs = refs[7:]
        fx_out_ref, fy_out_ref, fz_out_ref = out_refs[:3]
        dq_out_refs = out_refs[3:]

        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        offs = pid * _SPME_BLOCK_N + jnp.arange(_SPME_BLOCK_N, dtype=jnp.int32)

        pos_base = (b_id if b_pos else 0) * n_stride
        q_base = (b_id if b_q else 0) * n_stride
        m_base = (b_id if b_m else 0) * n_stride
        box_base = (b_id if eff_b_box else 0) * box_stride
        mesh_base = (b_id if b_mesh else 0) * mesh_stride
        out_base = b_id * n_stride

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        in_bounds_act = offs < n_act
        in_bounds_out = offs < n_stride
        is_real = (_pl_load(mask_ref, (m_base + offs,), mask=in_bounds_act, other=0) > 0) & in_bounds_act
        qi = _pl_load(charges_ref, (q_base + offs,), mask=is_real, other=zero)
        active_lane = is_real if compute_dq else (is_real & (jnp.abs(qi) > zero))
        zero_vec = (offs - offs).astype(dtype)

        def _do_gather(_):
            px = _pl_load(px_ref, (pos_base + offs,), mask=active_lane, other=zero)
            py = _pl_load(py_ref, (pos_base + offs,), mask=active_lane, other=zero)
            pz = _pl_load(pz_ref, (pos_base + offs,), mask=active_lane, other=zero)

            kx = jnp.asarray(Kx, dtype=dtype)
            ky = jnp.asarray(Ky, dtype=dtype)
            kz = jnp.asarray(Kz, dtype=dtype)

            if is_triclinic:
                eps_b = jnp.asarray(1e-6, dtype=dtype)
                ax = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                bx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 3, dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.full((1,), 4, dtype=jnp.int32),))[0]
                cx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 6, dtype=jnp.int32),))[0]
                cy_t = _pl_load(box_ref, (box_base + jnp.full((1,), 7, dtype=jnp.int32),))[0]
                cz = _pl_load(box_ref, (box_base + jnp.full((1,), 8, dtype=jnp.int32),))[0]
                b00 = one / jnp.maximum(ax, eps_b)
                b11 = one / jnp.maximum(by, eps_b)
                b22 = one / jnp.maximum(cz, eps_b)
                b10 = (zero - bx_t) * b00 * b11
                b21 = (zero - cy_t) * b11 * b22
                b20 = (bx_t * cy_t - by * cx_t) * (b00 * b11 * b22)
                sx_raw = px * b00 + py * b10 + pz * b20
                sy_raw = py * b11 + pz * b21
                sz_raw = pz * b22
                frac_x = (sx_raw - jnp.floor(sx_raw)) * kx
                frac_y = (sy_raw - jnp.floor(sy_raw)) * ky
                frac_z = (sz_raw - jnp.floor(sz_raw)) * kz
                sx = sy = sz = zero
            else:
                bx = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.ones((1,), dtype=jnp.int32),))[0]
                bz = _pl_load(box_ref, (box_base + jnp.full((1,), 2, dtype=jnp.int32),))[0]
                b00 = b11 = b22 = b10 = b21 = b20 = zero
                sx = kx / bx
                sy = ky / by
                sz = kz / bz
                frac_x = px * sx
                frac_y = py * sy
                frac_z = pz * sz
            gx = jnp.floor(frac_x)
            gy = jnp.floor(frac_y)
            gz = jnp.floor(frac_z)
            ux = frac_x - gx
            uy = frac_y - gy
            uz = frac_z - gz

            wx = _bspline4_vec(ux)
            wy = _bspline4_vec(uy)
            wz = _bspline4_vec(uz)
            dwx = _bspline4_deriv_vec(ux)
            dwy = _bspline4_deriv_vec(uy)
            dwz = _bspline4_deriv_vec(uz)

            gxi = gx.astype(jnp.int32)
            gyi = gy.astype(jnp.int32)
            gzi = gz.astype(jnp.int32)

            # MK-49 / MK-53: Separable (_SPME_BLOCK_N=16, 16) YZ-plane stencil streamed across 4 X-planes
            s_yz = jnp.arange(16, dtype=jnp.int32)
            oy = (s_yz >> 2)[None, :]
            oz = (s_yz & 3)[None, :]

            iy_16 = _wrap_grid_idx(gyi[:, None] + oy - 1, Ky)
            iz_16 = _wrap_grid_idx(gzi[:, None] + oz - 1, Kz)
            iyz_16 = mesh_base + iy_16 * Kz + iz_16

            # Precompute only wyz_16 outside the 4-plane X loop; compute dwyz_16 and
            # wdyz_16 sequentially on the fly inside the loop to reduce live (16, 16)
            # register arrays across the global theta load.
            wyz_16 = _select_stencil(wy, oy) * _select_stencil(wz, oz)

            mask_16 = jnp.broadcast_to(active_lane[:, None], (_SPME_BLOCK_N, 16)).reshape(
                _SPME_BLOCK_N * 16
            )
            ky_kz = Ky * Kz

            def _x_plane_step(ox_i, carry):
                acc_dx_c, acc_dy_c, acc_dz_c, acc_dq_c = carry
                ix_plane = _wrap_grid_idx(gxi + (ox_i - jnp.int32(1)), Kx)[:, None] * jnp.int32(
                    ky_kz
                )
                flat_idx_16 = (ix_plane + iyz_16).reshape(_SPME_BLOCK_N * 16)
                t_16 = _pl_load(
                    theta_flat_ref,
                    (flat_idx_16,),
                    mask=mask_16,
                    other=zero,
                ).reshape(_SPME_BLOCK_N, 16)
                sum_wyz = jnp.sum(wyz_16 * t_16, axis=-1)
                dwyz_16 = _select_stencil(dwy, oy) * _select_stencil(wz, oz)
                sum_dwyz = jnp.sum(dwyz_16 * t_16, axis=-1)
                wdyz_16 = _select_stencil(wy, oy) * _select_stencil(dwz, oz)
                sum_wdyz = jnp.sum(wdyz_16 * t_16, axis=-1)
                wx_i = jnp.where(
                    ox_i == 0,
                    wx[0],
                    jnp.where(ox_i == 1, wx[1], jnp.where(ox_i == 2, wx[2], wx[3])),
                )
                dwx_i = jnp.where(
                    ox_i == 0,
                    dwx[0],
                    jnp.where(ox_i == 1, dwx[1], jnp.where(ox_i == 2, dwx[2], dwx[3])),
                )
                acc_dx_n = acc_dx_c + dwx_i * sum_wyz
                acc_dy_n = acc_dy_c + wx_i * sum_dwyz
                acc_dz_n = acc_dz_c + wx_i * sum_wdyz
                acc_dq_n = acc_dq_c + wx_i * sum_wyz if compute_dq else acc_dq_c
                return (acc_dx_n, acc_dy_n, acc_dz_n, acc_dq_n)

            acc_dx, acc_dy, acc_dz, acc_dq = jax.lax.fori_loop(
                0,
                4,
                _x_plane_step,
                (zero_vec, zero_vec, zero_vec, zero_vec),
            )

            # MK-62: Fuse force_scale and pot_scale directly into gather output registers
            f_scale = jnp.asarray(force_scale, dtype=dtype)
            q_scale = jnp.asarray(pot_scale, dtype=dtype)
            if compute_dq:
                dq_v = jnp.where(is_real, acc_dq * q_scale, zero).astype(dtype)
            else:
                dq_v = zero_vec
            q_f = qi * f_scale
            if is_triclinic:
                gs_x = kx * acc_dx
                gs_y = ky * acc_dy
                gs_z = kz * acc_dz
                dpx_v = jnp.where(active_lane, q_f * (b00 * gs_x), zero).astype(dtype)
                dpy_v = jnp.where(active_lane, q_f * (b10 * gs_x + b11 * gs_y), zero).astype(dtype)
                dpz_v = jnp.where(
                    active_lane, q_f * (b20 * gs_x + b21 * gs_y + b22 * gs_z), zero
                ).astype(dtype)
            else:
                dpx_v = jnp.where(active_lane, q_f * sx * acc_dx, zero).astype(dtype)
                dpy_v = jnp.where(active_lane, q_f * sy * acc_dy, zero).astype(dtype)
                dpz_v = jnp.where(active_lane, q_f * sz * acc_dz, zero).astype(dtype)
            return (dpx_v, dpy_v, dpz_v, dq_v)

        dpx, dpy, dpz, dq = jax.lax.cond(
            jnp.max(active_lane.astype(jnp.int32)) > 0,
            _do_gather,
            lambda z0: z0,
            (zero_vec, zero_vec, zero_vec, zero_vec),
        )

        if has_accum:
            if interpret:
                dpx = dpx + _pl_load(fx_in_ref, (out_base + offs,))
                dpy = dpy + _pl_load(fy_in_ref, (out_base + offs,))
                dpz = dpz + _pl_load(fz_in_ref, (out_base + offs,))
            else:
                dpx = dpx + _pl_load(fx_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)
                dpy = dpy + _pl_load(fy_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)
                dpz = dpz + _pl_load(fz_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)

        if interpret:
            _pl_store(fx_out_ref, (out_base + offs,), dpx)
            _pl_store(fy_out_ref, (out_base + offs,), dpy)
            _pl_store(fz_out_ref, (out_base + offs,), dpz)
            if compute_dq:
                _pl_store(dq_out_refs[0], (out_base + offs,), dq)
        else:
            _pl_store(fx_out_ref, (out_base + offs,), dpx, mask=in_bounds_out)
            _pl_store(fy_out_ref, (out_base + offs,), dpy, mask=in_bounds_out)
            _pl_store(fz_out_ref, (out_base + offs,), dpz, mask=in_bounds_out)
            if compute_dq:
                _pl_store(dq_out_refs[0], (out_base + offs,), dq, mask=in_bounds_out)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    in_args: list[jax.Array] = [pos_x, pos_y, pos_z, q_flat, mask_flat, box_flat, theta_flat]
    aliases: dict[int, int] = {}
    if force_accum is not None:
        in_args.extend([force_accum[0], force_accum[1], force_accum[2]])
        aliases = {7: 0, 8: 1, 9: 2}

    n_in = len(in_args)
    cp = _pme_compiler_params(B * eff_n_blocks_out) if not interpret else None
    if compute_dq:
        fx_pad, fy_pad, fz_pad, dq_pad = pl.pallas_call(
            _gather_kernel,
            out_shape=[
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
            ],
            in_specs=[any_spec] * n_in,
            out_specs=[any_spec] * 4,
            grid=(B, eff_n_blocks_out),
            interpret=interpret,
            compiler_params=cp,
            input_output_aliases=aliases,
            name="pme_bwd_gather",
        )(*in_args)
        return fx_pad, fy_pad, fz_pad, dq_pad

    fx_pad, fy_pad, fz_pad = pl.pallas_call(
        _gather_kernel,
        out_shape=[
            jax.ShapeDtypeStruct((B * n_stride,), dtype),
            jax.ShapeDtypeStruct((B * n_stride,), dtype),
            jax.ShapeDtypeStruct((B * n_stride,), dtype),
        ],
        in_specs=[any_spec] * n_in,
        out_specs=[any_spec] * 3,
        grid=(B, eff_n_blocks_out),
        interpret=interpret,
        compiler_params=cp,
        input_output_aliases=aliases,
        name="pme_bwd_gather",
    )(*in_args)
    return fx_pad, fy_pad, fz_pad, None


def _gather_5pt_pallas_soa(  # noqa: PLR0913
    B: int,
    in_batched: tuple[bool, bool, bool, bool, bool],
    pos_x: jax.Array,
    pos_y: jax.Array,
    pos_z: jax.Array,
    q_flat: jax.Array,
    mask_flat: jax.Array,
    box_flat: jax.Array,
    theta_flat: jax.Array,
    grid_dims: tuple[int, int, int],
    n_stride: int,
    n_act: int,
    n_blocks_out: int,
    interpret: bool = False,
    *,
    compute_dq: bool = False,
    force_scale: float = 1.0,
    pot_scale: float = 1.0,
    force_accum: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    is_triclinic: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Order-5 Pallas SPME force/potential gather: 5 X-planes of a padded (16, 32) stencil."""
    interpret = bool(interpret) or in_export_context()
    b_pos, b_q, b_m, b_box, b_mesh = in_batched
    box_stride = 9 if is_triclinic else 3
    eff_b_box = bool(b_box) and int(box_flat.size) >= B * box_stride
    Kx, Ky, Kz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    mesh_stride = Kx * Ky * Kz
    dtype = pos_x.dtype
    has_accum = force_accum is not None
    del n_blocks_out
    eff_n_blocks_out = max(1, (n_stride + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)

    def _gather5_kernel(*refs):
        px_ref, py_ref, pz_ref, charges_ref, mask_ref, box_ref, theta_flat_ref = refs[:7]
        if has_accum:
            fx_in_ref, fy_in_ref, fz_in_ref = refs[7:10]
            out_refs = refs[10:]
        else:
            fx_in_ref = fy_in_ref = fz_in_ref = None
            out_refs = refs[7:]
        fx_out_ref, fy_out_ref, fz_out_ref = out_refs[:3]
        dq_out_refs = out_refs[3:]

        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        offs = pid * _SPME_BLOCK_N + jnp.arange(_SPME_BLOCK_N, dtype=jnp.int32)

        pos_base = (b_id if b_pos else 0) * n_stride
        q_base = (b_id if b_q else 0) * n_stride
        m_base = (b_id if b_m else 0) * n_stride
        box_base = (b_id if eff_b_box else 0) * box_stride
        mesh_base = (b_id if b_mesh else 0) * mesh_stride
        out_base = b_id * n_stride

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        in_bounds_act = offs < n_act
        in_bounds_out = offs < n_stride
        is_real = (_pl_load(mask_ref, (m_base + offs,), mask=in_bounds_act, other=0) > 0) & in_bounds_act
        qi = _pl_load(charges_ref, (q_base + offs,), mask=is_real, other=zero)
        active_lane = is_real if compute_dq else (is_real & (jnp.abs(qi) > zero))
        zero_vec = (offs - offs).astype(dtype)

        def _do_gather(_):
            px = _pl_load(px_ref, (pos_base + offs,), mask=active_lane, other=zero)
            py = _pl_load(py_ref, (pos_base + offs,), mask=active_lane, other=zero)
            pz = _pl_load(pz_ref, (pos_base + offs,), mask=active_lane, other=zero)

            kx = jnp.asarray(Kx, dtype=dtype)
            ky = jnp.asarray(Ky, dtype=dtype)
            kz = jnp.asarray(Kz, dtype=dtype)

            if is_triclinic:
                eps_b = jnp.asarray(1e-6, dtype=dtype)
                ax = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                bx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 3, dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.full((1,), 4, dtype=jnp.int32),))[0]
                cx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 6, dtype=jnp.int32),))[0]
                cy_t = _pl_load(box_ref, (box_base + jnp.full((1,), 7, dtype=jnp.int32),))[0]
                cz = _pl_load(box_ref, (box_base + jnp.full((1,), 8, dtype=jnp.int32),))[0]
                b00 = one / jnp.maximum(ax, eps_b)
                b11 = one / jnp.maximum(by, eps_b)
                b22 = one / jnp.maximum(cz, eps_b)
                b10 = (zero - bx_t) * b00 * b11
                b21 = (zero - cy_t) * b11 * b22
                b20 = (bx_t * cy_t - by * cx_t) * (b00 * b11 * b22)
                sx_raw = px * b00 + py * b10 + pz * b20
                sy_raw = py * b11 + pz * b21
                sz_raw = pz * b22
                frac_x = (sx_raw - jnp.floor(sx_raw)) * kx
                frac_y = (sy_raw - jnp.floor(sy_raw)) * ky
                frac_z = (sz_raw - jnp.floor(sz_raw)) * kz
                sx = sy = sz = zero
            else:
                bx = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.ones((1,), dtype=jnp.int32),))[0]
                bz = _pl_load(box_ref, (box_base + jnp.full((1,), 2, dtype=jnp.int32),))[0]
                b00 = b11 = b22 = b10 = b21 = b20 = zero
                sx = kx / bx
                sy = ky / by
                sz = kz / bz
                frac_x = px * sx
                frac_y = py * sy
                frac_z = pz * sz

            gx = jnp.floor(frac_x)
            gy = jnp.floor(frac_y)
            gz = jnp.floor(frac_z)
            ux = frac_x - gx
            uy = frac_y - gy
            uz = frac_z - gz
            wx = _bspline5_vec(ux)
            wy = _bspline5_vec(uy)
            wz = _bspline5_vec(uz)
            dwx = _bspline5_deriv_vec(ux)
            dwy = _bspline5_deriv_vec(uy)
            dwz = _bspline5_deriv_vec(uz)

            gxi = gx.astype(jnp.int32)
            gyi = gy.astype(jnp.int32)
            gzi = gz.astype(jnp.int32)

            oy, oz, inside = _yz_offsets5()
            iy_32 = _wrap_grid_idx(gyi[:, None] + oy - 1, Ky)
            iz_32 = _wrap_grid_idx(gzi[:, None] + oz - 1, Kz)
            iyz_32 = mesh_base + iy_32 * Kz + iz_32
            wyz = _select_stencil5(wy, oy) * _select_stencil5(wz, oz)
            mask_32 = (active_lane[:, None] & inside).reshape(_SPME_BLOCK_N * _SPME5_YZ)
            ky_kz = Ky * Kz

            def _x_plane_step(ox_i, carry):
                acc_dx_c, acc_dy_c, acc_dz_c, acc_dq_c = carry
                ix_plane = _wrap_grid_idx(gxi + (ox_i - jnp.int32(1)), Kx)[:, None] * jnp.int32(
                    ky_kz
                )
                flat_idx = (ix_plane + iyz_32).reshape(_SPME_BLOCK_N * _SPME5_YZ)
                t_32 = _pl_load(theta_flat_ref, (flat_idx,), mask=mask_32, other=zero).reshape(
                    _SPME_BLOCK_N, _SPME5_YZ
                )
                sum_wyz = jnp.sum(wyz * t_32, axis=-1)
                sum_dwyz = jnp.sum(
                    _select_stencil5(dwy, oy) * _select_stencil5(wz, oz) * t_32, axis=-1
                )
                sum_wdyz = jnp.sum(
                    _select_stencil5(wy, oy) * _select_stencil5(dwz, oz) * t_32, axis=-1
                )
                wx_i = _select_plane5(wx, ox_i)
                dwx_i = _select_plane5(dwx, ox_i)
                acc_dq_n = acc_dq_c + wx_i * sum_wyz if compute_dq else acc_dq_c
                return (
                    acc_dx_c + dwx_i * sum_wyz,
                    acc_dy_c + wx_i * sum_dwyz,
                    acc_dz_c + wx_i * sum_wdyz,
                    acc_dq_n,
                )

            acc_dx, acc_dy, acc_dz, acc_dq = jax.lax.fori_loop(
                0, 5, _x_plane_step, (zero_vec, zero_vec, zero_vec, zero_vec)
            )

            f_scale = jnp.asarray(force_scale, dtype=dtype)
            q_scale = jnp.asarray(pot_scale, dtype=dtype)
            dq_v = (
                jnp.where(is_real, acc_dq * q_scale, zero).astype(dtype) if compute_dq else zero_vec
            )
            q_f = qi * f_scale
            if is_triclinic:
                gs_x = kx * acc_dx
                gs_y = ky * acc_dy
                gs_z = kz * acc_dz
                dpx_v = jnp.where(active_lane, q_f * (b00 * gs_x), zero).astype(dtype)
                dpy_v = jnp.where(active_lane, q_f * (b10 * gs_x + b11 * gs_y), zero).astype(dtype)
                dpz_v = jnp.where(
                    active_lane, q_f * (b20 * gs_x + b21 * gs_y + b22 * gs_z), zero
                ).astype(dtype)
            else:
                dpx_v = jnp.where(active_lane, q_f * sx * acc_dx, zero).astype(dtype)
                dpy_v = jnp.where(active_lane, q_f * sy * acc_dy, zero).astype(dtype)
                dpz_v = jnp.where(active_lane, q_f * sz * acc_dz, zero).astype(dtype)
            return (dpx_v, dpy_v, dpz_v, dq_v)

        dpx, dpy, dpz, dq = jax.lax.cond(
            jnp.max(active_lane.astype(jnp.int32)) > 0,
            _do_gather,
            lambda z0: z0,
            (zero_vec, zero_vec, zero_vec, zero_vec),
        )

        if has_accum:
            if interpret:
                dpx = dpx + _pl_load(fx_in_ref, (out_base + offs,))
                dpy = dpy + _pl_load(fy_in_ref, (out_base + offs,))
                dpz = dpz + _pl_load(fz_in_ref, (out_base + offs,))
            else:
                dpx = dpx + _pl_load(fx_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)
                dpy = dpy + _pl_load(fy_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)
                dpz = dpz + _pl_load(fz_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)

        if interpret:
            _pl_store(fx_out_ref, (out_base + offs,), dpx)
            _pl_store(fy_out_ref, (out_base + offs,), dpy)
            _pl_store(fz_out_ref, (out_base + offs,), dpz)
            if compute_dq:
                _pl_store(dq_out_refs[0], (out_base + offs,), dq)
        else:
            _pl_store(fx_out_ref, (out_base + offs,), dpx, mask=in_bounds_out)
            _pl_store(fy_out_ref, (out_base + offs,), dpy, mask=in_bounds_out)
            _pl_store(fz_out_ref, (out_base + offs,), dpz, mask=in_bounds_out)
            if compute_dq:
                _pl_store(dq_out_refs[0], (out_base + offs,), dq, mask=in_bounds_out)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    in_args: list[jax.Array] = [pos_x, pos_y, pos_z, q_flat, mask_flat, box_flat, theta_flat]
    aliases: dict[int, int] = {}
    if force_accum is not None:
        in_args.extend([force_accum[0], force_accum[1], force_accum[2]])
        aliases = {7: 0, 8: 1, 9: 2}

    n_out = 4 if compute_dq else 3
    outs = pl.pallas_call(
        _gather5_kernel,
        out_shape=[jax.ShapeDtypeStruct((B * n_stride,), dtype) for _ in range(n_out)],
        in_specs=[any_spec] * len(in_args),
        out_specs=[any_spec] * n_out,
        grid=(B, eff_n_blocks_out),
        interpret=interpret,
        compiler_params=_pme_compiler_params(B * eff_n_blocks_out) if not interpret else None,
        input_output_aliases=aliases,
        name="pme_bwd_gather_5pt",
    )(*in_args)
    return outs[0], outs[1], outs[2], (outs[3] if compute_dq else None)


def _gather_3pt_pallas_soa(  # noqa: PLR0913
    B: int,
    in_batched: tuple[bool, bool, bool, bool, bool],
    pos_x: jax.Array,
    pos_y: jax.Array,
    pos_z: jax.Array,
    q_flat: jax.Array,
    mask_flat: jax.Array,
    box_flat: jax.Array,
    theta_flat: jax.Array,
    grid_dims: tuple[int, int, int],
    n_stride: int,
    n_act: int,
    n_blocks_out: int,
    interpret: bool = False,
    *,
    compute_dq: bool = False,
    force_scale: float = 1.0,
    pot_scale: float = 1.0,
    force_accum: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    is_triclinic: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Zero-glue SoA Pallas C2OSpline<3> force/potential gather with streamed 3-plane (16, 16) stencil."""
    interpret = bool(interpret) or in_export_context()
    b_pos, b_q, b_m, b_box, b_mesh = in_batched
    box_stride = 9 if is_triclinic else 3
    eff_b_box = bool(b_box) and int(box_flat.size) >= B * box_stride
    Kx, Ky, Kz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    mesh_stride = Kx * Ky * Kz
    dtype = pos_x.dtype
    has_accum = force_accum is not None
    del n_blocks_out
    eff_n_blocks_out = max(1, (n_stride + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)

    def _gather3_kernel(*refs):
        px_ref, py_ref, pz_ref, charges_ref, mask_ref, box_ref, theta_flat_ref = refs[:7]
        if has_accum:
            fx_in_ref, fy_in_ref, fz_in_ref = refs[7:10]
            out_refs = refs[10:]
        else:
            fx_in_ref = fy_in_ref = fz_in_ref = None
            out_refs = refs[7:]
        fx_out_ref, fy_out_ref, fz_out_ref = out_refs[:3]
        dq_out_refs = out_refs[3:]

        b_id = pl.program_id(0)
        pid = pl.program_id(1)
        offs = pid * _SPME_BLOCK_N + jnp.arange(_SPME_BLOCK_N, dtype=jnp.int32)

        pos_base = (b_id if b_pos else 0) * n_stride
        q_base = (b_id if b_q else 0) * n_stride
        m_base = (b_id if b_m else 0) * n_stride
        box_base = (b_id if eff_b_box else 0) * box_stride
        mesh_base = (b_id if b_mesh else 0) * mesh_stride
        out_base = b_id * n_stride

        zero = jnp.asarray(0.0, dtype=dtype)
        c05 = jnp.asarray(0.5, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        in_bounds_act = offs < n_act
        in_bounds_out = offs < n_stride
        is_real = (_pl_load(mask_ref, (m_base + offs,), mask=in_bounds_act, other=0) > 0) & in_bounds_act
        qi = _pl_load(charges_ref, (q_base + offs,), mask=is_real, other=zero)
        active_lane = is_real if compute_dq else (is_real & (jnp.abs(qi) > zero))
        zero_vec = (offs - offs).astype(dtype)

        def _do_gather(_):
            px = _pl_load(px_ref, (pos_base + offs,), mask=active_lane, other=zero)
            py = _pl_load(py_ref, (pos_base + offs,), mask=active_lane, other=zero)
            pz = _pl_load(pz_ref, (pos_base + offs,), mask=active_lane, other=zero)

            kx = jnp.asarray(Kx, dtype=dtype)
            ky = jnp.asarray(Ky, dtype=dtype)
            kz = jnp.asarray(Kz, dtype=dtype)

            if is_triclinic:
                eps_b = jnp.asarray(1e-6, dtype=dtype)
                ax = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                bx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 3, dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.full((1,), 4, dtype=jnp.int32),))[0]
                cx_t = _pl_load(box_ref, (box_base + jnp.full((1,), 6, dtype=jnp.int32),))[0]
                cy_t = _pl_load(box_ref, (box_base + jnp.full((1,), 7, dtype=jnp.int32),))[0]
                cz = _pl_load(box_ref, (box_base + jnp.full((1,), 8, dtype=jnp.int32),))[0]
                b00 = one / jnp.maximum(ax, eps_b)
                b11 = one / jnp.maximum(by, eps_b)
                b22 = one / jnp.maximum(cz, eps_b)
                b10 = (zero - bx_t) * b00 * b11
                b21 = (zero - cy_t) * b11 * b22
                b20 = (bx_t * cy_t - by * cx_t) * (b00 * b11 * b22)
                sx_raw = px * b00 + py * b10 + pz * b20
                sy_raw = py * b11 + pz * b21
                sz_raw = pz * b22
                frac_x = (sx_raw - jnp.floor(sx_raw)) * kx
                frac_y = (sy_raw - jnp.floor(sy_raw)) * ky
                frac_z = (sz_raw - jnp.floor(sz_raw)) * kz
                sx = sy = sz = zero
            else:
                bx = _pl_load(box_ref, (box_base + jnp.zeros((1,), dtype=jnp.int32),))[0]
                by = _pl_load(box_ref, (box_base + jnp.ones((1,), dtype=jnp.int32),))[0]
                bz = _pl_load(box_ref, (box_base + jnp.full((1,), 2, dtype=jnp.int32),))[0]
                b00 = b11 = b22 = b10 = b21 = b20 = zero
                sx = kx / bx
                sy = ky / by
                sz = kz / bz
                frac_x = px * sx
                frac_y = py * sy
                frac_z = pz * sz

            gx = jnp.floor(frac_x + c05)
            gy = jnp.floor(frac_y + c05)
            gz = jnp.floor(frac_z + c05)
            ux = frac_x - gx + c05
            uy = frac_y - gy + c05
            uz = frac_z - gz + c05

            wx = _c2ospline3_vec(ux)
            wy = _c2ospline3_vec(uy)
            wz = _c2ospline3_vec(uz)
            dwx = _c2ospline3_deriv_vec(ux)
            dwy = _c2ospline3_deriv_vec(uy)
            dwz = _c2ospline3_deriv_vec(uz)

            gxi = gx.astype(jnp.int32)
            gyi = gy.astype(jnp.int32)
            gzi = gz.astype(jnp.int32)

            # Track C3: Separable (_SPME_BLOCK_N=16, 16) YZ-plane stencil (9 active 3x3
            # points) streamed across 3 X-planes via fori_loop to cut peak live stencil
            # registers (~4.5x vs single-shot (16, 32)) and eliminate .local stack alloc.
            s_yz = jnp.arange(16, dtype=jnp.int32)
            in_yz = s_yz < 9
            oy_1d = jnp.where(
                s_yz < 3,
                jnp.int32(0),
                jnp.where(s_yz < 6, jnp.int32(1), jnp.int32(2)),
            )
            oz_1d = s_yz - jnp.int32(3) * oy_1d
            oy = oy_1d[None, :]
            oz = oz_1d[None, :]

            iy_16 = _wrap_grid_idx(gyi[:, None] + oy - 1, Ky)
            iz_16 = _wrap_grid_idx(gzi[:, None] + oz - 1, Kz)
            iyz_16 = mesh_base + iy_16 * jnp.int32(Kz) + iz_16

            # Precompute only wyz_16 outside the 3-plane X loop; compute dwyz_16 and
            # wdyz_16 sequentially on the fly inside the loop to reduce live (16, 16)
            # register arrays across the global theta load.
            wyz_16 = _select_stencil3(wy, oy) * _select_stencil3(wz, oz)

            mask_16 = (active_lane[:, None] & in_yz[None, :]).reshape(_SPME_BLOCK_N * 16)
            ky_kz = Ky * Kz

            def _x_plane_step(ox_i, carry):
                acc_dx_c, acc_dy_c, acc_dz_c, acc_dq_c = carry
                ix_plane = _wrap_grid_idx(gxi + (ox_i - jnp.int32(1)), Kx)[:, None] * jnp.int32(
                    ky_kz
                )
                flat_idx_16 = (ix_plane + iyz_16).reshape(_SPME_BLOCK_N * 16)
                t_16 = _pl_load(
                    theta_flat_ref,
                    (flat_idx_16,),
                    mask=mask_16,
                    other=zero,
                ).reshape(_SPME_BLOCK_N, 16)
                sum_wyz = jnp.sum(wyz_16 * t_16, axis=-1)
                dwyz_16 = _select_stencil3(dwy, oy) * _select_stencil3(wz, oz)
                sum_dwyz = jnp.sum(dwyz_16 * t_16, axis=-1)
                wdyz_16 = _select_stencil3(wy, oy) * _select_stencil3(dwz, oz)
                sum_wdyz = jnp.sum(wdyz_16 * t_16, axis=-1)
                wx_i = jnp.where(ox_i == 0, wx[0], jnp.where(ox_i == 1, wx[1], wx[2]))
                dwx_i = jnp.where(ox_i == 0, dwx[0], jnp.where(ox_i == 1, dwx[1], dwx[2]))
                acc_dx_n = acc_dx_c + dwx_i * sum_wyz
                acc_dy_n = acc_dy_c + wx_i * sum_dwyz
                acc_dz_n = acc_dz_c + wx_i * sum_wdyz
                acc_dq_n = acc_dq_c + wx_i * sum_wyz if compute_dq else acc_dq_c
                return (acc_dx_n, acc_dy_n, acc_dz_n, acc_dq_n)

            acc_dx, acc_dy, acc_dz, acc_dq = jax.lax.fori_loop(
                jnp.int32(0),
                jnp.int32(3),
                _x_plane_step,
                (zero_vec, zero_vec, zero_vec, zero_vec),
            )

            f_scale = jnp.asarray(force_scale, dtype=dtype)
            q_scale = jnp.asarray(pot_scale, dtype=dtype)
            if compute_dq:
                dq_v = jnp.where(is_real, acc_dq * q_scale, zero).astype(dtype)
            else:
                dq_v = zero_vec
            q_f = qi * f_scale
            if is_triclinic:
                gs_x = kx * acc_dx
                gs_y = ky * acc_dy
                gs_z = kz * acc_dz
                dpx_v = jnp.where(active_lane, q_f * (b00 * gs_x), zero).astype(dtype)
                dpy_v = jnp.where(active_lane, q_f * (b10 * gs_x + b11 * gs_y), zero).astype(dtype)
                dpz_v = jnp.where(
                    active_lane, q_f * (b20 * gs_x + b21 * gs_y + b22 * gs_z), zero
                ).astype(dtype)
            else:
                dpx_v = jnp.where(active_lane, q_f * sx * acc_dx, zero).astype(dtype)
                dpy_v = jnp.where(active_lane, q_f * sy * acc_dy, zero).astype(dtype)
                dpz_v = jnp.where(active_lane, q_f * sz * acc_dz, zero).astype(dtype)
            return (dpx_v, dpy_v, dpz_v, dq_v)

        dpx, dpy, dpz, dq = jax.lax.cond(
            jnp.max(active_lane.astype(jnp.int32)) > 0,
            _do_gather,
            lambda z0: z0,
            (zero_vec, zero_vec, zero_vec, zero_vec),
        )

        if has_accum:
            if interpret:
                dpx = dpx + _pl_load(fx_in_ref, (out_base + offs,))
                dpy = dpy + _pl_load(fy_in_ref, (out_base + offs,))
                dpz = dpz + _pl_load(fz_in_ref, (out_base + offs,))
            else:
                dpx = dpx + _pl_load(fx_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)
                dpy = dpy + _pl_load(fy_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)
                dpz = dpz + _pl_load(fz_in_ref, (out_base + offs,), mask=in_bounds_out, other=zero)

        if interpret:
            _pl_store(fx_out_ref, (out_base + offs,), dpx)
            _pl_store(fy_out_ref, (out_base + offs,), dpy)
            _pl_store(fz_out_ref, (out_base + offs,), dpz)
            if compute_dq:
                _pl_store(dq_out_refs[0], (out_base + offs,), dq)
        else:
            _pl_store(fx_out_ref, (out_base + offs,), dpx, mask=in_bounds_out)
            _pl_store(fy_out_ref, (out_base + offs,), dpy, mask=in_bounds_out)
            _pl_store(fz_out_ref, (out_base + offs,), dpz, mask=in_bounds_out)
            if compute_dq:
                _pl_store(dq_out_refs[0], (out_base + offs,), dq, mask=in_bounds_out)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    in_args: list[jax.Array] = [pos_x, pos_y, pos_z, q_flat, mask_flat, box_flat, theta_flat]
    aliases: dict[int, int] = {}
    if force_accum is not None:
        in_args.extend([force_accum[0], force_accum[1], force_accum[2]])
        aliases = {7: 0, 8: 1, 9: 2}

    n_in = len(in_args)
    cp = _pme_compiler_params(B * eff_n_blocks_out) if not interpret else None
    if compute_dq:
        fx_pad, fy_pad, fz_pad, dq_pad = pl.pallas_call(
            _gather3_kernel,
            out_shape=[
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
                jax.ShapeDtypeStruct((B * n_stride,), dtype),
            ],
            in_specs=[any_spec] * n_in,
            out_specs=[any_spec] * 4,
            grid=(B, eff_n_blocks_out),
            interpret=interpret,
            compiler_params=cp,
            input_output_aliases=aliases,
            name="pme_bwd_gather_3pt",
        )(*in_args)
        return fx_pad, fy_pad, fz_pad, dq_pad

    fx_pad, fy_pad, fz_pad = pl.pallas_call(
        _gather3_kernel,
        out_shape=[
            jax.ShapeDtypeStruct((B * n_stride,), dtype),
            jax.ShapeDtypeStruct((B * n_stride,), dtype),
            jax.ShapeDtypeStruct((B * n_stride,), dtype),
        ],
        in_specs=[any_spec] * n_in,
        out_specs=[any_spec] * 3,
        grid=(B, eff_n_blocks_out),
        interpret=interpret,
        compiler_params=cp,
        input_output_aliases=aliases,
        name="pme_bwd_gather_3pt",
    )(*in_args)
    return fx_pad, fy_pad, fz_pad, None


def _gather_pallas_batch(
    B: int,
    in_batched: tuple[bool, bool, bool, bool, bool],
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box_size: jax.Array,
    theta_norm: jax.Array,
    grid_dims: tuple[int, int, int],
    interpret: bool,
    compute_dq: bool = True,
    n_active_atoms: int | None = None,
    force_scale: float = 1.0,
    pot_scale: float = 1.0,
    *,
    is_triclinic: bool = False,
    order: int = 4,
) -> tuple[jax.Array, jax.Array]:
    eff_tri = _infer_is_triclinic_pme(box_size, B, is_triclinic)
    interpret = bool(interpret) or in_export_context()
    b_pos, b_q, b_m, b_box, b_mesh = in_batched
    n_atoms = int(positions.shape[1] if b_pos else positions.shape[0])
    n_act = _resolve_pme_active_atoms(n_active_atoms, n_atoms)
    n_blocks = max(1, (n_act + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)
    n_pad = n_blocks * _SPME_BLOCK_N
    pad = n_pad - n_act

    orig_dtype = positions.dtype
    dtype = orig_dtype if (interpret and orig_dtype == jnp.float64) else jnp.float32
    pos_in = positions.astype(dtype)
    q_in = charges.astype(dtype)
    mask_in = jnp.asarray(atom_mask, dtype=jnp.int32)
    box_in = _normalize_pme_box_batch(box_size, b_box, B, dtype, is_triclinic=eff_tri)
    theta_in = jnp.asarray(theta_norm, dtype=dtype)

    if not b_pos:
        pos_in = pos_in[None, ...]
    if not b_q:
        q_in = q_in[None, ...]
    if not b_m:
        mask_in = mask_in[None, ...]
    if not b_mesh:
        theta_in = theta_in[None, ...]

    # MK-62: On GPU (interpret=False), eliminate all input/output slice & jnp.pad kernels
    # by reading/writing directly with masked pointer operations over n_stride = n_atoms.
    if interpret:
        if n_act < n_atoms:
            pos_in = pos_in[:, :n_act, :]
            q_in = q_in[:, :n_act]
            mask_in = mask_in[:, :n_act]
        if pad > 0:
            pos_in = jnp.pad(pos_in, ((0, 0), (0, pad), (0, 0)), constant_values=0.0)
            q_in = jnp.pad(q_in, ((0, 0), (0, pad)), constant_values=0.0)
            mask_in = jnp.pad(mask_in, ((0, 0), (0, pad)), constant_values=0)
        n_stride = n_pad
        n_blocks_out = n_blocks
    else:
        n_stride = n_atoms
        n_blocks_out = max(1, (n_atoms + _SPME_BLOCK_N - 1) // _SPME_BLOCK_N)

    pos_x = jnp.asarray(pos_in[:, :, 0], dtype=dtype).reshape(-1)
    pos_y = jnp.asarray(pos_in[:, :, 1], dtype=dtype).reshape(-1)
    pos_z = jnp.asarray(pos_in[:, :, 2], dtype=dtype).reshape(-1)
    q_flat = q_in.reshape(-1)
    mask_flat = mask_in.reshape(-1)
    box_flat = box_in.reshape(-1)
    theta_flat = theta_in.reshape(-1)

    fx_pad, fy_pad, fz_pad, dq_pad = _gather_pallas_soa(
        B,
        in_batched,
        pos_x,
        pos_y,
        pos_z,
        q_flat,
        mask_flat,
        box_flat,
        theta_flat,
        grid_dims,
        n_stride,
        n_act,
        n_blocks_out,
        interpret,
        compute_dq=compute_dq,
        force_scale=force_scale,
        pot_scale=pot_scale,
        is_triclinic=eff_tri,
        order=order,
    )
    if dq_pad is not None:
        dq_b = (
            dq_pad.reshape((B, n_pad))[:, :n_act].astype(orig_dtype)
            if interpret
            else dq_pad.reshape((B, n_atoms)).astype(orig_dtype)
        )
    else:
        dq_b = jnp.zeros((B, n_act if interpret else n_atoms), dtype=orig_dtype)
    if interpret:
        fx_b = fx_pad.reshape((B, n_pad))[:, :n_act]
        fy_b = fy_pad.reshape((B, n_pad))[:, :n_act]
        fz_b = fz_pad.reshape((B, n_pad))[:, :n_act]
        dpos = jnp.stack([fx_b, fy_b, fz_b], axis=-1).astype(orig_dtype)
        if n_act < n_atoms:
            tail = n_atoms - n_act
            dpos = jnp.pad(dpos, ((0, 0), (0, tail), (0, 0)), constant_values=0.0)
            dq_b = jnp.pad(dq_b, ((0, 0), (0, tail)), constant_values=0.0)
        return dpos, dq_b
    fx_b = fx_pad.reshape((B, n_atoms))
    fy_b = fy_pad.reshape((B, n_atoms))
    fz_b = fz_pad.reshape((B, n_atoms))
    dpos = jnp.stack([fx_b, fy_b, fz_b], axis=-1).astype(orig_dtype)
    return dpos, dq_b


def _gather_pallas_single(
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box_size: jax.Array,
    theta_norm: jax.Array,
    grid_dims: tuple[int, int, int],
    interpret: bool,
    compute_dq: bool = True,
    n_active_atoms: int | None = None,
    force_scale: float = 1.0,
    pot_scale: float = 1.0,
    *,
    is_triclinic: bool = False,
    order: int = 4,
) -> tuple[jax.Array, jax.Array]:
    extra_kw: dict[str, Any] = {"is_triclinic": bool(is_triclinic), "order": int(order)}
    if n_active_atoms is not None:
        extra_kw["n_active_atoms"] = n_active_atoms
    if force_scale != 1.0:
        extra_kw["force_scale"] = force_scale
    if pot_scale != 1.0:
        extra_kw["pot_scale"] = pot_scale
    dpos_b, dq_b = _gather_pallas_batch(
        1,
        (False, False, False, False, False),
        positions,
        charges,
        atom_mask,
        box_size,
        theta_norm,
        grid_dims,
        interpret,
        compute_dq=compute_dq,
        **extra_kw,
    )
    return dpos_b[0], dq_b[0]


def gather_pallas(  # noqa: PLR0913
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box_size: jax.Array,
    theta_norm: jax.Array,
    grid_dims: tuple[int, int, int],
    order: int = 4,
    *,
    atom_perm: jax.Array | None = None,
    atom_inv_perm: jax.Array | None = None,
    interpret: bool = False,
    compute_dq: bool = True,
    n_active_atoms: int | None = None,
    force_scale: float = 1.0,
    pot_scale: float = 1.0,
    force_accum: jax.Array | None = None,
    is_triclinic: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Gather potential and dE/dr contributions from ``theta_norm``.

    Returns ``(forces, potentials)`` in the same convention as ``_spme_bwd``
    *before* multiplying by ``COULOMB_CONSTANT`` / ``g`` (unless ``force_scale`` /
    ``pot_scale`` are explicitly passed, as in MK-62 fused force evaluation).
    """
    if order not in (3, 4, 5):
        raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")
    grid_tuple = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    cdq = bool(compute_dq)
    f_scale = float(force_scale)
    q_scale = float(pot_scale)
    B_top = int(positions.shape[0]) if positions.ndim == 3 else 1
    eff_tri = _infer_is_triclinic_pme(box_size, B_top, is_triclinic)

    if in_export_context():
        gather_one = _pure_gather_for(order)
        if positions.ndim == 3:
            b_q_e = charges.ndim == 2
            b_m_e = atom_mask.ndim == 2
            b_th_e = theta_norm.ndim == 4
            box_norm_e = _normalize_pme_box_batch(
                box_size, jnp.asarray(box_size).ndim >= 2, B_top, positions.dtype, is_triclinic=eff_tri
            )
            b_bx_e = int(box_norm_e.shape[0]) == B_top
            dpos_e, dq_e = jax.vmap(
                lambda b: gather_one(
                    positions[b],
                    charges[b] if b_q_e else charges,
                    atom_mask[b] if b_m_e else atom_mask,
                    box_norm_e[b] if b_bx_e else box_norm_e[0],
                    theta_norm[b] if b_th_e else theta_norm,
                    grid_tuple,
                    eff_tri,
                    cdq,
                    f_scale,
                    q_scale,
                )
            )(jnp.arange(B_top))
        else:
            dpos_e, dq_e = gather_one(
                positions, charges, atom_mask, box_size, theta_norm, grid_tuple, eff_tri, cdq, f_scale, q_scale
            )
        if force_accum is not None:
            dpos_e = dpos_e + jnp.asarray(force_accum, dtype=dpos_e.dtype)
        return dpos_e, dq_e

    extra_kw: dict[str, Any] = {"is_triclinic": eff_tri, "order": int(order)}
    if n_active_atoms is not None:
        extra_kw["n_active_atoms"] = n_active_atoms
    if f_scale != 1.0:
        extra_kw["force_scale"] = f_scale
    if q_scale != 1.0:
        extra_kw["pot_scale"] = q_scale

    inv_p = None
    if atom_perm is None and os.environ.get("PROLIX_PME_SPATIAL_SORT", "").strip() == "1":
        atom_perm, atom_inv_perm = compute_pme_spatial_perm(
            positions, box_size, grid_tuple, atom_mask=atom_mask, is_triclinic=eff_tri
        )
    if atom_perm is not None:
        perm = jnp.asarray(atom_perm, dtype=jnp.int32)
        inv_p = (
            jnp.argsort(perm).astype(jnp.int32)
            if atom_inv_perm is None
            else jnp.asarray(atom_inv_perm, dtype=jnp.int32)
        )
        if positions.ndim == 3:
            positions = positions[:, perm, :]
            charges = charges[:, perm] if charges.ndim == 2 else charges[perm]
            atom_mask = atom_mask[:, perm] if atom_mask.ndim == 2 else atom_mask[perm]
        else:
            positions = positions[perm]
            charges = charges[perm]
            atom_mask = atom_mask[perm]

    @jax.custom_batching.custom_vmap
    def _vmappable(pos, q, mask, box, dE_dmesh):
        return _gather_pallas_single(
            pos,
            q,
            mask,
            box,
            dE_dmesh,
            grid_tuple,
            interpret,
            compute_dq=cdq,
            n_active_atoms=n_active_atoms,
            force_scale=f_scale,
            pot_scale=q_scale,
            is_triclinic=eff_tri,
            order=order,
        )

    @_vmappable.def_vmap
    def _vmap_rule(axis_size, in_batched, pos, q, mask, box, dE_dmesh):
        v_tri = _infer_is_triclinic_pme(box, int(axis_size), is_triclinic)
        v_kw: dict[str, Any] = {"is_triclinic": v_tri, "order": int(order)}
        if n_active_atoms is not None:
            v_kw["n_active_atoms"] = n_active_atoms
        if f_scale != 1.0:
            v_kw["force_scale"] = f_scale
        if q_scale != 1.0:
            v_kw["pot_scale"] = q_scale
        dpos_out, dq_out = _gather_pallas_batch(
            int(axis_size),
            (
                bool(in_batched[0]),
                bool(in_batched[1]),
                bool(in_batched[2]),
                bool(in_batched[3]),
                bool(in_batched[4]),
            ),
            pos,
            q,
            mask,
            box,
            dE_dmesh,
            grid_tuple,
            interpret,
            compute_dq=cdq,
            **v_kw,
        )
        return (dpos_out, dq_out), (True, True)

    if positions.ndim == 3:
        B = int(positions.shape[0])
        b_q = charges.ndim == 2
        b_m = atom_mask.ndim == 2
        b_box = jnp.asarray(box_size).ndim >= 2
        b_mesh = theta_norm.ndim == 4
        dpos_s, dq_s = _gather_pallas_batch(
            B,
            (True, b_q, b_m, b_box, b_mesh),
            positions,
            charges,
            atom_mask,
            box_size,
            theta_norm,
            grid_tuple,
            interpret,
            compute_dq=cdq,
            **extra_kw,
        )
        if inv_p is not None:
            dpos_s, dq_s = dpos_s[:, inv_p, :], dq_s[:, inv_p]
        if force_accum is not None:
            dpos_s = dpos_s + jnp.asarray(force_accum, dtype=dpos_s.dtype)
        return dpos_s, dq_s

    dpos_s, dq_s = _vmappable(positions, charges, atom_mask, box_size, theta_norm)
    if inv_p is not None:
        dpos_s, dq_s = dpos_s[inv_p], dq_s[inv_p]
    if force_accum is not None:
        dpos_s = dpos_s + jnp.asarray(force_accum, dtype=dpos_s.dtype)
    return dpos_s, dq_s


def make_spread_op(
    grid_dims: tuple[int, int, int],
    order: int = 4,
    *,
    is_triclinic: bool = False,
    context: object | None = None,
):
    """Build the SPME charge spread op for one mesh shape."""
    if order not in (3, 4, 5):
        raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")
    dims = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    spread_one = _pure_spread_for(order)

    def _spread_ref(pos, q, mask, box):
        B_r = int(pos.shape[0]) if pos.ndim == 3 else 1
        eff_tri = _infer_is_triclinic_pme(box, B_r, is_triclinic)
        if pos.ndim == 3:
            b_q = q.ndim == 2
            b_m = mask.ndim == 2
            box_n = _normalize_pme_box_batch(
                box, jnp.asarray(box).ndim >= 2, B_r, pos.dtype, is_triclinic=eff_tri
            )
            b_box = int(box_n.shape[0]) == B_r
            return jax.vmap(
                lambda b: spread_one(
                    pos[b],
                    q[b] if b_q else q,
                    mask[b] if b_m else mask,
                    box_n[b] if b_box else box_n[0],
                    dims,
                    eff_tri,
                )
            )(jnp.arange(B_r))
        return spread_one(pos, q, mask, box, dims, eff_tri)

    _spread_gpu_pallas = functools.partial(
        spread_charges_pallas,
        grid_dims=dims,
        order=order,
        interpret=False,
        is_triclinic=is_triclinic,
    )

    def _spread_gpu(pos, q, mask, box):
        if not _triton_gpu_available():
            return _spread_ref(pos, q, mask, box)
        return _spread_gpu_pallas(pos, q, mask, box)

    return xtrax.op(
        _spread_ref,
        kernels={
            "gpu": _spread_gpu,
            "cpu": functools.partial(
                spread_charges_pallas,
                grid_dims=dims,
                order=order,
                interpret=True,
                is_triclinic=is_triclinic,
            ),
        },
        name="pme_spread",
        context=context,
    )


def make_gather_op(
    grid_dims: tuple[int, int, int],
    order: int = 4,
    *,
    compute_dq: bool = True,
    force_scale: float = 1.0,
    pot_scale: float = 1.0,
    is_triclinic: bool = False,
    context: object | None = None,
):
    """Build the SPME backward gather op for one mesh shape."""
    if order not in (3, 4, 5):
        raise NotImplementedError(f"Pallas SPME stencil supports order in (3, 4, 5), got {order}")
    dims = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    cdq = bool(compute_dq)
    f_scale = float(force_scale)
    q_scale = float(pot_scale)
    gather_one = _pure_gather_for(order)

    def _gather_ref(pos, q, mask, box, theta):
        B_r = int(pos.shape[0]) if pos.ndim == 3 else 1
        eff_tri = _infer_is_triclinic_pme(box, B_r, is_triclinic)
        if pos.ndim == 3:
            b_q = q.ndim == 2
            b_m = mask.ndim == 2
            b_th = theta.ndim == 4
            box_n = _normalize_pme_box_batch(
                box, jnp.asarray(box).ndim >= 2, B_r, pos.dtype, is_triclinic=eff_tri
            )
            b_box = int(box_n.shape[0]) == B_r
            return jax.vmap(
                lambda b: gather_one(
                    pos[b],
                    q[b] if b_q else q,
                    mask[b] if b_m else mask,
                    box_n[b] if b_box else box_n[0],
                    theta[b] if b_th else theta,
                    dims,
                    eff_tri,
                    cdq,
                    f_scale,
                    q_scale,
                )
            )(jnp.arange(B_r))
        return gather_one(pos, q, mask, box, theta, dims, eff_tri, cdq, f_scale, q_scale)

    _gather_gpu_pallas = functools.partial(
        gather_pallas,
        grid_dims=dims,
        order=order,
        interpret=False,
        compute_dq=cdq,
        force_scale=f_scale,
        pot_scale=q_scale,
        is_triclinic=is_triclinic,
    )

    def _gather_gpu(pos, q, mask, box, theta):
        if not _triton_gpu_available():
            return _gather_ref(pos, q, mask, box, theta)
        return _gather_gpu_pallas(pos, q, mask, box, theta)

    return xtrax.op(
        _gather_ref,
        kernels={
            "gpu": _gather_gpu,
            "cpu": functools.partial(
                gather_pallas,
                grid_dims=dims,
                order=order,
                interpret=True,
                compute_dq=cdq,
                force_scale=f_scale,
                pot_scale=q_scale,
                is_triclinic=is_triclinic,
            ),
        },
        name="pme_gather",
        context=context,
    )


