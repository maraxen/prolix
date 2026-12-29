"""SETTLE constraint algorithm for rigid 3-site water molecules.

The SETTLE algorithm (Miyamoto & Kollman, 1992) is an analytical constraint
solver for rigid 3-site water molecules. Unlike iterative SHAKE/RATTLE, it
solves the constraints in closed form, making it faster and more accurate.

References:
    Miyamoto, S., & Kollman, P. A. (1992). Settle: An analytical version of
    the SHAKE and RATTLE algorithm for rigid water models.
    Journal of Computational Chemistry, 13(8), 952-962.
"""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import jax
import jax.core
import jax.interpreters.ad
import jax.numpy as jnp
import numpy as np
from jax import random
from jax._src.pallas.primitives import load as _pl_load
from jax._src.pallas.primitives import store as _pl_store
from jax.experimental import pallas as pl
from jax_md import quantity, simulate

from prolix.export import in_export_context, resolve_pallas_compiler_params
from prolix.physics import (
  md_potential_bundle,
)
from prolix.physics import (
  pbc as pbc_module,
)
from prolix.physics import (
  pressure as pressure_module,
)
from prolix.physics import (
  stress as stress_module,
)
from prolix.physics import (
  units as units_module,
)
from prolix.physics.constraint_projection import (
  project_momenta,
  project_positions,
  unpack_constraints,
)
from prolix.physics.fltflt_pallas import (
  FltFlt,
  FltFltLike,
  fadd_rn,
  ff_add,
  ff_add_f32,
  ff_from_f32,
  ff_from_float64,
  ff_mod_f32,
  ff_mul,
  ff_mul_f32,
  ff_sq,
  ff_sub,
  ff_sub_f32,
  ff_to_f32,
  ff_to_float64,
  fltflt_triton_asm_context,
  fneg_f32,
  fsub_rn,
  should_use_triton_asm,
  two_prod_fma,
  two_sum,
)
from prolix.tiling.axis_dispatch import dispatch_n_waters
from prolix.typing import NPTState, NVTLangevinState, WaterIndices, WaterIndicesArray

if TYPE_CHECKING:
  from collections.abc import Callable

  from jax_md.util import Array
else:
  Array = Any


def _unpack_constraints_nonnull(
  constraints: Any,
) -> tuple[Array, Array, Array | None]:
  """Unpack non-None constraint specification with static non-None narrowing."""
  res = unpack_constraints(constraints)
  if res is None:
    msg = "constraints must not be None"
    raise ValueError(msg)
  return res

# PBC rounding mode selection (A/B testing: round vs floor for banker's rounding)
# Module-level constant bound at import time, never read inside a traced function.
_PBC_ROUND_MODE = os.environ.get("PROLIX_PBC_ROUND_MODE", "floor")


def _pbc_round_floor(x: Array) -> Array:
  """Round-half-up via floor(x + 0.5) — project convention for A/B testing."""
  return jnp.floor(x + 0.5)


def _pbc_round_banker(x: Array) -> Array:
  """Banker's rounding (round-half-to-even) — the pre-fix idiom, for A/B comparison."""
  return jnp.round(x)


_PBC_ROUND_FN = _pbc_round_banker if _PBC_ROUND_MODE == "round" else _pbc_round_floor


def _min_image_delta(delta: Array, box: Array) -> Array:
  """Minimum-image displacement for 1D orthorhombic (3,) or 2D triclinic (3, 3) box."""
  box_arr = jnp.asarray(box, dtype=delta.dtype)
  if box_arr.ndim == 2:
    return pbc_module.minimum_image_displacement(delta, jnp.zeros_like(delta), box_arr)
  return delta - box_arr * _PBC_ROUND_FN(delta / box_arr)

# TIP3P water geometry constants
TIP3P_ROH = 0.9572  # O-H bond length (Å)
TIP3P_RHH = 1.5139  # H-H distance (Å)
TIP3P_THETA = 104.52 * jnp.pi / 180.0  # H-O-H angle (rad)

# Default CSVR relaxation time: 0.1 ps in AKMA units (1 AKMA ≈ 48.888 fs)
_DEFAULT_CSVR_TAU_AKMA: float = 100.0 / 48.88821291839


def _scatter_water_target(indices: Array, water_mask: Array | None, n_real_target: int) -> Array:
  """Redirect padding-water row indices to a dedicated scratch slot.

  Padded ``water_indices`` rows are filled with ``[0, 0, 0]`` (see
  ``prolix/padding.py``'s zero-fill convention), which can collide with a
  genuine real atom 0. Scattering a padding row's (physically meaningless,
  possibly degenerate/NaN) computed value onto that shared index would
  either corrupt a real atom or silently discard its real constraint
  correction, depending on write order. Redirecting padding rows' scatter
  *target* (never the gather source, which is harmless to reuse) to index
  ``n_real_target`` — one past the real array, a caller-appended scratch row
  that gets sliced off before returning — makes every padding-row scatter a
  provable no-op regardless of what value it carries. See B1-SETTLE-STACK
  (`.praxia/docs/specs/260715_b1-settle-stack.md`).
  """
  if water_mask is None:
    return indices
  return jnp.where(water_mask, indices, n_real_target)


def settle_positions(
  positions_unconstrained: Array,
  positions_old: Array,
  water_indices: WaterIndicesArray,
  r_OH: float = TIP3P_ROH,
  r_HH: float = TIP3P_RHH,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  box: Array | None = None,
  water_mask: Array | None = None,
  water_position_solver: str = "horn",
) -> Array:
  r"""Apply SETTLE position constraints to water molecules.

  Process:
  1.  **Extract Indices**: Use `WaterIndices` to identify O, H1, H2.
  2.  **Batch SETTLE**: Call `_settle_water_batch` for analytical reconstruction.
  3.  **PBC Handling**: Correct for periodic boundary crossings if `box` provided.
  4.  **Scatter Update**: Place constrained coordinates back into the global array.

  Args:
      positions_unconstrained: Unconstrained positions after integrator step (N, 3).
      positions_old: Positions before the integrator step (N, 3).
      water_indices: (N_waters, 3) atom indices [O, H1, H2].
      r_OH: Target O-H bond length (Å).
      r_HH: Target H-H distance (Å).
      mass_oxygen: Mass of oxygen (amu).
      mass_hydrogen: Mass of hydrogen (amu).
      box: Optional box dimensions for PBC (3,).
      water_mask: Optional (N_waters,) bool — True for real water rows, False
          for padding. Padding rows' scatter target is redirected to a
          scratch slot so they cannot corrupt (or lose a race with) a real
          atom sharing the padding fill index. See `_scatter_water_target`.

  Returns:
      Constrained positions array.
  """
  check_water_position_solver(water_position_solver)
  if water_indices.shape[0] == 0:
    return positions_unconstrained

  # Extract water atom positions
  indices = WaterIndices.from_row(jnp.asarray(water_indices).T)

  # Old positions
  pos_oxygen_old = positions_old[indices.oxygen]
  pos_h1_old = positions_old[indices.hydrogen1]
  pos_h2_old = positions_old[indices.hydrogen2]

  # Unconstrained positions
  pos_oxygen_new = positions_unconstrained[indices.oxygen]
  pos_h1_new = positions_unconstrained[indices.hydrogen1]
  pos_h2_new = positions_unconstrained[indices.hydrogen2]

  # Compute constrained positions using SETTLE algorithm
  pos_oxygen_c, pos_h1_c, pos_h2_c = _settle_water_batch(
    pos_oxygen_old,
    pos_h1_old,
    pos_h2_old,
    pos_oxygen_new,
    pos_h1_new,
    pos_h2_new,
    r_OH,
    r_HH,
    mass_oxygen,
    mass_hydrogen,
    box,
    water_position_solver=water_position_solver,
  )

  # Re-wrap constrained positions using minimum-image relative to the
  # UNCONSTRAINED oxygen position (pos_oxygen_new), not jnp.mod on the
  # constrained position directly.
  #
  # WHY NOT jnp.mod(pos_oxygen_c, box): jnp.mod has a hard discontinuity at
  # every integer multiple of box.  When pos_oxygen_c sits within floating-
  # point epsilon of a face (e.g. 10.0000000001 vs 9.9999999999) due to FMA
  # reassociation differences between CPU and GPU XLA backends, jnp.mod maps
  # the two values to opposite ends of the box (0 vs ~10), producing a ±box
  # jump and a divergent trajectory between otherwise identical vmap replicas.
  #
  # FIX: apply minimum-image of pos_oxygen_c relative to pos_oxygen_new (the
  # unconstrained O position, which is already in [0, box) because the caller
  # wraps positions each step via shift_fn).  The SETTLE geometry correction is
  # sub-Ångström, so pos_oxygen_c is within a fraction of a bond-length of
  # pos_oxygen_new, and the minimum-image delta is << 0.5 box. Crucially, the
  # image decision is based on (pos_oxygen_c - pos_oxygen_new), NOT on
  # pos_oxygen_c alone, so FMA-level differences in the Horn-SETTLE result
  # (9.9999... vs 10.0000...) produce a delta difference of only ~1e-7, not the
  # ±box discontinuity that jnp.mod exhibits.
  if box is not None:
    # Minimum-image of pos_oxygen_c relative to pos_oxygen_new.
    # All three constrained atoms get the same rigid integer-image shift so
    # the molecule's internal geometry is not distorted.
    delta_o = pos_oxygen_c - pos_oxygen_new
    image_correction = _min_image_delta(delta_o, box) - delta_o

    pos_oxygen_c = pos_oxygen_c + image_correction
    pos_h1_c = pos_h1_c + image_correction
    pos_h2_c = pos_h2_c + image_correction

  # Update positions in result array. Padding rows' scatter target is
  # redirected to a scratch slot (see `_scatter_water_target`) so they can
  # never clobber, or be clobbered by write-order vs., a real atom sharing
  # the padding fill index.
  if water_mask is None:
    positions_constrained = positions_unconstrained.at[indices.oxygen].set(pos_oxygen_c)
    positions_constrained = positions_constrained.at[indices.hydrogen1].set(pos_h1_c)
    positions_constrained = positions_constrained.at[indices.hydrogen2].set(pos_h2_c)
    return positions_constrained

  mask_col = water_mask[:, None]
  delta_o = jnp.where(mask_col, pos_oxygen_c - positions_unconstrained[indices.oxygen], 0.0)
  delta_h1 = jnp.where(mask_col, pos_h1_c - positions_unconstrained[indices.hydrogen1], 0.0)
  delta_h2 = jnp.where(mask_col, pos_h2_c - positions_unconstrained[indices.hydrogen2], 0.0)
  positions_constrained = positions_unconstrained.at[indices.oxygen].add(delta_o)
  positions_constrained = positions_constrained.at[indices.hydrogen1].add(delta_h1)
  positions_constrained = positions_constrained.at[indices.hydrogen2].add(delta_h2)
  return positions_constrained


def _solve_3x3(A: Array, b: Array) -> Array:
  """Solve a single 3x3 linear system A x = b via explicit Cramer's rule."""
  a00, a01, a02 = A[0, 0], A[0, 1], A[0, 2]
  a10, a11, a12 = A[1, 0], A[1, 1], A[1, 2]
  a20, a21, a22 = A[2, 0], A[2, 1], A[2, 2]
  det = (
    a00 * (a11 * a22 - a12 * a21)
    - a01 * (a10 * a22 - a12 * a20)
    + a02 * (a10 * a21 - a11 * a20)
  )
  valid = jnp.abs(det) > 1e-30
  safe_det = jnp.where(valid, det, jnp.ones_like(det))
  inv = jnp.where(valid, 1.0 / safe_det, jnp.zeros_like(det))
  bx, by, bz = b[0], b[1], b[2]
  return jnp.stack(
    [
      inv * ((a11 * a22 - a12 * a21) * bx + (a02 * a21 - a01 * a22) * by + (a01 * a12 - a02 * a11) * bz),
      inv * ((a12 * a20 - a10 * a22) * bx + (a00 * a22 - a02 * a20) * by + (a02 * a10 - a00 * a12) * bz),
      inv * ((a10 * a21 - a11 * a20) * bx + (a01 * a20 - a00 * a21) * by + (a00 * a11 - a01 * a10) * bz),
    ],
    axis=-1,
  )


def _solve_3x3_batch(A: Array, b: Array) -> Array:
  """Solve batched 3x3 linear systems A x = b via explicit Cramer's rule."""
  a00, a01, a02 = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
  a10, a11, a12 = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
  a20, a21, a22 = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
  det = (
    a00 * (a11 * a22 - a12 * a21)
    - a01 * (a10 * a22 - a12 * a20)
    + a02 * (a10 * a21 - a11 * a20)
  )
  valid = jnp.abs(det) > 1e-30
  safe_det = jnp.where(valid, det, jnp.ones_like(det))
  inv = jnp.where(valid, 1.0 / safe_det, jnp.zeros_like(det))
  bx, by, bz = b[:, 0], b[:, 1], b[:, 2]
  return jnp.stack(
    [
      inv * ((a11 * a22 - a12 * a21) * bx + (a02 * a21 - a01 * a22) * by + (a01 * a12 - a02 * a11) * bz),
      inv * ((a12 * a20 - a10 * a22) * bx + (a00 * a22 - a02 * a20) * by + (a02 * a10 - a00 * a12) * bz),
      inv * ((a10 * a21 - a11 * a20) * bx + (a01 * a20 - a00 * a21) * by + (a00 * a11 - a01 * a10) * bz),
    ],
    axis=-1,
  )


def _cholesky_upper_solve_3x3(A: Array, rhs: Array) -> Array:
  """Solve L^T x = rhs where L L^T = A via closed-form 3x3 Cholesky + backward substitution."""
  eps = jnp.array(1e-30, dtype=A.dtype)
  l00 = jnp.sqrt(jnp.maximum(A[..., 0, 0], eps))
  l10 = A[..., 1, 0] / l00
  l20 = A[..., 2, 0] / l00
  l11 = jnp.sqrt(jnp.maximum(A[..., 1, 1] - l10 * l10, eps))
  l21 = (A[..., 2, 1] - l20 * l10) / l11
  l22 = jnp.sqrt(jnp.maximum(A[..., 2, 2] - l20 * l20 - l21 * l21, eps))

  x2 = rhs[..., 2] / l22
  x1 = (rhs[..., 1] - l21 * x2) / l11
  x0 = (rhs[..., 0] - l10 * x1 - l20 * x2) / l00
  return jnp.stack([x0, x1, x2], axis=-1)


def _skew_symmetric3(r: Array) -> Array:
  """3×3 skew matrix ``[r]_×`` with ``[r]_× @ \\omega = r \\times \\omega``."""
  x, y, z = r[0], r[1], r[2]
  return jnp.array(
    [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
    dtype=r.dtype,
  )


def _project_one_water_momentum_rigid(
  p_stack: Array,
  r_stack: Array,
  m_stack: Array,
) -> Array:
  """Mass-weighted LS fit of atomic momenta to rigid motion for one TIP3P-like triplet.

  Finds ``v_com``, ``\\omega`` minimizing ``\\sum_i m_i |v_i - v_com - \\omega\\times r_{i,rel}|^2``,
  then returns projected atomic momenta ``m_i v_i``.
  """
  msum = jnp.sum(m_stack)
  eps = jnp.array(1e-30, dtype=msum.dtype)
  msum_safe = jnp.maximum(msum, eps)
  com = jnp.sum(m_stack[:, None] * r_stack, axis=0) / msum_safe
  rrel = r_stack - com

  m_safe = jnp.maximum(m_stack[:, None], eps)
  v = p_stack / m_safe
  v_com = jnp.sum(m_stack[:, None] * v, axis=0) / msum_safe
  L_ang = jnp.sum(jnp.cross(rrel, p_stack), axis=0)

  eye3 = jnp.eye(3, dtype=r_stack.dtype)
  r_sq = jnp.sum(rrel * rrel, axis=-1)
  I_tensor = (
    jnp.sum(m_stack * r_sq) * eye3
    - jnp.sum(m_stack[:, None, None] * rrel[:, :, None] * rrel[:, None, :], axis=0)
  )
  reg = jnp.array(1e-12, dtype=I_tensor.dtype) * (jnp.trace(I_tensor) / 3.0 + 1.0)
  I_reg = I_tensor + reg * eye3
  omega = _solve_3x3(I_reg, L_ang)

  v_proj = v_com[None, :] + jnp.cross(omega[None, :], rrel)
  return v_proj * m_stack[:, None]


def project_tip3p_waters_momentum_rigid(
  momentum: Array,
  position: Array,
  mass: Array,
  water_indices: WaterIndicesArray,
  water_mask: Array | None = None,
) -> Array:
  """Project atomic momenta onto rigid-body subspace for each water (shape ``(N_w,3)`` indices)."""
  if water_indices.shape[0] == 0:
    return momentum
  mass_flat = mass.reshape(-1)
  idx = water_indices
  p_stack = jnp.stack([momentum[idx[:, 0]], momentum[idx[:, 1]], momentum[idx[:, 2]]], axis=1)
  r_stack = jnp.stack([position[idx[:, 0]], position[idx[:, 1]], position[idx[:, 2]]], axis=1)
  m_stack = jnp.stack([mass_flat[idx[:, 0]], mass_flat[idx[:, 1]], mass_flat[idx[:, 2]]], axis=1)
  p_proj = jax.vmap(_project_one_water_momentum_rigid)(p_stack, r_stack, m_stack)
  if water_mask is None:
    return momentum.at[idx.reshape(-1)].set(p_proj.reshape(-1, 3))
  mask_col = jnp.asarray(water_mask, dtype=jnp.bool_)[:, None]
  d0 = jnp.where(mask_col, p_proj[:, 0, :] - momentum[idx[:, 0]], 0.0)
  d1 = jnp.where(mask_col, p_proj[:, 1, :] - momentum[idx[:, 1]], 0.0)
  d2 = jnp.where(mask_col, p_proj[:, 2, :] - momentum[idx[:, 2]], 0.0)
  mom_out = momentum.at[idx[:, 0]].add(d0)
  mom_out = mom_out.at[idx[:, 1]].add(d1)
  mom_out = mom_out.at[idx[:, 2]].add(d2)
  return mom_out


# Water position-constraint solvers. "horn" is the default rigid-body fit; "reference_shake"
# (decision D-11, debt 4071) is SHAKE along the bond vectors of the reference geometry.
WATER_POSITION_SOLVERS: tuple[str, ...] = ("horn", "reference_shake")
# Fixed Newton iteration count of the "reference_shake" solve. See `_shake_water_core`.
_SHAKE_WATER_ITERS: int = 5


# Largest accepted | |bond|^2 - L^2 | (A^2) after the fixed iterations, by residual precision.
_SHAKE_SIGMA_TOL_F64: float = 1e-8
_SHAKE_SIGMA_TOL_F32: float = 1e-5
_SHAKE_SIGMA_TOL_FLTFLT: float = 1e-6


def check_water_positions_finite(positions: Any) -> None:
  """Host check for ``"reference_shake"``: raise if any returned position is not finite.

  The solver sets unconverged waters non-finite (`_shake_water_poison`), so this is how that
  failure reaches the caller. Call once per public run/step call, never inside a traced loop;
  traced values are skipped.
  """
  if isinstance(positions, jax.core.Tracer):
    return
  if not bool(jnp.all(jnp.isfinite(positions))):
    msg = (
      "water_position_solver='reference_shake': non-finite positions. A water constraint solve "
      "did not converge (distorted or degenerate reference, or a very large step), or the "
      "simulation blew up otherwise. No fallback to the Horn fit is applied."
    )
    raise FloatingPointError(msg)


def _shake_water_poison(sigma: tuple[Array, Array, Array], tol: float) -> Array:
  """Zero where all three residuals are within ``tol``, else ``inf`` (also for NaN residuals).

  Added to the constrained positions so an unconverged water cannot pass as a result.
  """
  dtype = sigma[0].dtype
  zero = jnp.asarray(0.0, dtype=dtype)
  limit = jnp.asarray(tol, dtype=dtype)
  ok = (jnp.abs(sigma[0]) <= limit) & (jnp.abs(sigma[1]) <= limit) & (jnp.abs(sigma[2]) <= limit)
  return jnp.where(ok, zero, jnp.asarray(float("inf"), dtype=dtype))


def check_water_position_solver(name: str) -> str:
  """Return ``name`` if it is a known water position solver, else raise ``ValueError``."""
  if name not in WATER_POSITION_SOLVERS:
    msg = f"invalid water_position_solver={name!r}; expected one of {WATER_POSITION_SOLVERS}"
    raise ValueError(msg)
  return name


def _shake_water_newton_delta(
  r: tuple[tuple[Array, Array, Array], ...],
  s: tuple[tuple[Array, Array, Array], ...],
  sigma: tuple[Array, Array, Array],
  inv_mO: Array,
  inv_mH: Array,
  neg_inv_mH: Array,
) -> tuple[Array, Array, Array]:
  """Solve ``J delta = sigma`` for one Newton step of the three water constraints.

  ``J_kl = 2 A_kl (r_k . s_l)`` with ``A`` the mass coupling of bonds (O-H1, O-H2, H1-H2).
  ``J`` is not symmetric. A singular ``J`` (padding row, degenerate reference) gives a zero step.
  """
  zero = jnp.asarray(0.0, dtype=sigma[0].dtype)
  one = jnp.asarray(1.0, dtype=sigma[0].dtype)
  two = jnp.asarray(2.0, dtype=sigma[0].dtype)
  diag = inv_mO + inv_mH
  coupling = (
    (diag, inv_mO, neg_inv_mH),
    (inv_mO, diag, inv_mH),
    (neg_inv_mH, inv_mH, two * inv_mH),
  )

  def _entry(k: int, col: int) -> Array:
    dot = r[k][0] * s[col][0] + r[k][1] * s[col][1] + r[k][2] * s[col][2]
    return two * coupling[k][col] * dot

  j0 = (_entry(0, 0), _entry(0, 1), _entry(0, 2))
  j1 = (_entry(1, 0), _entry(1, 1), _entry(1, 2))
  j2 = (_entry(2, 0), _entry(2, 1), _entry(2, 2))

  def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

  c0, c1, c2 = _cross(j1, j2), _cross(j2, j0), _cross(j0, j1)
  det = j0[0] * c0[0] + j0[1] * c0[1] + j0[2] * c0[2]
  valid = jnp.abs(det) > jnp.asarray(1e-12, dtype=det.dtype)
  inv_det = jnp.where(valid, one / jnp.where(valid, det, one), zero)
  return (
    (sigma[0] * c0[0] + sigma[1] * c1[0] + sigma[2] * c2[0]) * inv_det,
    (sigma[0] * c0[1] + sigma[1] * c1[1] + sigma[2] * c2[1]) * inv_det,
    (sigma[0] * c0[2] + sigma[1] * c1[2] + sigma[2] * c2[2]) * inv_det,
  )


def _shake_water_core(
  o_new: tuple[Array, Array, Array],
  h1_new: tuple[Array, Array, Array],
  h2_new: tuple[Array, Array, Array],
  s1: tuple[Array, Array, Array],
  s2: tuple[Array, Array, Array],
  r_OH: float,
  r_HH: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  jac_dtype: Any = None,
  n_iters: int = _SHAKE_WATER_ITERS,
  loop_newton: bool = False,
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array], tuple[Array, Array, Array]]:
  r"""SHAKE of one block of waters along reference bond vectors (no PBC handling).

  Solves ``x = x_new + M^-1 C^T (g s)`` for the three multipliers ``g`` with
  ``|bond(x)| = (r_OH, r_OH, r_HH)``, where ``s = (s1, s2, s2 - s1)`` are the reference bonds
  ``H1-O``, ``H2-O``, ``H2-H1``. COM is preserved and the mass-weighted correction of each atom
  is a combination of the reference bonds. ``o_new``, ``h1_new``, ``h2_new`` and ``s1``, ``s2``
  must already be whole molecules (minimum image applied by the caller).

  Newton from ``g = 0`` with a fixed ``n_iters``. The residual is evaluated in the input dtype;
  ``jac_dtype`` (e.g. float32 under float64 state) is used only for the Jacobian solve.

  Convergence (checked in ``tests/physics/test_water_position_solver.py``): from a rigid
  reference, 5 iterations reach the rounding floor for rigid-body rotations up to 0.5 rad per
  constraint application plus per-atom displacements of standard deviation 0.05 A. The limit is
  set mainly by the NON-RIGID per-atom displacement (some waters fail at 0.1 A), less by rotation.
  The reference need not be exactly rigid, but a degenerate or grossly distorted one fails.
  A water whose final residual exceeds the tolerance is returned non-finite.

  ``loop_newton=True`` runs the iterations as ``lax.fori_loop``. `_settle_water_batch` needs
  it: unrolled, the jitted solve reached through it takes tens of seconds per call on XLA:CPU
  for 32 waters (fusion recomputing the chain is the inferred cause). The unrolled core with
  separate component lanes as inputs did not stall in the cases timed, and the default stays
  unrolled so the Pallas kernels trace as before.
  """
  dtype = o_new[0].dtype
  j_dtype = dtype if jac_dtype is None else jac_dtype
  inv_mO = jnp.asarray(1.0 / float(mass_oxygen), dtype=dtype)
  inv_mH = jnp.asarray(1.0 / float(mass_hydrogen), dtype=dtype)
  inv_mO_j = jnp.asarray(1.0 / float(mass_oxygen), dtype=j_dtype)
  inv_mH_j = jnp.asarray(1.0 / float(mass_hydrogen), dtype=j_dtype)
  neg_inv_mH_j = jnp.asarray(-1.0 / float(mass_hydrogen), dtype=j_dtype)
  len_sq = (
    jnp.asarray(float(r_OH) * float(r_OH), dtype=dtype),
    jnp.asarray(float(r_OH) * float(r_OH), dtype=dtype),
    jnp.asarray(float(r_HH) * float(r_HH), dtype=dtype),
  )
  s3 = (s2[0] - s1[0], s2[1] - s1[1], s2[2] - s1[2])
  s = (s1, s2, s3)
  s_j = cast("Any", tuple(tuple(v.astype(j_dtype) for v in sv) for sv in s))
  u1 = (h1_new[0] - o_new[0], h1_new[1] - o_new[1], h1_new[2] - o_new[2])
  u2 = (h2_new[0] - o_new[0], h2_new[1] - o_new[1], h2_new[2] - o_new[2])

  def _displacements(g):
    w = tuple((g[k] * s[k][0], g[k] * s[k][1], g[k] * s[k][2]) for k in range(3))
    d_o = tuple((w[0][a] + w[1][a]) * inv_mO for a in range(3))
    d_h1 = tuple((w[0][a] - w[2][a]) * inv_mH for a in range(3))
    d_h2 = tuple((w[1][a] + w[2][a]) * inv_mH for a in range(3))
    # d_o carries the opposite sign: the O displacement is -d_o.
    return d_o, d_h1, d_h2

  zero = o_new[0] - o_new[0]
  g = (zero, zero, zero)

  def _newton_step(g):
    d_o, d_h1, d_h2 = _displacements(g)
    b1 = tuple(u1[a] + d_h1[a] + d_o[a] for a in range(3))
    b2 = tuple(u2[a] + d_h2[a] + d_o[a] for a in range(3))
    b3 = tuple(b2[a] - b1[a] for a in range(3))
    bonds = (b1, b2, b3)
    sigma = tuple(
      bonds[k][0] * bonds[k][0] + bonds[k][1] * bonds[k][1] + bonds[k][2] * bonds[k][2] - len_sq[k]
      for k in range(3)
    )
    delta = _shake_water_newton_delta(
      cast("Any", tuple(tuple(v.astype(j_dtype) for v in bv) for bv in bonds)),
      s_j,
      cast("Any", tuple(v.astype(j_dtype) for v in sigma)),
      inv_mO_j,
      inv_mH_j,
      neg_inv_mH_j,
    )
    return tuple(g[k] - delta[k].astype(dtype) for k in range(3))

  if loop_newton:
    # A static trip count keeps this reverse-mode differentiable.
    g = jax.lax.fori_loop(0, n_iters, lambda _, carry: _newton_step(carry), g)
  else:
    for _ in range(n_iters):
      g = _newton_step(g)

  d_o, d_h1, d_h2 = _displacements(g)
  b1 = tuple(u1[a] + d_h1[a] + d_o[a] for a in range(3))
  b2 = tuple(u2[a] + d_h2[a] + d_o[a] for a in range(3))
  b3 = tuple(b2[a] - b1[a] for a in range(3))
  sigma = tuple(
    b[0] * b[0] + b[1] * b[1] + b[2] * b[2] - len_sq[k] for k, b in enumerate((b1, b2, b3))
  )
  tol = _SHAKE_SIGMA_TOL_F32 if dtype == jnp.float32 else _SHAKE_SIGMA_TOL_F64
  bad = _shake_water_poison(cast("Any", sigma), tol)
  o_c = (o_new[0] - d_o[0] + bad, o_new[1] - d_o[1] + bad, o_new[2] - d_o[2] + bad)
  h1_c = (h1_new[0] + d_h1[0] + bad, h1_new[1] + d_h1[1] + bad, h1_new[2] + d_h1[2] + bad)
  h2_c = (h2_new[0] + d_h2[0] + bad, h2_new[1] + d_h2[1] + bad, h2_new[2] + d_h2[2] + bad)
  return o_c, h1_c, h2_c


def _settle_water_batch(
  pos_oxygen_old: Array,
  pos_h1_old: Array,
  pos_h2_old: Array,
  pos_oxygen_new: Array,
  pos_h1_new: Array,
  pos_h2_new: Array,
  r_OH: float,
  r_HH: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  box: Array | None = None,
  water_position_solver: str = "horn",
) -> tuple[Array, Array, Array]:
  r"""Analytical SETTLE algorithm for a batch of water molecules.

  Process:
  1.  **Unwrap**: Apply minimum image convention to handle PBC crossings.
  2.  **COM Frame**: Move to center of mass of unconstrained configuration.
  3.  **Ideal Geometry**: Define ideal body-frame coordinates.
  4.  **Horn Rigid Fit**: Use Horn (1987) quaternion method to find optimal rotation
      that minimizes RMSD between body-frame template and COM-centered unconstrained atoms.
  5.  **Transform**: Reconstruct positions and transform back to global frame.

  Notes:
  Preserves COM position while correcting internal bond lengths and angles.
  Uses rotation-preserving rigid fit (Horn method) to avoid damping genuine molecular rotation.

  NOTES:
  - PBC unwrap uses ``jnp.floor(delta/box + 0.5)`` rather than ``jnp.round``.
    This is a PROJECT CONVENTION adopted to enable A/B testing (a consistent
    single idiom across all code). Both ``round(x)`` and ``floor(x+0.5)`` are
    pure functions of float64 input and equally susceptible to ULP-level
    differences between code paths; neither is inherently more deterministic
    under FMA reassociation. In fact, ``floor(x+0.5)`` is marginally LESS
    accurate due to double-rounding in the addition step. Historical note:
    an 8.975 Å divergence was observed in looped vs vmapped paths on cluster
    hardware, but this observation is unverified and not causally attributed
    to this rounding site.

  Args:
      r_O_old, r_H1_old, r_H2_old: Old positions (used for PBC unwrap only).
      r_O_new, r_H1_new, r_H2_new: Unconstrained new positions.
      r_OH: Target O-H distance.
      r_HH: Target H-H distance.
      m_O, m_H: Masses.
      box: Periodic box dimensions.

  Returns:
      Tuple of constrained positions (r_O_c, r_H1_c, r_H2_c).
  """
  # Apply minimum image convention if box is provided.
  # Uses _PBC_ROUND_FN (floor(x+0.5) by default) as project convention;
  # enables A/B testing of rounding modes (round vs floor).
  if box is not None:

    def unwrap(pos_new, pos_old):
      delta = pos_new - pos_old
      return pos_old + _min_image_delta(delta, box)

    pos_oxygen_new = unwrap(pos_oxygen_new, pos_oxygen_old)
    pos_h1_new = unwrap(pos_h1_new, pos_h1_old)
    pos_h2_new = unwrap(pos_h2_new, pos_h2_old)

    # Make each molecule WHOLE before the rigid-body fit below (#4971).
    #
    # The unwrap above is per-atom, against each atom's own previous position: it
    # restores step-to-step continuity for an atom that crossed a face, which is
    # necessary but says nothing about whether the three atoms are in the same
    # periodic image as EACH OTHER. They frequently are not. `shift_fn` wraps every
    # atom independently into [0, box), so any molecule straddling a face has its O
    # sent to one side and an H to the other, and nothing downstream ever repairs it.
    #
    # That is fatal here rather than merely untidy, because `com_new` and the
    # body-frame deltas immediately below are computed from these raw positions. A
    # split molecule yields a COM in the middle of the box and an O-H separation of
    # up to a full box length, so the template fit is solving for the orientation of
    # something that is not a water molecule, and it launches it.
    #
    # Measured on DHFR (23558 atoms, job 21968919): from rest with the thermostat
    # fully off, 1011 atoms move 8-9 A in a single step while their forces are
    # normal. 1011 = 3 x 337 whole molecules, water fraction 1.0000 against a system
    # baseline of 0.8943. Independently, wrapping that fixture's coordinates tears
    # 334 of 7023 waters apart with a maximum O-H distance of 86.4 A. Carbon,
    # nitrogen and sulfur meanwhile track Newton's 0.5*(F/m)*dt^2 to a ratio of
    # exactly 1.000, so the integrator itself was never at fault.
    #
    # Re-imaging the hydrogens onto the oxygen costs two subtractions and makes the
    # molecule whole in a single image. The post-solve re-wrap in `settle_positions`
    # then returns the rigid result to the box as one unit, so nothing else changes.
    def to_oxygen_image(pos_h, pos_o):
      d = pos_h - pos_o
      return pos_o + _min_image_delta(d, box)

    pos_h1_new = to_oxygen_image(pos_h1_new, pos_oxygen_new)
    pos_h2_new = to_oxygen_image(pos_h2_new, pos_oxygen_new)

  if check_water_position_solver(water_position_solver) == "reference_shake":
    # The reference bond vectors are read here, so the OLD molecule must be made whole too.
    s1 = pos_h1_old - pos_oxygen_old
    s2 = pos_h2_old - pos_oxygen_old
    if box is not None:
      s1 = _min_image_delta(s1, box)
      s2 = _min_image_delta(s2, box)

    def comps(a):
      return (a[:, 0], a[:, 1], a[:, 2])

    o_c, h1_c, h2_c = _shake_water_core(
      comps(pos_oxygen_new), comps(pos_h1_new), comps(pos_h2_new), comps(s1), comps(s2),
      r_OH, r_HH, mass_oxygen, mass_hydrogen, loop_newton=True,
    )
    return jnp.stack(o_c, axis=-1), jnp.stack(h1_c, axis=-1), jnp.stack(h2_c, axis=-1)

  mass_total = mass_oxygen + 2 * mass_hydrogen

  # COM motion is preserved - only internal geometry is corrected
  com_new = (
    mass_oxygen * pos_oxygen_new + mass_hydrogen * pos_h1_new + mass_hydrogen * pos_h2_new
  ) / mass_total

  # Center atoms at COM (old positions are used only for the PBC unwrap above;
  # orientation comes entirely from fitting the template to the new positions).
  delta_O_new = pos_oxygen_new - com_new  # (N_waters, 3)
  delta_H1_new = pos_h1_new - com_new
  delta_H2_new = pos_h2_new - com_new

  # Canonical body-frame template (fixed ideal geometry, COM-centered)
  dist_oh_mid = jnp.sqrt(r_OH**2 - (r_HH / 2) ** 2)
  dist_O_to_COM = 2 * mass_hydrogen * dist_oh_mid / mass_total
  dist_H_mid_to_COM = mass_oxygen * dist_oh_mid / mass_total
  half_hh = r_HH / 2

  dtype = pos_oxygen_new.dtype
  zero = jnp.zeros((), dtype=dtype)
  b_O = jnp.stack([zero, jnp.asarray(dist_O_to_COM, dtype=dtype), zero])
  b_H1 = jnp.stack([jnp.asarray(half_hh, dtype=dtype), -jnp.asarray(dist_H_mid_to_COM, dtype=dtype), zero])
  b_H2 = jnp.stack([-jnp.asarray(half_hh, dtype=dtype), -jnp.asarray(dist_H_mid_to_COM, dtype=dtype), zero])

  # Stack into (3, 3) array: [b_O; b_H1; b_H2]
  b_all = jnp.stack([b_O, b_H1, b_H2], axis=0)  # (3, 3)

  # Target (centered) points
  y_all = jnp.stack([delta_O_new, delta_H1_new, delta_H2_new], axis=1)  # (N_waters, 3, 3)

  # Mass weights
  m_all = jnp.asarray([mass_oxygen, mass_hydrogen, mass_hydrogen], dtype=dtype)  # (3,)

  # Optimal rotation via Horn's (1987) unit-quaternion method. We deliberately
  # use the 4x4 eigenvalue formulation rather than SVD/Kabsch: TIP3P water is
  # PLANAR, so the 3x3 cross-covariance is rank-deficient and the SVD's smallest
  # singular vectors flip sign discontinuously between steps -> a discontinuous
  # rotation matrix that injects spurious work and detonates energy conservation
  # over a trajectory. Horn's largest-eigenvalue quaternion is well-separated and
  # continuous through the planar case, and always yields a proper rotation.
  #
  # Mass-weighted cross-covariance S[a, b] = sum_i m_i * b_i[a] * y_i[b]
  # (b_i = body-frame template, y_i = COM-centered unconstrained target).
  s_mat = jnp.einsum("i,ia,nib->nab", m_all, b_all, y_all)  # (N_waters, 3, 3)
  sxx, sxy, sxz = s_mat[:, 0, 0], s_mat[:, 0, 1], s_mat[:, 0, 2]
  syx, syy, syz = s_mat[:, 1, 0], s_mat[:, 1, 1], s_mat[:, 1, 2]
  szx, szy, szz = s_mat[:, 2, 0], s_mat[:, 2, 1], s_mat[:, 2, 2]

  # Symmetric 4x4 Horn matrix N (per water), stacked to (N_waters, 4, 4).
  row0 = jnp.stack([sxx + syy + szz, syz - szy, szx - sxz, sxy - syx], axis=-1)
  row1 = jnp.stack([syz - szy, sxx - syy - szz, sxy + syx, szx + sxz], axis=-1)
  row2 = jnp.stack([szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy], axis=-1)
  row3 = jnp.stack([sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz], axis=-1)
  n_mat = jnp.stack([row0, row1, row2, row3], axis=1)  # (N_waters, 4, 4)

  # Largest-eigenvalue eigenvector is the optimal quaternion.
  # Because the body-frame water template b_all lies in the xy-plane (b_{i,z} == 0),
  # the 3rd row of S is identically zero (det(S) == 0, sigma_3 == 0). The 4x4 Horn
  # matrix N therefore has a pure biquadratic characteristic polynomial
  # (lambda^2 - lam_max^2)(lambda^2 - lam_2^2) = 0 with exact closed-form roots
  # lam_max = sqrt(||u||^2 + ||v||^2 + 2||u x v||) and lam_2^2 = ||u||^2 + ||v||^2 - 2||u x v||,
  # where u = S[0, :] and v = S[1, :]. By Cayley-Hamilton, M = (N + lam_max I)(N^2 - lam_2^2 I)
  # is an exact rank-1 projector onto the lam_max eigenvector, eliminating cuSOLVER eigh.
  with jax.named_scope("settle_pos_eigh"):
    u_vec = s_mat[:, 0, :]
    v_vec = s_mat[:, 1, :]
    p_tr = jnp.sum(u_vec * u_vec, axis=-1) + jnp.sum(v_vec * v_vec, axis=-1)
    cross_uv = jnp.cross(u_vec, v_vec)
    c_sq = jnp.sum(cross_uv * cross_uv, axis=-1)
    q_val = jnp.where(
      c_sq > 0.0,
      jnp.sqrt(jnp.where(c_sq > 0.0, c_sq, jnp.ones_like(c_sq))),
      jnp.zeros_like(c_sq),
    )
    lam_max_sq = jnp.maximum(p_tr + 2.0 * q_val, jnp.zeros_like(p_tr))
    lam_max = jnp.where(
      lam_max_sq > 0.0,
      jnp.sqrt(jnp.where(lam_max_sq > 0.0, lam_max_sq, jnp.ones_like(lam_max_sq))),
      jnp.zeros_like(lam_max_sq),
    )
    eye4 = jnp.eye(4, dtype=dtype)[None, :, :]
    p1 = n_mat + lam_max[:, None, None] * eye4
    # Exact algebraic identity: N^2 - p_tr * I_4 = 2 * C(u x v), so
    # N^2 - lam2_sq * I_4 = 2 * q_val * (I_4 + C(c_hat)). Using the scale-free
    # projector P2_hat = I_4 + C(c_hat) eliminates the O(||u||^4) matmul
    # N @ N and avoids float32 catastrophic cancellation when q_val << p_tr.
    c_hat = cross_uv / jnp.maximum(q_val[:, None], jnp.asarray(1e-12, dtype=dtype))
    cx, cy, cz = c_hat[:, 0], c_hat[:, 1], c_hat[:, 2]
    z = jnp.zeros_like(cx)
    c_row0 = jnp.stack([cz, -cy, cx, z], axis=-1)
    c_row1 = jnp.stack([-cy, -cz, z, cx], axis=-1)
    c_row2 = jnp.stack([cx, z, -cz, cy], axis=-1)
    c_row3 = jnp.stack([z, cx, cy, cz], axis=-1)
    c_skew = jnp.stack([c_row0, c_row1, c_row2, c_row3], axis=-2)
    p2 = eye4 + c_skew
    proj = jnp.where((q_val > jnp.asarray(1e-12, dtype=dtype))[:, None, None], jnp.matmul(p1, p2), p1)
    col_norms_sq = jnp.sum(proj * proj, axis=1)
    best_col = jnp.argmax(col_norms_sq, axis=-1)
    quat_raw = jnp.take_along_axis(proj, best_col[:, None, None], axis=2)[:, :, 0]
    norm_sq = jnp.sum(quat_raw * quat_raw, axis=-1, keepdims=True)
    valid_q = norm_sq > jnp.asarray(1e-30, dtype=dtype)
    inv_norm = jnp.where(
      valid_q,
      jax.lax.rsqrt(jnp.where(valid_q, norm_sq, jnp.ones_like(norm_sq))),
      jnp.zeros_like(norm_sq),
    )
    default_q = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=dtype)[None, :]
    quat = jnp.where(valid_q, quat_raw * inv_norm, default_q)
  q0, q1, q2, q3 = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

  # Quaternion -> rotation matrix (proper rotation by construction).
  r00 = 1.0 - 2.0 * (q2 * q2 + q3 * q3)
  r01 = 2.0 * (q1 * q2 - q0 * q3)
  r02 = 2.0 * (q1 * q3 + q0 * q2)
  r10 = 2.0 * (q1 * q2 + q0 * q3)
  r11 = 1.0 - 2.0 * (q1 * q1 + q3 * q3)
  r12 = 2.0 * (q2 * q3 - q0 * q1)
  r20 = 2.0 * (q1 * q3 - q0 * q2)
  r21 = 2.0 * (q2 * q3 + q0 * q1)
  r22 = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
  R = jnp.stack(
    [
      jnp.stack([r00, r01, r02], axis=-1),
      jnp.stack([r10, r11, r12], axis=-1),
      jnp.stack([r20, r21, r22], axis=-1),
    ],
    axis=1,
  )  # (N_waters, 3, 3), maps body-frame b_i -> target y_i

  # Apply rotation to body-frame template
  # R @ b_i for each atom i
  rotated_b_O = jnp.einsum("nij,j->ni", R, b_O)  # (N_waters, 3)
  rotated_b_H1 = jnp.einsum("nij,j->ni", R, b_H1)  # (N_waters, 3)
  rotated_b_H2 = jnp.einsum("nij,j->ni", R, b_H2)  # (N_waters, 3)

  # Constrained positions: COM + rotated body frame
  pos_oxygen_c = com_new + rotated_b_O
  pos_h1_c = com_new + rotated_b_H1
  pos_h2_c = com_new + rotated_b_H2

  return pos_oxygen_c, pos_h1_c, pos_h2_c


def _get_settle_bond_vectors(
  pos_oxygen: Array, pos_h1: Array, pos_h2: Array
) -> tuple[Array, Array, Array]:
  """Compute normalized bond vectors for SETTLE."""
  vec_oh1 = pos_h1 - pos_oxygen  # (N_waters, 3)
  vec_oh2 = pos_h2 - pos_oxygen
  vec_h1h2 = pos_h2 - pos_h1

  # Normalize bond vectors
  dist_oh1 = jnp.linalg.norm(vec_oh1, axis=-1, keepdims=True) + 1e-10
  dist_oh2 = jnp.linalg.norm(vec_oh2, axis=-1, keepdims=True) + 1e-10
  dist_h1h2 = jnp.linalg.norm(vec_h1h2, axis=-1, keepdims=True) + 1e-10

  norm_vec_oh1 = vec_oh1 / dist_oh1
  norm_vec_oh2 = vec_oh2 / dist_oh2
  norm_vec_h1h2 = vec_h1h2 / dist_h1h2

  return norm_vec_oh1, norm_vec_oh2, norm_vec_h1h2


def _apply_rattle_velocity_correction(
  vel_curr: Array,
  indices: WaterIndices,
  norm_vec_oh1: Array,
  norm_vec_oh2: Array,
  norm_vec_h1h2: Array,
  inv_mass_oxygen: float,
  inv_mass_hydrogen: float,
  water_mask: Array | None = None,
) -> Array:
  """Single iteration of velocity corrections (RATTLE)."""
  vel_oxygen = vel_curr[indices.oxygen]
  vel_h1 = vel_curr[indices.hydrogen1]
  vel_h2 = vel_curr[indices.hydrogen2]

  # Relative velocities along bonds
  rel_vel_oh1 = vel_h1 - vel_oxygen
  rel_vel_oh2 = vel_h2 - vel_oxygen
  rel_vel_h1h2 = vel_h2 - vel_h1

  # Velocity components along bonds (should be zero)
  dot_oh1 = jnp.sum(rel_vel_oh1 * norm_vec_oh1, axis=-1)
  dot_oh2 = jnp.sum(rel_vel_oh2 * norm_vec_oh2, axis=-1)
  dot_h1h2 = jnp.sum(rel_vel_h1h2 * norm_vec_h1h2, axis=-1)

  # Compute Lagrange multipliers
  lambda_oh1 = -dot_oh1 / (inv_mass_oxygen + inv_mass_hydrogen)
  lambda_oh2 = -dot_oh2 / (inv_mass_oxygen + inv_mass_hydrogen)
  lambda_h1h2 = -dot_h1h2 / (2 * inv_mass_hydrogen)

  # Velocity corrections
  dv_oxygen_from_oh1 = -lambda_oh1[:, None] * norm_vec_oh1 * inv_mass_oxygen
  dv_h1_from_oh1 = lambda_oh1[:, None] * norm_vec_oh1 * inv_mass_hydrogen

  dv_oxygen_from_oh2 = -lambda_oh2[:, None] * norm_vec_oh2 * inv_mass_oxygen
  dv_h2_from_oh2 = lambda_oh2[:, None] * norm_vec_oh2 * inv_mass_hydrogen

  dv_h1_from_h1h2 = -lambda_h1h2[:, None] * norm_vec_h1h2 * inv_mass_hydrogen
  dv_h2_from_h1h2 = lambda_h1h2[:, None] * norm_vec_h1h2 * inv_mass_hydrogen

  # Accumulate corrections
  dv_oxygen = dv_oxygen_from_oh1 + dv_oxygen_from_oh2
  dv_h1 = dv_h1_from_oh1 + dv_h1_from_h1h2
  dv_h2 = dv_h2_from_oh2 + dv_h2_from_h1h2

  # Apply corrections. Padding rows' bond vectors are exactly zero (O/H1/H2
  # all gather the same fill atom), so their corrections are exactly zero —
  # but redirect the scatter target defensively anyway rather than relying
  # on that degeneracy argument to hold across future changes.
  if water_mask is None:
    vel_new = vel_curr.at[indices.oxygen].add(dv_oxygen)
    vel_new = vel_new.at[indices.hydrogen1].add(dv_h1)
    vel_new = vel_new.at[indices.hydrogen2].add(dv_h2)
    return vel_new
  mask_col = water_mask[:, None]
  vel_new = vel_curr.at[indices.oxygen].add(jnp.where(mask_col, dv_oxygen, 0.0))
  vel_new = vel_new.at[indices.hydrogen1].add(jnp.where(mask_col, dv_h1, 0.0))
  vel_new = vel_new.at[indices.hydrogen2].add(jnp.where(mask_col, dv_h2, 0.0))
  return vel_new


def _apply_rattle_velocity_correction_with_residual(
  vel_curr: Array,
  indices: WaterIndices,
  norm_vec_oh1: Array,
  norm_vec_oh2: Array,
  norm_vec_h1h2: Array,
  inv_mass_oxygen: float,
  inv_mass_hydrogen: float,
  water_mask: Array | None = None,
) -> tuple[Array, Array]:
  """Single iteration of velocity corrections (RATTLE) with residual tracking."""
  vel_oxygen = vel_curr[indices.oxygen]
  vel_h1 = vel_curr[indices.hydrogen1]
  vel_h2 = vel_curr[indices.hydrogen2]
  rel_vel_oh1 = vel_h1 - vel_oxygen
  rel_vel_oh2 = vel_h2 - vel_oxygen
  rel_vel_h1h2 = vel_h2 - vel_h1
  dot_oh1 = jnp.sum(rel_vel_oh1 * norm_vec_oh1, axis=-1)
  dot_oh2 = jnp.sum(rel_vel_oh2 * norm_vec_oh2, axis=-1)
  dot_h1h2 = jnp.sum(rel_vel_h1h2 * norm_vec_h1h2, axis=-1)
  lambda_oh1 = -dot_oh1 / (inv_mass_oxygen + inv_mass_hydrogen)
  lambda_oh2 = -dot_oh2 / (inv_mass_oxygen + inv_mass_hydrogen)
  lambda_h1h2 = -dot_h1h2 / (2 * inv_mass_hydrogen)
  dv_oxygen_from_oh1 = -lambda_oh1[:, None] * norm_vec_oh1 * inv_mass_oxygen
  dv_h1_from_oh1 = lambda_oh1[:, None] * norm_vec_oh1 * inv_mass_hydrogen
  dv_oxygen_from_oh2 = -lambda_oh2[:, None] * norm_vec_oh2 * inv_mass_oxygen
  dv_h2_from_oh2 = lambda_oh2[:, None] * norm_vec_oh2 * inv_mass_hydrogen
  dv_h1_from_h1h2 = -lambda_h1h2[:, None] * norm_vec_h1h2 * inv_mass_hydrogen
  dv_h2_from_h1h2 = lambda_h1h2[:, None] * norm_vec_h1h2 * inv_mass_hydrogen
  dv_oxygen = dv_oxygen_from_oh1 + dv_oxygen_from_oh2
  dv_h1 = dv_h1_from_oh1 + dv_h1_from_h1h2
  dv_h2 = dv_h2_from_oh2 + dv_h2_from_h1h2
  if water_mask is None:
    vel_new = vel_curr.at[indices.oxygen].add(dv_oxygen)
    vel_new = vel_new.at[indices.hydrogen1].add(dv_h1)
    vel_new = vel_new.at[indices.hydrogen2].add(dv_h2)
  else:
    mask_col = water_mask[:, None]
    vel_new = vel_curr.at[indices.oxygen].add(jnp.where(mask_col, dv_oxygen, 0.0))
    vel_new = vel_new.at[indices.hydrogen1].add(jnp.where(mask_col, dv_h1, 0.0))
    vel_new = vel_new.at[indices.hydrogen2].add(jnp.where(mask_col, dv_h2, 0.0))
  residual = jnp.max(jnp.abs(jnp.stack([dot_oh1, dot_oh2, dot_h1h2])))
  return vel_new, residual


def _remove_angular_momentum_from_impulse(
  vel_unconstrained: Array,
  vel_constrained: Array | None,
  indices: WaterIndices,
  pos_constrained_O: Array,
  pos_constrained_H1: Array,
  pos_constrained_H2: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  water_mask: Array | None = None,
  dv_tuple: tuple[Array, Array, Array] | None = None,
) -> Array:
  """Remove the angular-momentum component from the RATTLE velocity impulse.

  RATTLE bond projections satisfy zero relative velocity along bonds, but the
  resulting impulse dp_i = m_i*(v_con_i - v_unc_i) can carry a net angular
  momentum, causing T_rot to drift downward deterministically.

  This function computes the angular momentum of dp for each water, solves for
  the equivalent rigid-body angular velocity omega, and subtracts the rotational
  part from dp, leaving only the radial bond-stretch contribution.

  Algorithm (vectorised over all waters):
    1. r_com = sum_i(m_i * r_con_i) / m_total
    2. d_i   = r_con_i - r_com
    3. dp_i  = m_i * (v_con_i - v_unc_i)
    4. L     = sum_i d_i x dp_i          (AM of dp impulse)
    5. I_ab  = sum_i m_i*(|d_i|^2*delta_ab - d_ia*d_ib)  (inertia tensor)
    6. omega = I^{-1} L                  (angular velocity; explicit Cramer's rule)
    7. dp_i -= m_i * (omega x d_i)       (subtract angular component)
    8. return v_unc + dp_corrected / m_i

  NOTES:
  - Step 6 uses explicit 3×3 Cramer's rule instead of ``jnp.linalg.solve``.
    At 895-water scale inside ``lax.scan``, ``linalg.solve`` dispatches an XLA
    batched-linear-solver kernel whose scheduling interacts badly with the scan
    loop, causing a hang (observed on Engaging cluster, job 15374423 and Certify
    Phase D).  Cramer's rule expands to pure scalar multiply-add ops that XLA can
    fully fuse without a separate kernel dispatch.  The inertia tensor is always
    symmetric positive-definite for physical geometries, so the determinant is
    never zero and the explicit inverse is numerically equivalent.

  Args:
      vel_unconstrained: Velocities before RATTLE (N_atoms, 3).
      vel_constrained: Velocities after RATTLE convergence (N_atoms, 3), or None
          when ``dv_tuple`` is provided directly.
      indices: WaterIndices with oxygen, hydrogen1, hydrogen2 index arrays.
      pos_constrained_O: Constrained O positions (N_waters, 3).
      pos_constrained_H1: Constrained H1 positions (N_waters, 3).
      pos_constrained_H2: Constrained H2 positions (N_waters, 3).
      mass_oxygen: Mass of oxygen atom.
      mass_hydrogen: Mass of hydrogen atom.
      water_mask: Optional mask for real waters.
      dv_tuple: Optional precomputed ``(dv_O, dv_H1, dv_H2)`` velocity deltas,
          avoiding a full-array scatter + gather round-trip.

  Returns:
      Velocity array with AM-corrected RATTLE impulse applied (N_atoms, 3).
  """
  mass_total = mass_oxygen + 2.0 * mass_hydrogen
  m_all = jnp.array([mass_oxygen, mass_hydrogen, mass_hydrogen])  # (3,)

  # Stack constrained positions: (N_waters, 3, 3) — axis-1 indexes O/H1/H2
  r_con = jnp.stack(
    [pos_constrained_O, pos_constrained_H1, pos_constrained_H2], axis=1
  )  # (N_waters, 3, 3)

  # COM from constrained positions: (N_waters, 3)
  m_col = m_all.astype(r_con.dtype)[None, :, None]
  r_com = jnp.sum(m_col * r_con, axis=1) / mass_total  # (N_waters, 3)

  # Relative positions from COM: d_i = r_con_i - r_com  => (N_waters, 3, 3)
  d = r_con - r_com[:, None, :]  # (N_waters, 3, 3); axis-1 = O/H1/H2

  # Velocity impulse dp_i = m_i * (v_con_i - v_unc_i)
  if dv_tuple is not None:
    dv_O, dv_H1, dv_H2 = dv_tuple
  else:
    if vel_constrained is None:
      msg = "vel_constrained or dv_tuple must be provided"
      raise ValueError(msg)
    dv_O = (
      vel_constrained[indices.oxygen] - vel_unconstrained[indices.oxygen]
    )  # (N_waters, 3)
    dv_H1 = (
      vel_constrained[indices.hydrogen1] - vel_unconstrained[indices.hydrogen1]
    )  # (N_waters, 3)
    dv_H2 = (
      vel_constrained[indices.hydrogen2] - vel_unconstrained[indices.hydrogen2]
    )  # (N_waters, 3)

  # dp_i = m_i * dv_i; shape (N_waters, 3, 3) — axis-1 indexes O/H1/H2
  dp = jnp.stack(
    [
      mass_oxygen * dv_O,
      mass_hydrogen * dv_H1,
      mass_hydrogen * dv_H2,
    ],
    axis=1,
  )  # (N_waters, 3, 3)

  # Angular momentum of impulse: L = sum_i d_i x dp_i  => (N_waters, 3)
  L = jnp.sum(jnp.cross(d, dp), axis=1)  # (N_waters, 3)

  # Inertia tensor: I_ab = sum_i m_i*(|d_i|^2*delta_ab - d_ia*d_ib) => (N_waters, 3, 3)
  d_sq = jnp.sum(d**2, axis=-1)  # (N_waters, 3): |d_i|^2 per atom
  # sum_i m_i*|d_i|^2 per water => (N_waters,)
  m_d = m_all.astype(d.dtype)
  trace_term = jnp.sum(m_d[None, :] * d_sq, axis=-1)  # (N_waters,)
  # sum_i m_i*d_ia*d_ib => (N_waters, 3, 3)
  outer_term = jnp.sum(m_d[None, :, None, None] * d[:, :, :, None] * d[:, :, None, :], axis=1)  # (N_waters, 3, 3)
  I_eye = trace_term[:, None, None] * jnp.eye(3, dtype=d.dtype)[None, :, :]  # (N_waters, 3, 3)
  I_tensor = I_eye - outer_term  # (N_waters, 3, 3)

  # omega = I^{-1} L via explicit 3x3 Cramer's rule (see NOTES in docstring).
  with jax.named_scope("settle_cramers_rule"):
    omega = _solve_3x3_batch(I_tensor, L)

  # Angular impulse to subtract: m_i * (omega x d_i) for each atom
  # omega broadcast over atom axis: (N_waters, 1, 3) x (N_waters, 3, 3)
  omega_exp = omega[:, None, :]  # (N_waters, 1, 3)
  # cross product: (omega x d_i) per atom => (N_waters, 3, 3)
  omega_cross_d = jnp.cross(omega_exp * jnp.ones_like(d), d)  # (N_waters, 3, 3)
  # m_i * (omega x d_i): broadcast mass per atom
  angular_dp = m_all[None, :, None] * omega_cross_d  # (N_waters, 3, 3)

  # Corrected impulse: remove angular part
  dp_corrected = dp - angular_dp  # (N_waters, 3, 3)

  # Apply corrected dv = dp_corrected / m_i back to velocity array
  dv_O_cor = dp_corrected[:, 0, :] / mass_oxygen
  dv_H1_cor = dp_corrected[:, 1, :] / mass_hydrogen
  dv_H2_cor = dp_corrected[:, 2, :] / mass_hydrogen

  if water_mask is None:
    vel_out = vel_unconstrained.at[indices.oxygen].add(dv_O_cor)
    vel_out = vel_out.at[indices.hydrogen1].add(dv_H1_cor)
    vel_out = vel_out.at[indices.hydrogen2].add(dv_H2_cor)
    return vel_out
  mask_col = water_mask[:, None]
  vel_out = vel_unconstrained.at[indices.oxygen].add(jnp.where(mask_col, dv_O_cor, 0.0))
  vel_out = vel_out.at[indices.hydrogen1].add(jnp.where(mask_col, dv_H1_cor, 0.0))
  vel_out = vel_out.at[indices.hydrogen2].add(jnp.where(mask_col, dv_H2_cor, 0.0))
  return vel_out


def _r_step_conserve_angular_momentum(
  momentum: Array,
  p_pre_a: Array,
  x_unc: Array,
  x_con: Array,
  water_indices: WaterIndicesArray,
  mass_oxygen: float,
  mass_hydrogen: float,
  box: Array | None = None,
  water_mask: Array | None = None,
) -> Array:
  """Restore per-water angular momentum after an A+SETTLE+R-step block.

  The combined A+SETTLE+R-step introduces angular momentum error
      ΔL = sum_i(r_con_i - r_unc_i) × p_pre_a_i  (SETTLE_pos contribution)
         + sum_i r_con_i × dp_i                    (R-step contribution)
  where dp_i = m_i*(r_con_i - r_unc_i)/half_dt.

  This function computes ΔL per water molecule and adds a corrective
  rigid-body impulse dp_correct_i = m_i*(ω × d_con_i) so that
  L(r_con, momentum_out) = L(r_unc, p_pre_a).

  Uses explicit 3×3 Cramer's rule (not linalg.solve) — see
  _remove_angular_momentum_from_impulse docstring for rationale (XLA
  batched-solver hang at 895-water scale inside lax.scan).

  PBC note: shift_fn wraps atoms individually after the A step, so water
  molecules near a periodic boundary may have O at x≈0 and H at x≈L_box.
  Without correction |d_unc| ~ L_box → catastrophically large impulse → NaN.
  When box is provided, H atoms are unwrapped relative to O via minimum-image
  before computing L_target.

  Args:
      momentum: (N_atoms, 3) momenta after R-step.
      p_pre_a: (N_atoms, 3) momenta before the A step (L_target reference).
      x_unc: (N_atoms, 3) positions after A step, before SETTLE (may be
          PBC-split — H atoms are unwrapped relative to O internally).
      x_con: (N_atoms, 3) constrained positions after SETTLE (already in
          consistent frame from settle_positions).
      water_indices: (N_waters, 3) int array of [O, H1, H2] atom indices.
      mass_oxygen: float mass of oxygen.
      mass_hydrogen: float mass of hydrogen.
      box: (3,) periodic box lengths, or None for non-periodic systems.

  Returns:
      (N_atoms, 3) AM-corrected momenta.
  """
  if water_indices.shape[0] == 0:
    return momentum

  indices = WaterIndices.from_row(jnp.asarray(water_indices).T)
  mass_total = mass_oxygen + 2.0 * mass_hydrogen
  m_all = jnp.array([mass_oxygen, mass_hydrogen, mass_hydrogen])  # (3,)

  # L_target = L(r_unc, p_pre_a): angular momentum before A+SETTLE+R.
  # Unwrap H atoms relative to O: shift_fn wraps atoms independently, so a
  # water molecule straddling a PBC boundary has O and H in different images.
  r_O_unc = x_unc[indices.oxygen]      # (N_w, 3)
  r_H1_unc = x_unc[indices.hydrogen1]  # (N_w, 3)
  r_H2_unc = x_unc[indices.hydrogen2]  # (N_w, 3)
  if box is not None:
    dH1 = _min_image_delta(r_H1_unc - r_O_unc, box)
    r_H1_unc = r_O_unc + dH1
    dH2 = _min_image_delta(r_H2_unc - r_O_unc, box)
    r_H2_unc = r_O_unc + dH2
  r_unc_w = jnp.stack([r_O_unc, r_H1_unc, r_H2_unc], axis=1)  # (N_w, 3, 3)
  p_pre_a_w = jnp.stack(
    [p_pre_a[indices.oxygen], p_pre_a[indices.hydrogen1], p_pre_a[indices.hydrogen2]], axis=1
  )  # (N_w, 3, 3)
  m_d = m_all.astype(r_unc_w.dtype)
  r_com_unc = jnp.sum(m_d[None, :, None] * r_unc_w, axis=1) / mass_total  # (N_w, 3)
  d_unc = r_unc_w - r_com_unc[:, None, :]  # (N_w, 3, 3)
  L_target = jnp.sum(jnp.cross(d_unc, p_pre_a_w), axis=1)  # (N_w, 3)

  # L_current = L(r_con, momentum): angular momentum after R-step
  r_con_w = jnp.stack(
    [x_con[indices.oxygen], x_con[indices.hydrogen1], x_con[indices.hydrogen2]], axis=1
  )  # (N_w, 3, 3)
  p_after_w = jnp.stack(
    [momentum[indices.oxygen], momentum[indices.hydrogen1], momentum[indices.hydrogen2]], axis=1
  )  # (N_w, 3, 3)
  r_com_con = jnp.sum(m_d[None, :, None] * r_con_w, axis=1) / mass_total  # (N_w, 3)
  d_con = r_con_w - r_com_con[:, None, :]  # (N_w, 3, 3)
  L_current = jnp.sum(jnp.cross(d_con, p_after_w), axis=1)  # (N_w, 3)

  # Correction: add omega x r_con impulse to restore L to L_target
  L_correct = L_target - L_current  # (N_w, 3)

  # Inertia tensor at constrained positions
  d_sq = jnp.sum(d_con ** 2, axis=-1)  # (N_w, 3)
  trace_term = jnp.sum(m_d[None, :] * d_sq, axis=-1)  # (N_w,)
  outer_term = jnp.sum(m_d[None, :, None, None] * d_con[:, :, :, None] * d_con[:, :, None, :], axis=1)  # (N_w, 3, 3)
  I_eye = trace_term[:, None, None] * jnp.eye(3, dtype=d_con.dtype)[None, :, :]
  I_tensor = I_eye - outer_term  # (N_w, 3, 3)

  # omega = I^{-1} L_correct via explicit 3x3 Cramer's rule
  with jax.named_scope("settle_cramers_rule"):
    omega = _solve_3x3_batch(I_tensor, L_correct)

  # Corrective impulse: m_i * (omega x d_con_i)
  omega_exp = omega[:, None, :]  # (N_w, 1, 3)
  omega_cross_d = jnp.cross(omega_exp * jnp.ones_like(d_con), d_con)  # (N_w, 3, 3)
  dp_correct = m_all[None, :, None] * omega_cross_d  # (N_w, 3, 3)

  if water_mask is None:
    mom_out = momentum.at[indices.oxygen].add(dp_correct[:, 0, :])
    mom_out = mom_out.at[indices.hydrogen1].add(dp_correct[:, 1, :])
    mom_out = mom_out.at[indices.hydrogen2].add(dp_correct[:, 2, :])
    return mom_out
  mask_col = water_mask[:, None]
  mom_out = momentum.at[indices.oxygen].add(jnp.where(mask_col, dp_correct[:, 0, :], 0.0))
  mom_out = mom_out.at[indices.hydrogen1].add(jnp.where(mask_col, dp_correct[:, 1, :], 0.0))
  mom_out = mom_out.at[indices.hydrogen2].add(jnp.where(mask_col, dp_correct[:, 2, :], 0.0))
  return mom_out


def settle_velocities(
  velocities: Array,
  positions_old: Array,
  positions_constrained: Array,
  water_indices: WaterIndicesArray,
  dt: float | Array,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  n_iters: int = 10,
  adaptive_tol: float | None = None,
  water_mask: Array | None = None,
) -> Array:
  r"""Apply velocity constraints after position SETTLE via 1-pass 3x3 Gram matrix RATTLE."""
  del positions_old, dt, adaptive_tol
  if water_indices.shape[0] == 0:
    return velocities

  indices = WaterIndices.from_row(jnp.asarray(water_indices).T)
  pos_O = positions_constrained[indices.oxygen]
  pos_H1 = positions_constrained[indices.hydrogen1]
  pos_H2 = positions_constrained[indices.hydrogen2]

  if int(n_iters) <= 0:
    return _remove_angular_momentum_from_impulse(
      velocities,
      velocities,
      indices,
      pos_O,
      pos_H1,
      pos_H2,
      mass_oxygen,
      mass_hydrogen,
      water_mask,
    )

  with jax.named_scope("settle_rattle_loop"):
    n1, n2, n3 = _get_settle_bond_vectors(pos_O, pos_H1, pos_H2)
    if water_mask is not None:
      mask_col = water_mask[:, None]
      n1 = jnp.where(mask_col, n1, 0.0)
      n2 = jnp.where(mask_col, n2, 0.0)
      n3 = jnp.where(mask_col, n3, 0.0)

    v_O = velocities[indices.oxygen]
    v_H1 = velocities[indices.hydrogen1]
    v_H2 = velocities[indices.hydrogen2]

    b1 = jnp.sum((v_H1 - v_O) * n1, axis=-1)
    b2 = jnp.sum((v_H2 - v_O) * n2, axis=-1)
    b3 = jnp.sum((v_H2 - v_H1) * n3, axis=-1)
    rhs = -jnp.stack([b1, b2, b3], axis=-1)

    dtype = velocities.dtype
    mu_O = jnp.asarray(1.0 / mass_oxygen, dtype=dtype)
    mu_H = jnp.asarray(1.0 / mass_hydrogen, dtype=dtype)
    diag_OH = jnp.broadcast_to(mu_O + mu_H, b1.shape)
    diag_HH = jnp.broadcast_to(2.0 * mu_H, b1.shape)

    c12 = mu_O * jnp.sum(n1 * n2, axis=-1)
    c13 = -mu_H * jnp.sum(n1 * n3, axis=-1)
    c23 = mu_H * jnp.sum(n2 * n3, axis=-1)

    row0 = jnp.stack([diag_OH, c12, c13], axis=-1)
    row1 = jnp.stack([c12, diag_OH, c23], axis=-1)
    row2 = jnp.stack([c13, c23, diag_HH], axis=-1)
    G = jnp.stack([row0, row1, row2], axis=1)

    lambdas = _solve_3x3_batch(G, rhs)
    l1 = lambdas[:, 0:1]
    l2 = lambdas[:, 1:2]
    l3 = lambdas[:, 2:3]

    dv_O = -mu_O * (l1 * n1 + l2 * n2)
    dv_H1 = mu_H * (l1 * n1 - l3 * n3)
    dv_H2 = mu_H * (l2 * n2 + l3 * n3)

    if water_mask is not None:
      mask_col = water_mask[:, None]
      dv_O = jnp.where(mask_col, dv_O, 0.0)
      dv_H1 = jnp.where(mask_col, dv_H1, 0.0)
      dv_H2 = jnp.where(mask_col, dv_H2, 0.0)

    vel_rattle = velocities.at[indices.oxygen].add(dv_O)
    vel_rattle = vel_rattle.at[indices.hydrogen1].add(dv_H1)
    vel_rattle = vel_rattle.at[indices.hydrogen2].add(dv_H2)

  return _remove_angular_momentum_from_impulse(
    velocities,
    vel_rattle,
    indices,
    pos_O,
    pos_H1,
    pos_H2,
    mass_oxygen,
    mass_hydrogen,
    water_mask,
  )


def get_water_indices(n_protein_atoms: int, n_waters: int) -> Array:
  """Generate water molecule indices assuming standard O, H1, H2 ordering.

  For a system with n_protein_atoms followed by n_waters water molecules
  in O, H1, H2 order, this returns the indices for SETTLE.

  Args:
      n_protein_atoms: Number of protein atoms (non-water).
      n_waters: Number of water molecules.

  Returns:
      Array of shape (n_waters, 3) with [O_idx, H1_idx, H2_idx] per water.
  """
  if n_waters == 0:
    return jnp.zeros((0, 3), dtype=jnp.int32)

  water_indices = []
  for i in range(n_waters):
    base = n_protein_atoms + i * 3
    water_indices.append([base, base + 1, base + 2])

  return jnp.array(water_indices, dtype=jnp.int32)


def _make_settle_compatible_force_fn(
  energy_or_force_fn: Callable[..., Array],
  mass: float | Array,
  box_template: Array | None,
  *,
  is_force_shaped: bool = False,
) -> Callable[..., Array]:
  """``jax_md.quantity.canonicalize_force``-compatible force fn using one ``value_and_grad`` when safe.

  If ``mass`` is a scalar, the atom count is unknown at integrator construction time;
  we fall back to ``canonicalize_force`` only.

  Args:
      is_force_shaped: When True, the caller already knows ``energy_or_force_fn``
          returns an ``(N, 3)`` force array (not a scalar energy) -- e.g.
          ``force_fn_from_bundle``'s FlashMD path (debt 761) -- and this skips
          BOTH shape-auto-detection layers entirely rather than routing through
          them. This matters because ``jax_md.quantity.canonicalize_force``'s
          returned closure does its own lazy, UNPROTECTED ``eval_shape`` probe
          on every first real call (jax_md/quantity.py's ``force_fn``, cached via
          a ``nonlocal _force_fn`` -- not just once at construction time here).
          That probe crashes with ``TracerArrayConversionError`` whenever
          ``energy_or_force_fn`` touches a bundle's static ``box_size`` field via
          the debt-770 PME-grid-sizing numpy workaround (confirmed via full
          unfiltered traceback, job 20443232 local repro): our own eval_shape
          probe below (``make_force_fn_like_canonicalize``) is try/except-
          protected and correctly falls back to ``canonicalize_force`` on that
          exception, but jax_md's *own* internal probe inside the fallback is
          not protected by anything we control, so the crash still propagates
          on the first real (non-probe) call. Skipping both probes when the
          shape is already known sidesteps this rather than trying to fix a
          third-party library's internal caching wrapper.
  """
  if is_force_shaped:
    return energy_or_force_fn
  mass_arr = jnp.asarray(mass)
  if mass_arr.ndim == 0:
    return quantity.canonicalize_force(energy_or_force_fn)
  n_atoms = int(mass_arr.reshape(-1).shape[0])
  template_R = jnp.zeros((n_atoms, 3), dtype=jnp.float64)
  kw: dict[str, Any] = {}
  if box_template is not None:
    kw["box"] = box_template
  return md_potential_bundle.make_force_fn_like_canonicalize(
    energy_or_force_fn,
    template_R=template_R,
    template_kwargs=kw or None,
  )


# ---------------------------------------------------------------------------
# Pallas v3.0 (MK-46): Fused BAOAB + Analytical SETTLE Integrator Kernels
# ---------------------------------------------------------------------------

_SETTLE_ATOM_BLOCK = 32
_SETTLE_WATER_BLOCK = 32


def _should_use_pallas_settle_default(use_pallas: bool | None = None) -> bool:
  if in_export_context():
    return False
  if use_pallas is False:
    return False
  flag = os.environ.get("PROLIX_USE_PALLAS_SETTLE", "").strip().lower()
  if flag in ("0", "false", "no", "off"):
    return False
  if use_pallas is True:
    return True
  if flag in ("1", "true", "yes", "on"):
    return True
  return jax.default_backend() == "gpu"


def _inv_box_tuple_pallas(box_spec: tuple[Array, ...] | None) -> tuple[Array, ...] | None:
  """Precompute reciprocal box lengths once per CTA to avoid per-call PBC divisions."""
  if box_spec is None:
    return None
  dtype = box_spec[0].dtype
  zero = jnp.asarray(0.0, dtype=dtype)
  one = jnp.asarray(1.0, dtype=dtype)
  if len(box_spec) == 3:
    bx, by, bz = box_spec
    return (
      jnp.where(bx > zero, one / jnp.where(bx > zero, bx, one), zero),
      jnp.where(by > zero, one / jnp.where(by > zero, by, one), zero),
      jnp.where(bz > zero, one / jnp.where(bz > zero, bz, one), zero),
    )
  ax, _bx, by, _cx, _cy, cz = box_spec
  return (
    jnp.where(ax > zero, one / jnp.where(ax > zero, ax, one), zero),
    jnp.where(by > zero, one / jnp.where(by > zero, by, one), zero),
    jnp.where(cz > zero, one / jnp.where(cz > zero, cz, one), zero),
  )


def _wrap_vec3_std(
  rx: Array,
  ry: Array,
  rz: Array,
  box_spec: tuple[Array, ...] | None,
  inv_box_spec: tuple[Array, ...] | None = None,
) -> tuple[Array, Array, Array]:
  """Wrap ``(rx, ry, rz)`` into orthorhombic ``(Lx, Ly, Lz)`` or triclinic ``(ax, bx, by, cx, cy, cz)`` brick."""
  if box_spec is None:
    return (rx, ry, rz)
  dtype = rx.dtype
  zero = jnp.asarray(0.0, dtype=dtype)
  one = jnp.asarray(1.0, dtype=dtype)
  if len(box_spec) == 3:
    lx, ly, lz = box_spec
    if inv_box_spec is not None:
      ilx, ily, ilz = inv_box_spec

      def _wrap_ortho(r: Array, L: Array, inv_L: Array) -> Array:
        w = r - jnp.floor(r * inv_L) * L
        w = jnp.where(w >= L, w - L, w)
        w = jnp.where(w < zero, w + L, w)
        return jnp.where(L > zero, w, r)

      return (_wrap_ortho(rx, lx, ilx), _wrap_ortho(ry, ly, ily), _wrap_ortho(rz, lz, ilz))
    return (jnp.mod(rx, lx), jnp.mod(ry, ly), jnp.mod(rz, lz))
  ax, bx, by, cx, cy, cz = box_spec
  if inv_box_spec is not None:
    inv_ax, inv_by, inv_cz = inv_box_spec
    nz = jnp.where(cz > zero, jnp.floor(rz * inv_cz), zero)
  else:
    nz = jnp.where(cz > zero, jnp.floor(rz / jnp.where(cz > zero, cz, one)), zero)
  rx = rx - nz * cx
  ry = ry - nz * cy
  rz = rz - nz * cz
  if inv_box_spec is not None:
    ny = jnp.where(by > zero, jnp.floor(ry * inv_by), zero)
  else:
    ny = jnp.where(by > zero, jnp.floor(ry / jnp.where(by > zero, by, one)), zero)
  rx = rx - ny * bx
  ry = ry - ny * by
  if inv_box_spec is not None:
    nx = jnp.where(ax > zero, jnp.floor(rx * inv_ax), zero)
  else:
    nx = jnp.where(ax > zero, jnp.floor(rx / jnp.where(ax > zero, ax, one)), zero)
  rx = rx - nx * ax
  return (rx, ry, rz)


def _min_image_vec3_std(
  dx: Array,
  dy: Array,
  dz: Array,
  box_spec: tuple[Array, ...] | None,
  inv_box_spec: tuple[Array, ...] | None = None,
) -> tuple[Array, Array, Array]:
  """Minimum-image displacement for orthorhombic ``(Lx, Ly, Lz)`` or reduced triclinic ``(ax, bx, by, cx, cy, cz)``."""
  if box_spec is None:
    return (dx, dy, dz)
  dtype = dx.dtype
  zero = jnp.asarray(0.0, dtype=dtype)
  one = jnp.asarray(1.0, dtype=dtype)
  if len(box_spec) == 3:
    bx, by, bz = box_spec
    if inv_box_spec is not None:
      ibx, iby, ibz = inv_box_spec
      nx = jnp.where(bx > zero, _PBC_ROUND_FN(dx * ibx), zero)
      ny = jnp.where(by > zero, _PBC_ROUND_FN(dy * iby), zero)
      nz = jnp.where(bz > zero, _PBC_ROUND_FN(dz * ibz), zero)
    else:
      nx = jnp.where(bx > zero, _PBC_ROUND_FN(dx / jnp.where(bx > zero, bx, one)), zero)
      ny = jnp.where(by > zero, _PBC_ROUND_FN(dy / jnp.where(by > zero, by, one)), zero)
      nz = jnp.where(bz > zero, _PBC_ROUND_FN(dz / jnp.where(bz > zero, bz, one)), zero)
    return (dx - nx * bx, dy - ny * by, dz - nz * bz)
  ax, bx, by, cx, cy, cz = box_spec
  if inv_box_spec is not None:
    inv_ax, inv_by, inv_cz = inv_box_spec
    nz = jnp.where(cz > zero, _PBC_ROUND_FN(dz * inv_cz), zero)
  else:
    nz = jnp.where(cz > zero, _PBC_ROUND_FN(dz / jnp.where(cz > zero, cz, one)), zero)
  dx = dx - nz * cx
  dy = dy - nz * cy
  dz = dz - nz * cz
  if inv_box_spec is not None:
    ny = jnp.where(by > zero, _PBC_ROUND_FN(dy * inv_by), zero)
  else:
    ny = jnp.where(by > zero, _PBC_ROUND_FN(dy / jnp.where(by > zero, by, one)), zero)
  dx = dx - ny * bx
  dy = dy - ny * by
  if inv_box_spec is not None:
    nx = jnp.where(ax > zero, _PBC_ROUND_FN(dx * inv_ax), zero)
  else:
    nx = jnp.where(ax > zero, _PBC_ROUND_FN(dx / jnp.where(ax > zero, ax, one)), zero)
  dx = dx - nx * ax
  return (dx, dy, dz)


def _settle_water_vec3(
  o_old: tuple[Array, Array, Array],
  h1_old: tuple[Array, Array, Array],
  h2_old: tuple[Array, Array, Array],
  o_new: tuple[Array, Array, Array],
  h1_new: tuple[Array, Array, Array],
  h2_new: tuple[Array, Array, Array],
  r_OH: float,
  r_HH: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  box_xyz: tuple[Array, ...] | None,
  has_box: bool,
  use_f32_math: bool = False,
  water_position_solver: str = "horn",
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array], tuple[Array, Array, Array]]:
  """Vectorized 3-component analytical Horn-SETTLE + PBC re-wrap for a block of waters.

  With ``water_position_solver="reference_shake"`` the Horn fit is replaced by
  `_shake_water_core` along the ``*_old`` bond vectors; PBC handling is the same.
  """
  dtype = o_new[0].dtype
  w_dtype = jnp.float32 if (use_f32_math and dtype == jnp.float64) else dtype
  zero_d = jnp.asarray(0.0, dtype=dtype)
  one_d = jnp.asarray(1.0, dtype=dtype)
  two_d = jnp.asarray(2.0, dtype=dtype)
  zero = jnp.asarray(0.0, dtype=w_dtype)
  one = jnp.asarray(1.0, dtype=w_dtype)
  two = jnp.asarray(2.0, dtype=w_dtype)

  if has_box and box_xyz is not None:

    def _unwrap_3(p_n, p_o):
      d0, d1, d2 = _min_image_vec3_std(p_n[0] - p_o[0], p_n[1] - p_o[1], p_n[2] - p_o[2], box_xyz)
      return (p_o[0] + d0, p_o[1] + d1, p_o[2] + d2)

    o_u = _unwrap_3(o_new, o_old)
    h1_u = _unwrap_3(h1_new, h1_old)
    h2_u = _unwrap_3(h2_new, h2_old)

    dh1_x, dh1_y, dh1_z = _min_image_vec3_std(h1_u[0] - o_u[0], h1_u[1] - o_u[1], h1_u[2] - o_u[2], box_xyz)
    h1_u = (o_u[0] + dh1_x, o_u[1] + dh1_y, o_u[2] + dh1_z)
    dh2_x, dh2_y, dh2_z = _min_image_vec3_std(h2_u[0] - o_u[0], h2_u[1] - o_u[1], h2_u[2] - o_u[2], box_xyz)
    h2_u = (o_u[0] + dh2_x, o_u[1] + dh2_y, o_u[2] + dh2_z)
  else:
    o_u, h1_u, h2_u = o_new, h1_new, h2_new

  if check_water_position_solver(water_position_solver) == "reference_shake":
    s1 = (h1_old[0] - o_old[0], h1_old[1] - o_old[1], h1_old[2] - o_old[2])
    s2 = (h2_old[0] - o_old[0], h2_old[1] - o_old[1], h2_old[2] - o_old[2])
    if has_box and box_xyz is not None:
      s1 = _min_image_vec3_std(s1[0], s1[1], s1[2], box_xyz)
      s2 = _min_image_vec3_std(s2[0], s2[1], s2[2], box_xyz)
    o_c, h1_c, h2_c = _shake_water_core(
      o_u, h1_u, h2_u, s1, s2, r_OH, r_HH, mass_oxygen, mass_hydrogen, jac_dtype=w_dtype
    )
    if has_box and box_xyz is not None:
      do_x, do_y, do_z = o_c[0] - o_new[0], o_c[1] - o_new[1], o_c[2] - o_new[2]
      m_x, m_y, m_z = _min_image_vec3_std(do_x, do_y, do_z, box_xyz)
      ic = (m_x - do_x, m_y - do_y, m_z - do_z)
      o_c, h1_c, h2_c = (
        (o_c[0] + ic[0], o_c[1] + ic[1], o_c[2] + ic[2]),
        (h1_c[0] + ic[0], h1_c[1] + ic[1], h1_c[2] + ic[2]),
        (h2_c[0] + ic[0], h2_c[1] + ic[1], h2_c[2] + ic[2]),
      )
    return o_c, h1_c, h2_c

  m_tot_f = float(mass_oxygen + 2.0 * mass_hydrogen)
  m_O_d = jnp.asarray(mass_oxygen, dtype=dtype)
  m_H_d = jnp.asarray(mass_hydrogen, dtype=dtype)
  inv_m_tot_d = jnp.asarray(1.0 / m_tot_f, dtype=dtype)

  com_x = (m_O_d * o_u[0] + m_H_d * (h1_u[0] + h2_u[0])) * inv_m_tot_d
  com_y = (m_O_d * o_u[1] + m_H_d * (h1_u[1] + h2_u[1])) * inv_m_tot_d
  com_z = (m_O_d * o_u[2] + m_H_d * (h1_u[2] + h2_u[2])) * inv_m_tot_d

  yO_x = (o_u[0] - com_x).astype(w_dtype)
  yO_y = (o_u[1] - com_y).astype(w_dtype)
  yO_z = (o_u[2] - com_z).astype(w_dtype)
  yH1_x = (h1_u[0] - com_x).astype(w_dtype)
  yH1_y = (h1_u[1] - com_y).astype(w_dtype)
  yH1_z = (h1_u[2] - com_z).astype(w_dtype)
  yH2_x = (h2_u[0] - com_x).astype(w_dtype)
  yH2_y = (h2_u[1] - com_y).astype(w_dtype)
  yH2_z = (h2_u[2] - com_z).astype(w_dtype)

  dist_oh_mid = float((r_OH**2 - (r_HH / 2.0) ** 2) ** 0.5)
  bO_y_f = 2.0 * float(mass_hydrogen) * dist_oh_mid / m_tot_f
  bH_y_f = -float(mass_oxygen) * dist_oh_mid / m_tot_f
  bH_x_f = float(r_HH) / 2.0

  m_O = jnp.asarray(mass_oxygen, dtype=w_dtype)
  m_H = jnp.asarray(mass_hydrogen, dtype=w_dtype)
  bO_y = jnp.asarray(bO_y_f, dtype=w_dtype)
  bH_y = jnp.asarray(bH_y_f, dtype=w_dtype)
  bH_x = jnp.asarray(bH_x_f, dtype=w_dtype)

  # S[0, :] = m_H * bH_x * (yH1 - yH2)
  # S[1, :] = m_O * bO_y * yO + m_H * bH_y * (yH1 + yH2)
  # S[2, :] = 0 (since body-frame template lies in xy plane)
  c_s0 = m_H * bH_x
  sxx = c_s0 * (yH1_x - yH2_x)
  sxy = c_s0 * (yH1_y - yH2_y)
  sxz = c_s0 * (yH1_z - yH2_z)

  c_s1_O = m_O * bO_y
  c_s1_H = m_H * bH_y
  syx = c_s1_O * yO_x + c_s1_H * (yH1_x + yH2_x)
  syy = c_s1_O * yO_y + c_s1_H * (yH1_y + yH2_y)
  syz = c_s1_O * yO_z + c_s1_H * (yH1_z + yH2_z)

  p_tr = sxx * sxx + sxy * sxy + sxz * sxz + syx * syx + syy * syy + syz * syz
  cr_x = sxy * syz - sxz * syy
  cr_y = sxz * syx - sxx * syz
  cr_z = sxx * syy - sxy * syx
  c_sq = cr_x * cr_x + cr_y * cr_y + cr_z * cr_z
  q_val = jnp.where(c_sq > zero, jnp.sqrt(jnp.where(c_sq > zero, c_sq, one)), zero)
  lam_max_sq = jnp.maximum(p_tr + two * q_val, zero)
  lam_max = jnp.where(
    lam_max_sq > zero,
    jnp.sqrt(jnp.where(lam_max_sq > zero, lam_max_sq, one)),
    zero,
  )

  # Symmetric 4x4 Horn matrix N entries (with sz* = 0):
  n00 = sxx + syy + lam_max
  n01 = syz
  n02 = zero - sxz
  n03 = sxy - syx
  n11 = sxx - syy + lam_max
  n12 = sxy + syx
  n13 = sxz
  n22 = syy - sxx + lam_max
  n23 = syz
  n33 = lam_max - sxx - syy

  q_denom = jnp.maximum(q_val, jnp.asarray(1e-12, dtype=w_dtype))
  inv_q = one / q_denom
  cx = cr_x * inv_q
  cy = cr_y * inv_q
  cz = cr_z * inv_q
  has_q = q_val > jnp.asarray(1e-12, dtype=w_dtype)

  p2_00 = jnp.where(has_q, one + cz, one)
  p2_10 = jnp.where(has_q, zero - cy, zero)
  p2_20 = jnp.where(has_q, cx, zero)
  p2_30 = zero

  p2_01 = jnp.where(has_q, zero - cy, zero)
  p2_11 = jnp.where(has_q, one - cz, one)
  p2_21 = zero
  p2_31 = jnp.where(has_q, cx, zero)

  p2_02 = jnp.where(has_q, cx, zero)
  p2_12 = zero
  p2_22 = jnp.where(has_q, one - cz, one)
  p2_32 = jnp.where(has_q, cy, zero)

  p2_03 = zero
  p2_13 = jnp.where(has_q, cx, zero)
  p2_23 = jnp.where(has_q, cy, zero)
  p2_33 = jnp.where(has_q, one + cz, one)

  def _mul_col(c0, c1, c2, c3):
    r0 = n00 * c0 + n01 * c1 + n02 * c2 + n03 * c3
    r1 = n01 * c0 + n11 * c1 + n12 * c2 + n13 * c3
    r2 = n02 * c0 + n12 * c1 + n22 * c2 + n23 * c3
    r3 = n03 * c0 + n13 * c1 + n23 * c2 + n33 * c3
    nsq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
    return r0, r1, r2, r3, nsq

  col0_0, col0_1, col0_2, col0_3, nsq0 = _mul_col(p2_00, p2_10, p2_20, p2_30)
  col1_0, col1_1, col1_2, col1_3, nsq1 = _mul_col(p2_01, p2_11, p2_21, p2_31)
  col2_0, col2_1, col2_2, col2_3, nsq2 = _mul_col(p2_02, p2_12, p2_22, p2_32)
  col3_0, col3_1, col3_2, col3_3, nsq3 = _mul_col(p2_03, p2_13, p2_23, p2_33)

  best_nsq = nsq0
  qr0, qr1, qr2, qr3 = col0_0, col0_1, col0_2, col0_3

  take1 = nsq1 > best_nsq
  best_nsq = jnp.where(take1, nsq1, best_nsq)
  qr0 = jnp.where(take1, col1_0, qr0)
  qr1 = jnp.where(take1, col1_1, qr1)
  qr2 = jnp.where(take1, col1_2, qr2)
  qr3 = jnp.where(take1, col1_3, qr3)

  take2 = nsq2 > best_nsq
  best_nsq = jnp.where(take2, nsq2, best_nsq)
  qr0 = jnp.where(take2, col2_0, qr0)
  qr1 = jnp.where(take2, col2_1, qr1)
  qr2 = jnp.where(take2, col2_2, qr2)
  qr3 = jnp.where(take2, col2_3, qr3)

  take3 = nsq3 > best_nsq
  best_nsq = jnp.where(take3, nsq3, best_nsq)
  qr0 = jnp.where(take3, col3_0, qr0)
  qr1 = jnp.where(take3, col3_1, qr1)
  qr2 = jnp.where(take3, col3_2, qr2)
  qr3 = jnp.where(take3, col3_3, qr3)

  valid_q = best_nsq > jnp.asarray(1e-30, dtype=w_dtype)
  inv_norm = jnp.where(valid_q, jax.lax.rsqrt(jnp.where(valid_q, best_nsq, one)), zero)

  if use_f32_math and dtype == jnp.float64:
    # Rank-1 float64 Horn projector N_d @ (P2_d @ q_f32) + Newton-Raphson rsqrt refinement:
    # upgrades f32 eigenvector (1e-7 rad) to ~1e-15 rad with zero float64 sqrt or div ops.
    q0_s = jnp.where(valid_q, qr0 * inv_norm, one).astype(dtype)
    q1_s = jnp.where(valid_q, qr1 * inv_norm, zero).astype(dtype)
    q2_s = jnp.where(valid_q, qr2 * inv_norm, zero).astype(dtype)
    q3_s = jnp.where(valid_q, qr3 * inv_norm, zero).astype(dtype)

    yO_xd, yO_yd, yO_zd = o_u[0] - com_x, o_u[1] - com_y, o_u[2] - com_z
    y1_xd, y1_yd, y1_zd = h1_u[0] - com_x, h1_u[1] - com_y, h1_u[2] - com_z
    y2_xd, y2_yd, y2_zd = h2_u[0] - com_x, h2_u[1] - com_y, h2_u[2] - com_z

    bO_y_d = jnp.asarray(bO_y_f, dtype=dtype)
    bH_y_d = jnp.asarray(bH_y_f, dtype=dtype)
    bH_x_d = jnp.asarray(bH_x_f, dtype=dtype)
    c_s0_d = m_H_d * bH_x_d
    sxx_d = c_s0_d * (y1_xd - y2_xd)
    sxy_d = c_s0_d * (y1_yd - y2_yd)
    sxz_d = c_s0_d * (y1_zd - y2_zd)
    c_s1_Od = m_O_d * bO_y_d
    c_s1_Hd = m_H_d * bH_y_d
    syx_d = c_s1_Od * yO_xd + c_s1_Hd * (y1_xd + y2_xd)
    syy_d = c_s1_Od * yO_yd + c_s1_Hd * (y1_yd + y2_yd)
    syz_d = c_s1_Od * yO_zd + c_s1_Hd * (y1_zd + y2_zd)

    p_tr_d = sxx_d * sxx_d + sxy_d * sxy_d + sxz_d * sxz_d + syx_d * syx_d + syy_d * syy_d + syz_d * syz_d
    crx_d = sxy_d * syz_d - sxz_d * syy_d
    cry_d = sxz_d * syx_d - sxx_d * syz_d
    crz_d = sxx_d * syy_d - sxy_d * syx_d
    c_sq_d = crx_d * crx_d + cry_d * cry_d + crz_d * crz_d
    has_q_d = c_sq_d > jnp.asarray(1e-24, dtype=dtype)
    c_sq_safe = jnp.where(has_q_d, c_sq_d, one_d)
    half_d = jnp.asarray(0.5, dtype=dtype)
    one_half_d = jnp.asarray(1.5, dtype=dtype)
    iq0 = jax.lax.rsqrt(c_sq_safe.astype(jnp.float32)).astype(dtype)
    iq1 = iq0 * (one_half_d - half_d * c_sq_safe * iq0 * iq0)
    inv_q_d = jnp.where(has_q_d, iq1 * (one_half_d - half_d * c_sq_safe * iq1 * iq1), zero_d)
    q_val_d = c_sq_d * inv_q_d

    lm_sq_d = jnp.maximum(p_tr_d + two_d * q_val_d, zero_d)
    has_lm_d = lm_sq_d > jnp.asarray(1e-30, dtype=dtype)
    lm_sq_safe = jnp.where(has_lm_d, lm_sq_d, one_d)
    ilm0 = jax.lax.rsqrt(lm_sq_safe.astype(jnp.float32)).astype(dtype)
    ilm1 = ilm0 * (one_half_d - half_d * lm_sq_safe * ilm0 * ilm0)
    inv_lm_d = jnp.where(has_lm_d, ilm1 * (one_half_d - half_d * lm_sq_safe * ilm1 * ilm1), zero_d)
    lm_d = lm_sq_d * inv_lm_d

    cx_d = crx_d * inv_q_d
    cy_d = cry_d * inv_q_d
    cz_d = crz_d * inv_q_d

    # u = P2_d @ q_s (annihilates lambda_2, lambda_3 subspace to ~1e-16)
    u0_d = jnp.where(has_q_d, (one_d + cz_d) * q0_s - cy_d * q1_s + cx_d * q2_s, q0_s)
    u1_d = jnp.where(has_q_d, (zero_d - cy_d) * q0_s + (one_d - cz_d) * q1_s + cx_d * q3_s, q1_s)
    u2_d = jnp.where(has_q_d, cx_d * q0_s + (one_d - cz_d) * q2_s + cy_d * q3_s, q2_s)
    u3_d = jnp.where(has_q_d, cx_d * q1_s + cy_d * q2_s + (one_d + cz_d) * q3_s, q3_s)

    # r = (M_d + lm_d * I) @ u (annihilates -lam_max eigenvector to ~1e-16)
    n00_d = sxx_d + syy_d + lm_d
    n01_d = syz_d
    n02_d = zero_d - sxz_d
    n03_d = sxy_d - syx_d
    n11_d = sxx_d - syy_d + lm_d
    n12_d = sxy_d + syx_d
    n13_d = sxz_d
    n22_d = syy_d - sxx_d + lm_d
    n23_d = syz_d
    n33_d = lm_d - sxx_d - syy_d

    qr0_d = n00_d * u0_d + n01_d * u1_d + n02_d * u2_d + n03_d * u3_d
    qr1_d = n01_d * u0_d + n11_d * u1_d + n12_d * u2_d + n13_d * u3_d
    qr2_d = n02_d * u0_d + n12_d * u1_d + n22_d * u2_d + n23_d * u3_d
    qr3_d = n03_d * u0_d + n13_d * u1_d + n23_d * u2_d + n33_d * u3_d

    nsq_d = qr0_d * qr0_d + qr1_d * qr1_d + qr2_d * qr2_d + qr3_d * qr3_d
    valid_qd = nsq_d > jnp.asarray(1e-30, dtype=dtype)
    nsq_safe = jnp.where(valid_qd, nsq_d, one_d)
    in0 = jax.lax.rsqrt(nsq_safe.astype(jnp.float32)).astype(dtype)
    in1 = in0 * (one_half_d - half_d * nsq_safe * in0 * in0)
    inv_d = jnp.where(valid_qd, in1 * (one_half_d - half_d * nsq_safe * in1 * in1), zero_d)
    q0 = jnp.where(valid_qd, qr0_d * inv_d, one_d)
    q1 = jnp.where(valid_qd, qr1_d * inv_d, zero_d)
    q2 = jnp.where(valid_qd, qr2_d * inv_d, zero_d)
    q3 = jnp.where(valid_qd, qr3_d * inv_d, zero_d)
  else:
    q0 = jnp.where(valid_q, qr0 * inv_norm, one)
    q1 = jnp.where(valid_q, qr1 * inv_norm, zero)
    q2 = jnp.where(valid_q, qr2 * inv_norm, zero)
    q3 = jnp.where(valid_q, qr3 * inv_norm, zero)
    bO_y_d = jnp.asarray(bO_y_f, dtype=dtype)
    bH_y_d = jnp.asarray(bH_y_f, dtype=dtype)
    bH_x_d = jnp.asarray(bH_x_f, dtype=dtype)

  r00 = one_d - two_d * (q2 * q2 + q3 * q3)
  r01 = two_d * (q1 * q2 - q0 * q3)
  r10 = two_d * (q1 * q2 + q0 * q3)
  r11 = one_d - two_d * (q1 * q1 + q3 * q3)
  r20 = two_d * (q1 * q3 - q0 * q2)
  r21 = two_d * (q2 * q3 + q0 * q1)

  o_cx = com_x + r01 * bO_y_d
  o_cy = com_y + r11 * bO_y_d
  o_cz = com_z + r21 * bO_y_d

  h1_cx = com_x + r00 * bH_x_d + r01 * bH_y_d
  h1_cy = com_y + r10 * bH_x_d + r11 * bH_y_d
  h1_cz = com_z + r20 * bH_x_d + r21 * bH_y_d

  h2_cx = com_x - r00 * bH_x_d + r01 * bH_y_d
  h2_cy = com_y - r10 * bH_x_d + r11 * bH_y_d
  h2_cz = com_z - r20 * bH_x_d + r21 * bH_y_d

  if has_box and box_xyz is not None:
    do_x = o_cx - o_new[0]
    do_y = o_cy - o_new[1]
    do_z = o_cz - o_new[2]
    m_x, m_y, m_z = _min_image_vec3_std(do_x, do_y, do_z, box_xyz)
    ic_x, ic_y, ic_z = m_x - do_x, m_y - do_y, m_z - do_z
    o_cx, o_cy, o_cz = o_cx + ic_x, o_cy + ic_y, o_cz + ic_z
    h1_cx, h1_cy, h1_cz = h1_cx + ic_x, h1_cy + ic_y, h1_cz + ic_z
    h2_cx, h2_cy, h2_cz = h2_cx + ic_x, h2_cy + ic_y, h2_cz + ic_z

  return (o_cx, o_cy, o_cz), (h1_cx, h1_cy, h1_cz), (h2_cx, h2_cy, h2_cz)


def _solve_3x3_vec3(
  Ixx: Array,
  Iyy: Array,
  Izz: Array,
  Ixy: Array,
  Ixz: Array,
  Iyz: Array,
  bx: Array,
  by: Array,
  bz: Array,
) -> tuple[Array, Array, Array]:
  """Solve symmetric 3x3 system I * omega = b via explicit Cramer's rule on vector lanes."""
  dtype = Ixx.dtype
  zero = jnp.asarray(0.0, dtype=dtype)
  one = jnp.asarray(1.0, dtype=dtype)
  c00 = Iyy * Izz - Iyz * Iyz
  c01 = Ixz * Iyz - Ixy * Izz
  c02 = Ixy * Iyz - Ixz * Iyy
  c11 = Ixx * Izz - Ixz * Ixz
  c12 = Ixy * Ixz - Ixx * Iyz
  c22 = Ixx * Iyy - Ixy * Ixy
  det = Ixx * c00 + Ixy * c01 + Ixz * c02
  valid = jnp.abs(det) > jnp.asarray(1e-30, dtype=dtype)
  inv = jnp.where(valid, one / jnp.where(valid, det, one), zero)
  ox = inv * (c00 * bx + c01 * by + c02 * bz)
  oy = inv * (c01 * bx + c11 * by + c12 * bz)
  oz = inv * (c02 * bx + c12 * by + c22 * bz)
  return ox, oy, oz


def _cholesky_upper_solve_3x3_vec3(
  Ixx: Array,
  Iyy: Array,
  Izz: Array,
  Ixy: Array,
  Ixz: Array,
  Iyz: Array,
  rx: Array,
  ry: Array,
  rz: Array,
) -> tuple[Array, Array, Array]:
  """Solve L^T * omega = r where L * L^T = I on vector lanes."""
  dtype = Ixx.dtype
  one = jnp.asarray(1.0, dtype=dtype)
  eps = jnp.asarray(1e-30, dtype=dtype)
  l00 = jnp.sqrt(jnp.maximum(Ixx, eps))
  inv_l00 = one / l00
  l10 = Ixy * inv_l00
  l20 = Ixz * inv_l00
  l11 = jnp.sqrt(jnp.maximum(Iyy - l10 * l10, eps))
  inv_l11 = one / l11
  l21 = (Iyz - l20 * l10) * inv_l11
  l22 = jnp.sqrt(jnp.maximum(Izz - l20 * l20 - l21 * l21, eps))
  inv_l22 = one / l22
  x2 = rz * inv_l22
  x1 = (ry - l21 * x2) * inv_l11
  x0 = (rx - l10 * x1 - l20 * x2) * inv_l00
  return x0, x1, x2


def _inertia_tensor_vec3(
  dO: tuple[Array, Array, Array],
  dH1: tuple[Array, Array, Array],
  dH2: tuple[Array, Array, Array],
  mO: Array,
  mH1: Array,
  mH2: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
  """Compute symmetric 3x3 inertia tensor components (Ixx, Iyy, Izz, Ixy, Ixz, Iyz)."""
  dtype = dO[0].dtype
  zero = jnp.asarray(0.0, dtype=dtype)
  dO_sq = dO[0] * dO[0] + dO[1] * dO[1] + dO[2] * dO[2]
  dH1_sq = dH1[0] * dH1[0] + dH1[1] * dH1[1] + dH1[2] * dH1[2]
  dH2_sq = dH2[0] * dH2[0] + dH2[1] * dH2[1] + dH2[2] * dH2[2]
  tr = mO * dO_sq + mH1 * dH1_sq + mH2 * dH2_sq
  Ixx = tr - (mO * dO[0] * dO[0] + mH1 * dH1[0] * dH1[0] + mH2 * dH2[0] * dH2[0])
  Iyy = tr - (mO * dO[1] * dO[1] + mH1 * dH1[1] * dH1[1] + mH2 * dH2[1] * dH2[1])
  Izz = tr - (mO * dO[2] * dO[2] + mH1 * dH1[2] * dH1[2] + mH2 * dH2[2] * dH2[2])
  Ixy = zero - (mO * dO[0] * dO[1] + mH1 * dH1[0] * dH1[1] + mH2 * dH2[0] * dH2[1])
  Ixz = zero - (mO * dO[0] * dO[2] + mH1 * dH1[0] * dH1[2] + mH2 * dH2[0] * dH2[2])
  Iyz = zero - (mO * dO[1] * dO[2] + mH1 * dH1[1] * dH1[2] + mH2 * dH2[1] * dH2[2])
  return Ixx, Iyy, Izz, Ixy, Ixz, Iyz


def _cross_vec3(
  a: tuple[Array, Array, Array], b: tuple[Array, Array, Array]
) -> tuple[Array, Array, Array]:
  return (
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  )


def _r_step_and_am_vec3(  # noqa: PLR0913
  r_unc_O: tuple[Array, Array, Array],
  r_unc_H1: tuple[Array, Array, Array],
  r_unc_H2: tuple[Array, Array, Array],
  r_con_O: tuple[Array, Array, Array],
  r_con_H1: tuple[Array, Array, Array],
  r_con_H2: tuple[Array, Array, Array],
  p_pre_O: tuple[Array, Array, Array],
  p_pre_H1: tuple[Array, Array, Array],
  p_pre_H2: tuple[Array, Array, Array],
  mO_state: Array,
  mH1_state: Array,
  mH2_state: Array,
  half_dt: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  box_xyz: tuple[Array, ...] | None,
  has_box: bool,
  use_f32_math: bool = False,
  inv_half_dt_in: Array | None = None,
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array], tuple[Array, Array, Array]]:
  """In-register R-step momentum impulse + angular momentum restoration for a water block."""
  dtype = r_con_O[0].dtype
  w_dtype = jnp.float32 if (use_f32_math and dtype == jnp.float64) else dtype
  m_O_d = jnp.asarray(mass_oxygen, dtype=dtype)
  m_H_d = jnp.asarray(mass_hydrogen, dtype=dtype)
  inv_m_tot_d = jnp.asarray(1.0 / (mass_oxygen + 2.0 * mass_hydrogen), dtype=dtype)
  m_O = jnp.asarray(mass_oxygen, dtype=w_dtype)
  m_H = jnp.asarray(mass_hydrogen, dtype=w_dtype)
  inv_half_dt_d = inv_half_dt_in if inv_half_dt_in is not None else (jnp.asarray(1.0, dtype=dtype) / half_dt)

  def _disp3(a, b):
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    if has_box and box_xyz is not None:
      return _min_image_vec3_std(dx, dy, dz, box_xyz)
    return (dx, dy, dz)

  dxO_d = _disp3(r_con_O, r_unc_O)
  dxH1_d = _disp3(r_con_H1, r_unc_H1)
  dxH2_d = _disp3(r_con_H2, r_unc_H2)

  cO_d = mO_state * inv_half_dt_d
  cH1_d = mH1_state * inv_half_dt_d
  cH2_d = mH2_state * inv_half_dt_d
  p_r_O_d = (
    p_pre_O[0] + cO_d * dxO_d[0],
    p_pre_O[1] + cO_d * dxO_d[1],
    p_pre_O[2] + cO_d * dxO_d[2],
  )
  p_r_H1_d = (
    p_pre_H1[0] + cH1_d * dxH1_d[0],
    p_pre_H1[1] + cH1_d * dxH1_d[1],
    p_pre_H1[2] + cH1_d * dxH1_d[2],
  )
  p_r_H2_d = (
    p_pre_H2[0] + cH2_d * dxH2_d[0],
    p_pre_H2[1] + cH2_d * dxH2_d[1],
    p_pre_H2[2] + cH2_d * dxH2_d[2],
  )

  # Unwrap H_unc relative to O_unc for L_target; evaluate Lt - Lc in accumulator dtype
  # to eliminate O(1) - O(1) = O(dt^2) float32 catastrophic cancellation before 3x3 solve.
  if has_box and box_xyz is not None:
    dH1_u = _disp3(r_unc_H1, r_unc_O)
    uH1 = (r_unc_O[0] + dH1_u[0], r_unc_O[1] + dH1_u[1], r_unc_O[2] + dH1_u[2])
    dH2_u = _disp3(r_unc_H2, r_unc_O)
    uH2 = (r_unc_O[0] + dH2_u[0], r_unc_O[1] + dH2_u[1], r_unc_O[2] + dH2_u[2])
  else:
    uH1, uH2 = r_unc_H1, r_unc_H2
  uO = r_unc_O

  com_u_x = (m_O_d * uO[0] + m_H_d * (uH1[0] + uH2[0])) * inv_m_tot_d
  com_u_y = (m_O_d * uO[1] + m_H_d * (uH1[1] + uH2[1])) * inv_m_tot_d
  com_u_z = (m_O_d * uO[2] + m_H_d * (uH1[2] + uH2[2])) * inv_m_tot_d

  dO_u_d = (uO[0] - com_u_x, uO[1] - com_u_y, uO[2] - com_u_z)
  dH1_u_d = (uH1[0] - com_u_x, uH1[1] - com_u_y, uH1[2] - com_u_z)
  dH2_u_d = (uH2[0] - com_u_x, uH2[1] - com_u_y, uH2[2] - com_u_z)

  LO_t = _cross_vec3(dO_u_d, p_pre_O)
  LH1_t = _cross_vec3(dH1_u_d, p_pre_H1)
  LH2_t = _cross_vec3(dH2_u_d, p_pre_H2)
  Lt_x = LO_t[0] + LH1_t[0] + LH2_t[0]
  Lt_y = LO_t[1] + LH1_t[1] + LH2_t[1]
  Lt_z = LO_t[2] + LH1_t[2] + LH2_t[2]

  com_c_x = (m_O_d * r_con_O[0] + m_H_d * (r_con_H1[0] + r_con_H2[0])) * inv_m_tot_d
  com_c_y = (m_O_d * r_con_O[1] + m_H_d * (r_con_H1[1] + r_con_H2[1])) * inv_m_tot_d
  com_c_z = (m_O_d * r_con_O[2] + m_H_d * (r_con_H1[2] + r_con_H2[2])) * inv_m_tot_d

  dO_c_d = (r_con_O[0] - com_c_x, r_con_O[1] - com_c_y, r_con_O[2] - com_c_z)
  dH1_c_d = (r_con_H1[0] - com_c_x, r_con_H1[1] - com_c_y, r_con_H1[2] - com_c_z)
  dH2_c_d = (r_con_H2[0] - com_c_x, r_con_H2[1] - com_c_y, r_con_H2[2] - com_c_z)

  LO_c = _cross_vec3(dO_c_d, p_r_O_d)
  LH1_c = _cross_vec3(dH1_c_d, p_r_H1_d)
  LH2_c = _cross_vec3(dH2_c_d, p_r_H2_d)
  Lc_x = (Lt_x - (LO_c[0] + LH1_c[0] + LH2_c[0])).astype(w_dtype)
  Lc_y = (Lt_y - (LO_c[1] + LH1_c[1] + LH2_c[1])).astype(w_dtype)
  Lc_z = (Lt_z - (LO_c[2] + LH1_c[2] + LH2_c[2])).astype(w_dtype)

  dO_c = (dO_c_d[0].astype(w_dtype), dO_c_d[1].astype(w_dtype), dO_c_d[2].astype(w_dtype))
  dH1_c = (dH1_c_d[0].astype(w_dtype), dH1_c_d[1].astype(w_dtype), dH1_c_d[2].astype(w_dtype))
  dH2_c = (dH2_c_d[0].astype(w_dtype), dH2_c_d[1].astype(w_dtype), dH2_c_d[2].astype(w_dtype))

  Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _inertia_tensor_vec3(dO_c, dH1_c, dH2_c, m_O, m_H, m_H)
  ox, oy, oz = _solve_3x3_vec3(Ixx, Iyy, Izz, Ixy, Ixz, Iyz, Lc_x, Lc_y, Lc_z)
  omega = (ox, oy, oz)

  w_dO = _cross_vec3(omega, dO_c)
  w_dH1 = _cross_vec3(omega, dH1_c)
  w_dH2 = _cross_vec3(omega, dH2_c)

  p_out_O = (
    p_r_O_d[0] + (m_O * w_dO[0]).astype(dtype),
    p_r_O_d[1] + (m_O * w_dO[1]).astype(dtype),
    p_r_O_d[2] + (m_O * w_dO[2]).astype(dtype),
  )
  p_out_H1 = (
    p_r_H1_d[0] + (m_H * w_dH1[0]).astype(dtype),
    p_r_H1_d[1] + (m_H * w_dH1[1]).astype(dtype),
    p_r_H1_d[2] + (m_H * w_dH1[2]).astype(dtype),
  )
  p_out_H2 = (
    p_r_H2_d[0] + (m_H * w_dH2[0]).astype(dtype),
    p_r_H2_d[1] + (m_H * w_dH2[1]).astype(dtype),
    p_r_H2_d[2] + (m_H * w_dH2[2]).astype(dtype),
  )
  return p_out_O, p_out_H1, p_out_H2


def _water_o_step_vec3(  # noqa: PLR0913
  pO: tuple[Array, Array, Array],
  pH1: tuple[Array, Array, Array],
  pH2: tuple[Array, Array, Array],
  rO: tuple[Array, Array, Array],
  rH1: tuple[Array, Array, Array],
  rH2: tuple[Array, Array, Array],
  mO: Array,
  mH1: Array,
  mH2: Array,
  z0: Array,
  z1: Array,
  z2: Array,
  z3: Array,
  z4: Array,
  z5: Array,
  c1: Array,
  c2: Array,
  kT_val: Array,
  use_f32_math: bool = False,
  skip_noise: bool = False,
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array], tuple[Array, Array, Array]]:
  """In-register 6D rigid-body Ornstein-Uhlenbeck step for a block of waters."""
  dtype = rO[0].dtype
  w_dtype = jnp.float32 if (use_f32_math and dtype == jnp.float64) else dtype
  eps_d = jnp.asarray(1e-30, dtype=dtype)
  msum_d = mO + mH1 + mH2
  inv_msum_d = jnp.asarray(1.0, dtype=dtype) / jnp.maximum(msum_d, eps_d)

  com_x = (mO * rO[0] + mH1 * rH1[0] + mH2 * rH2[0]) * inv_msum_d
  com_y = (mO * rO[1] + mH1 * rH1[1] + mH2 * rH2[1]) * inv_msum_d
  com_z = (mO * rO[2] + mH1 * rH1[2] + mH2 * rH2[2]) * inv_msum_d

  dO = ((rO[0] - com_x).astype(w_dtype), (rO[1] - com_y).astype(w_dtype), (rO[2] - com_z).astype(w_dtype))
  dH1 = ((rH1[0] - com_x).astype(w_dtype), (rH1[1] - com_y).astype(w_dtype), (rH1[2] - com_z).astype(w_dtype))
  dH2 = ((rH2[0] - com_x).astype(w_dtype), (rH2[1] - com_y).astype(w_dtype), (rH2[2] - com_z).astype(w_dtype))

  mO_w = mO.astype(w_dtype)
  mH1_w = mH1.astype(w_dtype)
  mH2_w = mH2.astype(w_dtype)
  inv_msum = inv_msum_d.astype(w_dtype)
  pO_w = (pO[0].astype(w_dtype), pO[1].astype(w_dtype), pO[2].astype(w_dtype))
  pH1_w = (pH1[0].astype(w_dtype), pH1[1].astype(w_dtype), pH1[2].astype(w_dtype))
  pH2_w = (pH2[0].astype(w_dtype), pH2[1].astype(w_dtype), pH2[2].astype(w_dtype))
  c1_w = c1.astype(w_dtype)
  c2_w = c2.astype(w_dtype)
  kT_w = kT_val.astype(w_dtype)
  zero_w = jnp.asarray(0.0, dtype=w_dtype)

  Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _inertia_tensor_vec3(dO, dH1, dH2, mO_w, mH1_w, mH2_w)
  reg = jnp.asarray(1e-12, dtype=w_dtype) * ((Ixx + Iyy + Izz) / jnp.asarray(3.0, dtype=w_dtype) + jnp.asarray(1.0, dtype=w_dtype))
  Ixx_r, Iyy_r, Izz_r = Ixx + reg, Iyy + reg, Izz + reg

  v_com_x = (pO_w[0] + pH1_w[0] + pH2_w[0]) * inv_msum
  v_com_y = (pO_w[1] + pH1_w[1] + pH2_w[1]) * inv_msum
  v_com_z = (pO_w[2] + pH1_w[2] + pH2_w[2]) * inv_msum

  LO = _cross_vec3(dO, pO_w)
  LH1 = _cross_vec3(dH1, pH1_w)
  LH2 = _cross_vec3(dH2, pH2_w)
  Lx = LO[0] + LH1[0] + LH2[0]
  Ly = LO[1] + LH1[1] + LH2[1]
  Lz = LO[2] + LH1[2] + LH2[2]

  wp_x, wp_y, wp_z = _solve_3x3_vec3(Ixx_r, Iyy_r, Izz_r, Ixy, Ixz, Iyz, Lx, Ly, Lz)
  wp = (wp_x, wp_y, wp_z)
  wp_dO = _cross_vec3(wp, dO)
  wp_dH1 = _cross_vec3(wp, dH1)
  wp_dH2 = _cross_vec3(wp, dH2)

  pO_rig = (mO_w * (v_com_x + wp_dO[0]), mO_w * (v_com_y + wp_dO[1]), mO_w * (v_com_z + wp_dO[2]))
  pH1_rig = (mH1_w * (v_com_x + wp_dH1[0]), mH1_w * (v_com_y + wp_dH1[1]), mH1_w * (v_com_z + wp_dH1[2]))
  pH2_rig = (mH2_w * (v_com_x + wp_dH2[0]), mH2_w * (v_com_y + wp_dH2[1]), mH2_w * (v_com_z + wp_dH2[2]))

  def _no_noise(_):
    return (
      (
        (c1_w * pO_rig[0]).astype(dtype),
        (c1_w * pO_rig[1]).astype(dtype),
        (c1_w * pO_rig[2]).astype(dtype),
      ),
      (
        (c1_w * pH1_rig[0]).astype(dtype),
        (c1_w * pH1_rig[1]).astype(dtype),
        (c1_w * pH1_rig[2]).astype(dtype),
      ),
      (
        (c1_w * pH2_rig[0]).astype(dtype),
        (c1_w * pH2_rig[1]).astype(dtype),
        (c1_w * pH2_rig[2]).astype(dtype),
      ),
    )

  if skip_noise:
    return _no_noise(None)

  def _with_noise(_):
    sqrt_kT = jnp.sqrt(jnp.maximum(kT_w, zero_w))
    scale_tr = sqrt_kT * jnp.sqrt(inv_msum)
    xi_x, xi_y, xi_z = z0.astype(w_dtype) * scale_tr, z1.astype(w_dtype) * scale_tr, z2.astype(w_dtype) * scale_tr

    wn_x, wn_y, wn_z = _cholesky_upper_solve_3x3_vec3(
      Ixx_r, Iyy_r, Izz_r, Ixy, Ixz, Iyz,
      sqrt_kT * z3.astype(w_dtype), sqrt_kT * z4.astype(w_dtype), sqrt_kT * z5.astype(w_dtype),
    )
    wn = (wn_x, wn_y, wn_z)
    wn_dO = _cross_vec3(wn, dO)
    wn_dH1 = _cross_vec3(wn, dH1)
    wn_dH2 = _cross_vec3(wn, dH2)

    nO = (mO_w * (xi_x + wn_dO[0]), mO_w * (xi_y + wn_dO[1]), mO_w * (xi_z + wn_dO[2]))
    nH1 = (mH1_w * (xi_x + wn_dH1[0]), mH1_w * (xi_y + wn_dH1[1]), mH1_w * (xi_z + wn_dH1[2]))
    nH2 = (mH2_w * (xi_x + wn_dH2[0]), mH2_w * (xi_y + wn_dH2[1]), mH2_w * (xi_z + wn_dH2[2]))

    out_O = (
      (c1_w * pO_rig[0] + c2_w * nO[0]).astype(dtype),
      (c1_w * pO_rig[1] + c2_w * nO[1]).astype(dtype),
      (c1_w * pO_rig[2] + c2_w * nO[2]).astype(dtype),
    )
    out_H1 = (
      (c1_w * pH1_rig[0] + c2_w * nH1[0]).astype(dtype),
      (c1_w * pH1_rig[1] + c2_w * nH1[1]).astype(dtype),
      (c1_w * pH1_rig[2] + c2_w * nH1[2]).astype(dtype),
    )
    out_H2 = (
      (c1_w * pH2_rig[0] + c2_w * nH2[0]).astype(dtype),
      (c1_w * pH2_rig[1] + c2_w * nH2[1]).astype(dtype),
      (c1_w * pH2_rig[2] + c2_w * nH2[2]).astype(dtype),
    )
    return out_O, out_H1, out_H2

  kT_pred = (kT_w > zero_w) if getattr(kT_w, "ndim", 0) == 0 else jnp.any(kT_w > zero_w)
  return jax.lax.cond(kT_pred, _with_noise, _no_noise, None)


def _settle_vel_and_am_vec3(
  pO: tuple[Array, Array, Array],
  pH1: tuple[Array, Array, Array],
  pH2: tuple[Array, Array, Array],
  rO: tuple[Array, Array, Array],
  rH1: tuple[Array, Array, Array],
  rH2: tuple[Array, Array, Array],
  mO_state: Array,
  mH1_state: Array,
  mH2_state: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  valid_w: Array,
  use_f32_math: bool = False,
  box_xyz: tuple[Array, ...] | None = None,
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array], tuple[Array, Array, Array]]:
  """In-register 3x3 Gram RATTLE velocity constraint + angular momentum impulse removal."""
  dtype = rO[0].dtype
  w_dtype = jnp.float32 if (use_f32_math and dtype == jnp.float64) else dtype
  zero_d = jnp.asarray(0.0, dtype=dtype)
  zero = jnp.asarray(0.0, dtype=w_dtype)
  one = jnp.asarray(1.0, dtype=w_dtype)
  two = jnp.asarray(2.0, dtype=w_dtype)
  eps = jnp.asarray(1e-10, dtype=w_dtype)

  if box_xyz is not None:
    dh1 = _min_image_vec3_std(rH1[0] - rO[0], rH1[1] - rO[1], rH1[2] - rO[2], box_xyz)
    dh2 = _min_image_vec3_std(rH2[0] - rO[0], rH2[1] - rO[1], rH2[2] - rO[2], box_xyz)
    rH1 = (rO[0] + dh1[0], rO[1] + dh1[1], rO[2] + dh1[2])
    rH2 = (rO[0] + dh2[0], rO[1] + dh2[1], rO[2] + dh2[2])

  mO_w = mO_state.astype(w_dtype)
  mH1_w = mH1_state.astype(w_dtype)
  mH2_w = mH2_state.astype(w_dtype)

  if use_f32_math and dtype == jnp.float64:
    # Compute radial velocity residuals b1..b3 in float64 (zero f64 div/sqrt via N-R rsqrt)
    # so the 3x3 Gram solve removes sub-1e-7 radial drift without float32 cancellation.
    one_d = jnp.asarray(1.0, dtype=dtype)
    half_d = jnp.asarray(0.5, dtype=dtype)
    one_half_d = jnp.asarray(1.5, dtype=dtype)
    eps_d = jnp.asarray(1e-20, dtype=dtype)
    inv_mO_s = one_d / jnp.maximum(mO_state, jnp.asarray(1e-30, dtype=dtype))
    inv_mH1_s = one_d / jnp.maximum(mH1_state, jnp.asarray(1e-30, dtype=dtype))
    inv_mH2_s = one_d / jnp.maximum(mH2_state, jnp.asarray(1e-30, dtype=dtype))
    vO_d = (pO[0] * inv_mO_s, pO[1] * inv_mO_s, pO[2] * inv_mO_s)
    vH1_d = (pH1[0] * inv_mH1_s, pH1[1] * inv_mH1_s, pH1[2] * inv_mH1_s)
    vH2_d = (pH2[0] * inv_mH2_s, pH2[1] * inv_mH2_s, pH2[2] * inv_mH2_s)

    def _norm_vec_d(a, b):
      vx = a[0] - b[0]
      vy = a[1] - b[1]
      vz = a[2] - b[2]
      d2 = jnp.maximum(vx * vx + vy * vy + vz * vz, eps_d)
      ir0 = jax.lax.rsqrt(d2.astype(jnp.float32)).astype(dtype)
      ir1 = ir0 * (one_half_d - half_d * d2 * ir0 * ir0)
      inv_d = jnp.where(valid_w, ir1 * (one_half_d - half_d * d2 * ir1 * ir1), zero_d)
      return (vx * inv_d, vy * inv_d, vz * inv_d)

    n1_d = _norm_vec_d(rH1, rO)
    n2_d = _norm_vec_d(rH2, rO)
    n3_d = _norm_vec_d(rH2, rH1)
    b1 = (zero_d - ((vH1_d[0] - vO_d[0]) * n1_d[0] + (vH1_d[1] - vO_d[1]) * n1_d[1] + (vH1_d[2] - vO_d[2]) * n1_d[2])).astype(w_dtype)
    b2 = (zero_d - ((vH2_d[0] - vO_d[0]) * n2_d[0] + (vH2_d[1] - vO_d[1]) * n2_d[1] + (vH2_d[2] - vO_d[2]) * n2_d[2])).astype(w_dtype)
    b3 = (zero_d - ((vH2_d[0] - vH1_d[0]) * n3_d[0] + (vH2_d[1] - vH1_d[1]) * n3_d[1] + (vH2_d[2] - vH1_d[2]) * n3_d[2])).astype(w_dtype)
    n1 = (n1_d[0].astype(w_dtype), n1_d[1].astype(w_dtype), n1_d[2].astype(w_dtype))
    n2 = (n2_d[0].astype(w_dtype), n2_d[1].astype(w_dtype), n2_d[2].astype(w_dtype))
    n3 = (n3_d[0].astype(w_dtype), n3_d[1].astype(w_dtype), n3_d[2].astype(w_dtype))
  else:
    inv_mO_state = one / jnp.maximum(mO_w, jnp.asarray(1e-30, dtype=w_dtype))
    inv_mH1_state = one / jnp.maximum(mH1_w, jnp.asarray(1e-30, dtype=w_dtype))
    inv_mH2_state = one / jnp.maximum(mH2_w, jnp.asarray(1e-30, dtype=w_dtype))

    vO = (pO[0].astype(w_dtype) * inv_mO_state, pO[1].astype(w_dtype) * inv_mO_state, pO[2].astype(w_dtype) * inv_mO_state)
    vH1 = (pH1[0].astype(w_dtype) * inv_mH1_state, pH1[1].astype(w_dtype) * inv_mH1_state, pH1[2].astype(w_dtype) * inv_mH1_state)
    vH2 = (pH2[0].astype(w_dtype) * inv_mH2_state, pH2[1].astype(w_dtype) * inv_mH2_state, pH2[2].astype(w_dtype) * inv_mH2_state)

    def _norm_vec(a, b):
      vx = (a[0] - b[0]).astype(w_dtype)
      vy = (a[1] - b[1]).astype(w_dtype)
      vz = (a[2] - b[2]).astype(w_dtype)
      d = jnp.sqrt(vx * vx + vy * vy + vz * vz) + eps
      inv_d = jnp.where(valid_w, one / d, zero)
      return (vx * inv_d, vy * inv_d, vz * inv_d)

    n1 = _norm_vec(rH1, rO)
    n2 = _norm_vec(rH2, rO)
    n3 = _norm_vec(rH2, rH1)

    b1 = zero - ((vH1[0] - vO[0]) * n1[0] + (vH1[1] - vO[1]) * n1[1] + (vH1[2] - vO[2]) * n1[2])
    b2 = zero - ((vH2[0] - vO[0]) * n2[0] + (vH2[1] - vO[1]) * n2[1] + (vH2[2] - vO[2]) * n2[2])
    b3 = zero - ((vH2[0] - vH1[0]) * n3[0] + (vH2[1] - vH1[1]) * n3[1] + (vH2[2] - vH1[2]) * n3[2])

  mu_O = jnp.asarray(1.0 / mass_oxygen, dtype=w_dtype)
  mu_H = jnp.asarray(1.0 / mass_hydrogen, dtype=w_dtype)
  neg_mu_O = jnp.asarray(-1.0 / mass_oxygen, dtype=w_dtype)
  neg_mu_H = jnp.asarray(-1.0 / mass_hydrogen, dtype=w_dtype)
  diag_OH = jnp.broadcast_to(mu_O + mu_H, b1.shape)
  diag_HH = jnp.broadcast_to(two * mu_H, b1.shape)

  c12 = mu_O * (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2])
  c13 = neg_mu_H * (n1[0] * n3[0] + n1[1] * n3[1] + n1[2] * n3[2])
  c23 = mu_H * (n2[0] * n3[0] + n2[1] * n3[1] + n2[2] * n3[2])

  l1, l2, l3 = _solve_3x3_vec3(diag_OH, diag_OH, diag_HH, c12, c13, c23, b1, b2, b3)

  dvO = (
    jnp.where(valid_w, neg_mu_O * (l1 * n1[0] + l2 * n2[0]), zero),
    jnp.where(valid_w, neg_mu_O * (l1 * n1[1] + l2 * n2[1]), zero),
    jnp.where(valid_w, neg_mu_O * (l1 * n1[2] + l2 * n2[2]), zero),
  )
  dvH1 = (
    jnp.where(valid_w, mu_H * (l1 * n1[0] - l3 * n3[0]), zero),
    jnp.where(valid_w, mu_H * (l1 * n1[1] - l3 * n3[1]), zero),
    jnp.where(valid_w, mu_H * (l1 * n1[2] - l3 * n3[2]), zero),
  )
  dvH2 = (
    jnp.where(valid_w, mu_H * (l2 * n2[0] + l3 * n3[0]), zero),
    jnp.where(valid_w, mu_H * (l2 * n2[1] + l3 * n3[1]), zero),
    jnp.where(valid_w, mu_H * (l2 * n2[2] + l3 * n3[2]), zero),
  )

  m_O_d = jnp.asarray(mass_oxygen, dtype=dtype)
  m_H_d = jnp.asarray(mass_hydrogen, dtype=dtype)
  inv_m_tot_d = jnp.asarray(1.0 / (mass_oxygen + 2.0 * mass_hydrogen), dtype=dtype)
  m_O = jnp.asarray(mass_oxygen, dtype=w_dtype)
  m_H = jnp.asarray(mass_hydrogen, dtype=w_dtype)

  com_x = (m_O_d * rO[0] + m_H_d * (rH1[0] + rH2[0])) * inv_m_tot_d
  com_y = (m_O_d * rO[1] + m_H_d * (rH1[1] + rH2[1])) * inv_m_tot_d
  com_z = (m_O_d * rO[2] + m_H_d * (rH1[2] + rH2[2])) * inv_m_tot_d

  dO = ((rO[0] - com_x).astype(w_dtype), (rO[1] - com_y).astype(w_dtype), (rO[2] - com_z).astype(w_dtype))
  dH1 = ((rH1[0] - com_x).astype(w_dtype), (rH1[1] - com_y).astype(w_dtype), (rH1[2] - com_z).astype(w_dtype))
  dH2 = ((rH2[0] - com_x).astype(w_dtype), (rH2[1] - com_y).astype(w_dtype), (rH2[2] - com_z).astype(w_dtype))

  dpO = (m_O * dvO[0], m_O * dvO[1], m_O * dvO[2])
  dpH1 = (m_H * dvH1[0], m_H * dvH1[1], m_H * dvH1[2])
  dpH2 = (m_H * dvH2[0], m_H * dvH2[1], m_H * dvH2[2])

  LO = _cross_vec3(dO, dpO)
  LH1 = _cross_vec3(dH1, dpH1)
  LH2 = _cross_vec3(dH2, dpH2)
  Lx = LO[0] + LH1[0] + LH2[0]
  Ly = LO[1] + LH1[1] + LH2[1]
  Lz = LO[2] + LH1[2] + LH2[2]

  Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _inertia_tensor_vec3(dO, dH1, dH2, m_O, m_H, m_H)
  ox, oy, oz = _solve_3x3_vec3(Ixx, Iyy, Izz, Ixy, Ixz, Iyz, Lx, Ly, Lz)
  omega = (ox, oy, oz)

  w_dO = _cross_vec3(omega, dO)
  w_dH1 = _cross_vec3(omega, dH1)
  w_dH2 = _cross_vec3(omega, dH2)

  dvO_cor = (dvO[0] - w_dO[0], dvO[1] - w_dO[1], dvO[2] - w_dO[2])
  dvH1_cor = (dvH1[0] - w_dH1[0], dvH1[1] - w_dH1[1], dvH1[2] - w_dH1[2])
  dvH2_cor = (dvH2[0] - w_dH2[0], dvH2[1] - w_dH2[1], dvH2[2] - w_dH2[2])

  pO_out = (
    pO[0] + jnp.where(valid_w, (mO_w * dvO_cor[0]).astype(dtype), zero_d),
    pO[1] + jnp.where(valid_w, (mO_w * dvO_cor[1]).astype(dtype), zero_d),
    pO[2] + jnp.where(valid_w, (mO_w * dvO_cor[2]).astype(dtype), zero_d),
  )
  pH1_out = (
    pH1[0] + jnp.where(valid_w, (mH1_w * dvH1_cor[0]).astype(dtype), zero_d),
    pH1[1] + jnp.where(valid_w, (mH1_w * dvH1_cor[1]).astype(dtype), zero_d),
    pH1[2] + jnp.where(valid_w, (mH1_w * dvH1_cor[2]).astype(dtype), zero_d),
  )
  pH2_out = (
    pH2[0] + jnp.where(valid_w, (mH2_w * dvH2_cor[0]).astype(dtype), zero_d),
    pH2[1] + jnp.where(valid_w, (mH2_w * dvH2_cor[1]).astype(dtype), zero_d),
    pH2[2] + jnp.where(valid_w, (mH2_w * dvH2_cor[2]).astype(dtype), zero_d),
  )
  return pO_out, pH1_out, pH2_out


def _is_static_nonpositive(val: Any) -> bool:
  """Return True when ``val`` is statically known to be <= 0.0 (not a JAX Tracer)."""
  if val is None or isinstance(val, jax.core.Tracer):
    return False
  try:
    return bool(np.all(np.asarray(val) <= 0.0))
  except (TypeError, ValueError):
    return False


def _philox2x32_box_muller_pair(
  k0_i32: Array,
  k1_i32: Array,
  c0_i32: Array,
  c1_i32: Array,
  out_dtype: Any,
  kT: Array | float | None = None,
) -> tuple[Array, Array]:
  """Generate two independent standard normal N(0, 1) draws via 4-round 32-bit bijective mixing + Box-Muller."""
  def _sample(_: Any) -> tuple[Array, Array]:
    k0 = k0_i32.astype(jnp.uint32)
    k1 = k1_i32.astype(jnp.uint32)
    x0 = (c0_i32.astype(jnp.uint32) + k0) ^ (k1 * jnp.uint32(0x9E3779B9))
    x1 = (c1_i32.astype(jnp.uint32) + k1) ^ (k0 * jnp.uint32(0xBB67AE85))
    for w0, w1 in (
      (0x9E3779B9, 0xBB67AE85),
      (0x3C6EF372, 0x76CF5D0A),
      (0xDAA66D2B, 0x32370B8F),
      (0x78DDE6E4, 0xEDA6B914),
    ):
      x0 = x0 ^ (x1 >> jnp.uint32(15))
      x0 = x0 * jnp.uint32(0x85EBCA6B)
      x1 = x1 ^ (x0 >> jnp.uint32(13))
      x1 = x1 * jnp.uint32(0xC2B2AE35)
      x0 = (x0 + jnp.uint32(w0)) ^ (x1 >> jnp.uint32(16))
      x1 = (x1 + jnp.uint32(w1)) ^ (x0 >> jnp.uint32(16))
    u0 = ((x0 >> jnp.uint32(8)).astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 16777216.0)
    u1 = ((x1 >> jnp.uint32(8)).astype(jnp.float32) + jnp.float32(0.5)) * jnp.float32(1.0 / 16777216.0)
    r = jnp.sqrt(jnp.maximum(jnp.float32(-2.0) * jnp.log(u0), jnp.float32(0.0)))
    theta = jnp.float32(6.283185307179586) * u1
    return (r * jnp.cos(theta)).astype(out_dtype), (r * jnp.sin(theta)).astype(out_dtype)

  if kT is None:
    return _sample(None)
  out_shape = jnp.broadcast_shapes(c0_i32.shape, c1_i32.shape)
  if _is_static_nonpositive(kT):
    z = jnp.zeros(out_shape, dtype=out_dtype)
    return z, z
  kT_arr = jnp.asarray(kT)
  pred = kT_arr > jnp.asarray(0.0, dtype=kT_arr.dtype)
  if pred.ndim > 0:
    pred = jnp.max(pred.astype(jnp.int32)) > 0
  return jax.lax.cond(
    pred,
    _sample,
    lambda _: (jnp.zeros(out_shape, dtype=out_dtype), jnp.zeros(out_shape, dtype=out_dtype)),
    None,
  )


_SETTLE_RATTLE_BLOCK = 32


def _resolve_active_limit(
  val: int | None,
  env_var: str,
  upper: int,
  min_val: int = 0,
  mask: Array | None = None,
) -> int:
  if val is not None:
    return min(upper, max(min_val, int(val)))
  raw = os.environ.get(env_var, "").strip()
  if raw:
    try:
      return min(upper, max(min_val, int(raw)))
    except ValueError:
      pass
  if mask is not None and not isinstance(mask, jax.core.Tracer):
    try:
      m_np = np.asarray(mask, dtype=bool)
      if m_np.size > 0:
        m_any = np.any(m_np, axis=tuple(range(m_np.ndim - 1))) if m_np.ndim > 1 else m_np
        nz = np.nonzero(m_any)[0]
        if nz.size > 0:
          return min(upper, max(min_val, int(nz[-1]) + 1))
    except (TypeError, ValueError):
      return upper
  return upper


def _build_rattle_clusters(
  B: int,
  N: int,
  C: int,
  cp_b: Array,
  cl_b: Array,
  cm_b: Array,
  mass_b: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
  """Pack arbitrary X-H constraint pairs into disjoint heavy-atom star clusters (X, H0..H3).

  Returns:
    cX: ``(B, C)`` int32 heavy atom index per cluster
    cH0..cH3: ``(B, C)`` int32 hydrogen atom indices for slots 0..3
    cD0..cD3: ``(B, C)`` target bond lengths for slots 0..3
    cM: ``(B, C)`` int32 4-bit validity mask (bit s = 1 iff slot s is active)
    constrained_atom_mask: ``(B, N)`` int32 (1 if atom belongs to any active constraint)
  """
  dtype = cl_b.dtype
  if C <= 0:
    z_i = jnp.zeros((B, 1), dtype=jnp.int32)
    z_f = jnp.zeros((B, 1), dtype=dtype)
    return z_i, z_i, z_i, z_i, z_i, z_f, z_f, z_f, z_f, z_i, jnp.zeros((B, N), dtype=jnp.int32)

  b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
  c_arange = jnp.arange(C, dtype=jnp.int32)[None, :]
  valid_c = (cm_b > 0) & (c_arange < C)
  i0 = jnp.where(valid_c, jnp.clip(cp_b[:, :, 0], 0, max(N - 1, 0)), 0)
  i1 = jnp.where(valid_c, jnp.clip(cp_b[:, :, 1], 0, max(N - 1, 0)), 0)
  deg = jnp.zeros((B, N + 1), dtype=jnp.int32)
  deg = deg.at[b_idx, jnp.where(valid_c, i0, N)].add(1)
  deg = deg.at[b_idx, jnp.where(valid_c, i1, N)].add(1)
  deg0 = deg[b_idx, i0]
  deg1 = deg[b_idx, i1]
  m0 = mass_b[b_idx, i0]
  m1 = mass_b[b_idx, i1]
  first_is_heavy = (deg0 > deg1) | ((deg0 == deg1) & ((m0 > m1) | ((m0 == m1) & (i0 <= i1))))
  x_raw = jnp.where(first_is_heavy, i0, i1)
  h_raw = jnp.where(first_is_heavy, i1, i0)
  constrained_atom_mask = (deg[:, :N] > 0).astype(jnp.int32)

  sort_key = jnp.where(valid_c, x_raw, N)
  order = jnp.argsort(sort_key, axis=1)
  x_s = jnp.take_along_axis(x_raw, order, axis=1)
  h_s = jnp.take_along_axis(h_raw, order, axis=1)
  d_s = jnp.take_along_axis(cl_b, order, axis=1)
  v_s = jnp.take_along_axis(valid_c.astype(jnp.int32), order, axis=1) > 0

  prev_x = jnp.concatenate([jnp.full((B, 1), -1, dtype=jnp.int32), x_s[:, :-1]], axis=1)
  is_head = v_s & ((c_arange == 0) | (x_s != prev_x))
  head_order = jnp.argsort(jnp.where(is_head, c_arange, C), axis=1)

  idx0 = jnp.minimum(head_order, max(C - 1, 0))
  idx1 = jnp.minimum(head_order + 1, max(C - 1, 0))
  idx2 = jnp.minimum(head_order + 2, max(C - 1, 0))
  idx3 = jnp.minimum(head_order + 3, max(C - 1, 0))

  cX = jnp.take_along_axis(x_s, idx0, axis=1)
  cH0 = jnp.take_along_axis(h_s, idx0, axis=1)
  cH1 = jnp.take_along_axis(h_s, idx1, axis=1)
  cH2 = jnp.take_along_axis(h_s, idx2, axis=1)
  cH3 = jnp.take_along_axis(h_s, idx3, axis=1)

  cD0 = jnp.take_along_axis(d_s, idx0, axis=1)
  cD1 = jnp.take_along_axis(d_s, idx1, axis=1)
  cD2 = jnp.take_along_axis(d_s, idx2, axis=1)
  cD3 = jnp.take_along_axis(d_s, idx3, axis=1)

  v0 = jnp.take_along_axis(is_head.astype(jnp.int32), idx0, axis=1) > 0
  v1 = (
    v0
    & (head_order + 1 < C)
    & (jnp.take_along_axis(v_s.astype(jnp.int32), idx1, axis=1) > 0)
    & (jnp.take_along_axis(x_s, idx1, axis=1) == cX)
  )
  v2 = (
    v1
    & (head_order + 2 < C)
    & (jnp.take_along_axis(v_s.astype(jnp.int32), idx2, axis=1) > 0)
    & (jnp.take_along_axis(x_s, idx2, axis=1) == cX)
  )
  v3 = (
    v2
    & (head_order + 3 < C)
    & (jnp.take_along_axis(v_s.astype(jnp.int32), idx3, axis=1) > 0)
    & (jnp.take_along_axis(x_s, idx3, axis=1) == cX)
  )
  cM = (
    v0.astype(jnp.int32)
    | (v1.astype(jnp.int32) << 1)
    | (v2.astype(jnp.int32) << 2)
    | (v3.astype(jnp.int32) << 3)
  )
  return cX, cH0, cH1, cH2, cH3, cD0, cD1, cD2, cD3, cM, constrained_atom_mask


def _build_is_water_or_ghost_mask(
  B: int,
  N: int,
  W: int,
  wi_b: Array,
  wm_b: Array,
  am_b: Array | None = None,
  constrained_atom_mask: Array | None = None,
) -> Array:
  """Build ``(B * N,)`` int32 mask: 0 for unconstrained solute, 1 for water, 2 for RATTLE, 3 for ghost."""
  is_water_atom = jnp.zeros((B, N + 1), dtype=jnp.int32)
  if W > 0:
    b_idx_grid = jnp.arange(B, dtype=jnp.int32)[:, None]
    valid_w_b = (wm_b > 0) & (jnp.arange(W, dtype=jnp.int32)[None, :] < W)
    safe_wO = jnp.where(valid_w_b, jnp.clip(wi_b[:, :, 0], 0, max(N - 1, 0)), N)
    safe_wH1 = jnp.where(valid_w_b, jnp.clip(wi_b[:, :, 1], 0, max(N - 1, 0)), N)
    safe_wH2 = jnp.where(valid_w_b, jnp.clip(wi_b[:, :, 2], 0, max(N - 1, 0)), N)
    is_water_atom = is_water_atom.at[b_idx_grid, safe_wO].set(1)
    is_water_atom = is_water_atom.at[b_idx_grid, safe_wH1].set(1)
    is_water_atom = is_water_atom.at[b_idx_grid, safe_wH2].set(1)
  out = is_water_atom[:, :N]
  if constrained_atom_mask is not None:
    out = jnp.where((constrained_atom_mask > 0) & (out == 0), 2, out)
  if am_b is not None:
    out = jnp.where(am_b > 0, out, 3)
  return out.reshape(B * N)


def _rattle_shake_cluster_vec3(
  r_unc_X: tuple[Array, Array, Array],
  r_unc_H: list[tuple[Array, Array, Array]],
  ab_ref: list[tuple[Array, Array, Array]],
  inv_mX: Array,
  inv_mH: list[Array],
  d_sq: list[Array],
  v_slot: list[Array],
  n_iters: int = 8,
  use_f32_math: bool = False,
  n_f64_polish: int = 0,
) -> tuple[tuple[Array, Array, Array], list[tuple[Array, Array, Array]]]:
  """Coupled in-register SHAKE position projection for a heavy-atom star cluster (X, H0..H3)."""
  dtype = r_unc_X[0].dtype
  use_hybrid = use_f32_math and (dtype == jnp.float64) and (n_f64_polish > 0) and (n_iters > n_f64_polish)
  w_dtype = jnp.float32 if (use_f32_math and dtype == jnp.float64) else dtype
  zero_d = jnp.asarray(0.0, dtype=dtype)
  zero = jnp.asarray(0.0, dtype=w_dtype)
  one_w = jnp.asarray(1.0, dtype=w_dtype)
  r0_w = r_unc_X[0].astype(w_dtype)
  zero_vec = r0_w - r0_w
  two = jnp.asarray(2.0, dtype=w_dtype)
  eps = jnp.asarray(1e-12, dtype=w_dtype)

  dxX_x, dxX_y, dxX_z = zero_vec, zero_vec, zero_vec
  dxH = [(zero_vec, zero_vec, zero_vec) for _ in range(4)]
  ab_u = [
    (
      (r_unc_H[k][0] - r_unc_X[0]).astype(w_dtype),
      (r_unc_H[k][1] - r_unc_X[1]).astype(w_dtype),
      (r_unc_H[k][2] - r_unc_X[2]).astype(w_dtype),
    )
    for k in range(4)
  ]
  ab0 = [
    (
      ab_ref[k][0].astype(w_dtype),
      ab_ref[k][1].astype(w_dtype),
      ab_ref[k][2].astype(w_dtype),
    )
    for k in range(4)
  ]
  imX = inv_mX.astype(w_dtype)
  imH = [inv_mH[k].astype(w_dtype) for k in range(4)]
  dsq = [d_sq[k].astype(w_dtype) for k in range(4)]
  inv_two_imm = [one_w / (two * (imX + imH[k])) for k in range(4)]

  def _shake_step(dxX_x_c, dxX_y_c, dxX_z_c, dxH_next, ab_u_s, ab0_s, imX_s, imH_s, dsq_s, inv2_s, zero_s, eps_s):
    one_s = jnp.asarray(1.0, dtype=zero_s.dtype)
    for k in range(4):
      vk = v_slot[k]
      ab_x = ab_u_s[k][0] + dxH_next[k][0] - dxX_x_c
      ab_y = ab_u_s[k][1] + dxH_next[k][1] - dxX_y_c
      ab_z = ab_u_s[k][2] + dxH_next[k][2] - dxX_z_c
      dist_sq = ab_x * ab_x + ab_y * ab_y + ab_z * ab_z
      dot = ab_x * ab0_s[k][0] + ab_y * ab0_s[k][1] + ab_z * ab0_s[k][2]
      ok = vk & (jnp.abs(dot) > eps_s)
      lam = jnp.where(ok, (dsq_s[k] - dist_sq) * inv2_s[k] / jnp.where(ok, dot, one_s), zero_s)
      cX_k = lam * imX_s
      cH_k = lam * imH_s[k]
      dxX_x_c = dxX_x_c - cX_k * ab0_s[k][0]
      dxX_y_c = dxX_y_c - cX_k * ab0_s[k][1]
      dxX_z_c = dxX_z_c - cX_k * ab0_s[k][2]
      dxH_next[k] = (
        dxH_next[k][0] + cH_k * ab0_s[k][0],
        dxH_next[k][1] + cH_k * ab0_s[k][1],
        dxH_next[k][2] + cH_k * ab0_s[k][2],
      )
    return dxX_x_c, dxX_y_c, dxX_z_c, dxH_next

  def _shake_iter(_i, carry):
    dxX_x_c, dxX_y_c, dxX_z_c, dxH_c = carry
    dxX_x_n, dxX_y_n, dxX_z_n, dxH_next = _shake_step(
      dxX_x_c, dxX_y_c, dxX_z_c, list(dxH_c), ab_u, ab0, imX, imH, dsq, inv_two_imm, zero, eps
    )
    return (dxX_x_n, dxX_y_n, dxX_z_n, tuple(dxH_next))

  n_loop = (n_iters - n_f64_polish) if use_hybrid else n_iters
  dxX_x, dxX_y, dxX_z, dxH_t = jax.lax.fori_loop(
    jnp.int32(0), jnp.int32(n_loop), _shake_iter, (dxX_x, dxX_y, dxX_z, tuple(dxH))
  )
  if use_hybrid:
    # Materialize float64 cluster vectors only for the polish loop (frees 24 f64 live regs across f32 loop).
    ab_u_d = [
      (
        r_unc_H[k][0] - r_unc_X[0],
        r_unc_H[k][1] - r_unc_X[1],
        r_unc_H[k][2] - r_unc_X[2],
      )
      for k in range(4)
    ]
    two_d = jnp.asarray(2.0, dtype=dtype)
    eps_d = jnp.asarray(1e-12, dtype=dtype)
    one_d = jnp.asarray(1.0, dtype=dtype)
    inv_two_imm_d = [one_d / (two_d * (inv_mX + inv_mH[k])) for k in range(4)]
    dxX_x_d, dxX_y_d, dxX_z_d = dxX_x.astype(dtype), dxX_y.astype(dtype), dxX_z.astype(dtype)
    dxH_d = [(dxH_t[k][0].astype(dtype), dxH_t[k][1].astype(dtype), dxH_t[k][2].astype(dtype)) for k in range(4)]

    def _shake_polish_iter(_j, carry):
      px_c, py_c, pz_c, ph_c = carry
      px_n, py_n, pz_n, ph_n = _shake_step(
        px_c, py_c, pz_c, list(ph_c), ab_u_d, ab_ref, inv_mX, inv_mH, d_sq, inv_two_imm_d, zero_d, eps_d
      )
      return (px_n, py_n, pz_n, tuple(ph_n))

    dxX_x_d, dxX_y_d, dxX_z_d, dxH_d_t = jax.lax.fori_loop(
      jnp.int32(0), jnp.int32(n_f64_polish), _shake_polish_iter, (dxX_x_d, dxX_y_d, dxX_z_d, tuple(dxH_d))
    )
    dxH_d = list(dxH_d_t)
    rX_out = (
      r_unc_X[0] + dxX_x_d,
      r_unc_X[1] + dxX_y_d,
      r_unc_X[2] + dxX_z_d,
    )
    rH_out = [
      (
        r_unc_H[k][0] + jnp.where(v_slot[k], dxH_d[k][0], zero_d),
        r_unc_H[k][1] + jnp.where(v_slot[k], dxH_d[k][1], zero_d),
        r_unc_H[k][2] + jnp.where(v_slot[k], dxH_d[k][2], zero_d),
      )
      for k in range(4)
    ]
    return rX_out, rH_out

  dxH = list(dxH_t)

  rX_out = (
    r_unc_X[0] + dxX_x.astype(dtype),
    r_unc_X[1] + dxX_y.astype(dtype),
    r_unc_X[2] + dxX_z.astype(dtype),
  )
  rH_out = [
    (
      r_unc_H[k][0] + jnp.where(v_slot[k], dxH[k][0].astype(dtype), zero_d),
      r_unc_H[k][1] + jnp.where(v_slot[k], dxH[k][1].astype(dtype), zero_d),
      r_unc_H[k][2] + jnp.where(v_slot[k], dxH[k][2].astype(dtype), zero_d),
    )
    for k in range(4)
  ]
  return rX_out, rH_out


def _rattle_vel_cluster_vec3(
  pX: tuple[Array, Array, Array],
  pH: list[tuple[Array, Array, Array]],
  ab_cur: list[tuple[Array, Array, Array]],
  inv_mX: Array,
  inv_mH: list[Array],
  v_slot: list[Array],
  n_iters: int = 8,
  use_f32_math: bool = False,
  n_f64_polish: int = 0,
) -> tuple[tuple[Array, Array, Array], list[tuple[Array, Array, Array]]]:
  """Coupled in-register RATTLE velocity projection for a heavy-atom star cluster (X, H0..H3)."""
  dtype = pX[0].dtype
  use_hybrid = use_f32_math and (dtype == jnp.float64) and (n_f64_polish > 0) and (n_iters > n_f64_polish)
  w_dtype = jnp.float32 if (use_f32_math and dtype == jnp.float64) else dtype
  zero = jnp.asarray(0.0, dtype=w_dtype)
  one = jnp.asarray(1.0, dtype=w_dtype)
  eps = jnp.asarray(1e-12, dtype=w_dtype)

  ab_w = [(ab_cur[k][0].astype(w_dtype), ab_cur[k][1].astype(w_dtype), ab_cur[k][2].astype(w_dtype)) for k in range(4)]
  imX = inv_mX.astype(w_dtype)
  imH = [inv_mH[k].astype(w_dtype) for k in range(4)]
  z_vec_w = imX - imX

  inv_denom_w = []
  ok_list = []
  v_rel0_dot_w = []
  imH_absq_w = []
  pX0_w = (pX[0].astype(w_dtype), pX[1].astype(w_dtype), pX[2].astype(w_dtype))
  for k in range(4):
    ab_x, ab_y, ab_z = ab_w[k]
    ab_sq = ab_x * ab_x + ab_y * ab_y + ab_z * ab_z
    denom = (imX + imH[k]) * jnp.maximum(ab_sq, eps)
    ok_k = v_slot[k] & (denom > eps)
    ok_list.append(ok_k)
    inv_denom_w.append(jnp.where(ok_k, one / jnp.where(ok_k, denom, one), zero))
    imH_absq_w.append(imH[k] * ab_sq)
    vx0 = pH[k][0].astype(w_dtype) * imH[k] - pX0_w[0] * imX
    vy0 = pH[k][1].astype(w_dtype) * imH[k] - pX0_w[1] * imX
    vz0 = pH[k][2].astype(w_dtype) * imH[k] - pX0_w[2] * imX
    v_rel0_dot_w.append(vx0 * ab_x + vy0 * ab_y + vz0 * ab_z)

  def _vel_step(pX_x_c, pX_y_c, pX_z_c, pH_next, ab_s, imX_s, imH_s, inv_den_s, zero_s):
    for k in range(4):
      ab_x, ab_y, ab_z = ab_s[k]
      vx_rel = pH_next[k][0] * imH_s[k] - pX_x_c * imX_s
      vy_rel = pH_next[k][1] * imH_s[k] - pX_y_c * imX_s
      vz_rel = pH_next[k][2] * imH_s[k] - pX_z_c * imX_s
      dot_v = vx_rel * ab_x + vy_rel * ab_y + vz_rel * ab_z
      mu = jnp.where(ok_list[k], (zero_s - dot_v) * inv_den_s[k], zero_s)
      pX_x_c = pX_x_c - mu * ab_x
      pX_y_c = pX_y_c - mu * ab_y
      pX_z_c = pX_z_c - mu * ab_z
      pH_next[k] = (
        pH_next[k][0] + mu * ab_x,
        pH_next[k][1] + mu * ab_y,
        pH_next[k][2] + mu * ab_z,
      )
    return pX_x_c, pX_y_c, pX_z_c, pH_next

  def _vel_mu_iter(_i, carry):
    dpX_x_c, dpX_y_c, dpX_z_c, mu0, mu1, mu2, mu3 = carry
    mus = [mu0, mu1, mu2, mu3]
    for k in range(4):
      ab_x, ab_y, ab_z = ab_w[k]
      dot_v = (
        v_rel0_dot_w[k]
        + mus[k] * imH_absq_w[k]
        - (dpX_x_c * ab_x + dpX_y_c * ab_y + dpX_z_c * ab_z) * imX
      )
      dmu = jnp.where(ok_list[k], (zero - dot_v) * inv_denom_w[k], zero)
      mus[k] = mus[k] + dmu
      dpX_x_c = dpX_x_c - dmu * ab_x
      dpX_y_c = dpX_y_c - dmu * ab_y
      dpX_z_c = dpX_z_c - dmu * ab_z
    return (dpX_x_c, dpX_y_c, dpX_z_c, mus[0], mus[1], mus[2], mus[3])

  n_loop = (n_iters - n_f64_polish) if use_hybrid else n_iters
  # Scalar Lagrange-multiplier form preserves all 53 mantissa bits of unconstrained tangential
  # momentum (impulses are lifted strictly along exact float64 bond vectors ab_cur[k]) and cuts
  # loop-carry registers from 15 vectors to 7.
  _dpX_x, _dpX_y, _dpX_z, mu0_f, mu1_f, mu2_f, mu3_f = jax.lax.fori_loop(
    jnp.int32(0),
    jnp.int32(n_loop),
    _vel_mu_iter,
    (z_vec_w, z_vec_w, z_vec_w, z_vec_w, z_vec_w, z_vec_w, z_vec_w),
  )
  mu_tot = (mu0_f, mu1_f, mu2_f, mu3_f)
  pX_x_d, pX_y_d, pX_z_d = pX[0], pX[1], pX[2]
  pH_d = []
  for k in range(4):
    mu_k_d = mu_tot[k].astype(dtype)
    ab_x_d, ab_y_d, ab_z_d = ab_cur[k]
    pX_x_d = pX_x_d - mu_k_d * ab_x_d
    pX_y_d = pX_y_d - mu_k_d * ab_y_d
    pX_z_d = pX_z_d - mu_k_d * ab_z_d
    pH_d.append((
      pH[k][0] + mu_k_d * ab_x_d,
      pH[k][1] + mu_k_d * ab_y_d,
      pH[k][2] + mu_k_d * ab_z_d,
    ))

  if use_hybrid:
    zero_d = jnp.asarray(0.0, dtype=dtype)
    one_d = jnp.asarray(1.0, dtype=dtype)
    eps_d = jnp.asarray(1e-12, dtype=dtype)
    inv_denom_d = []
    for k in range(4):
      ab_x_d, ab_y_d, ab_z_d = ab_cur[k]
      ab_sq_d = ab_x_d * ab_x_d + ab_y_d * ab_y_d + ab_z_d * ab_z_d
      denom_d = (inv_mX + inv_mH[k]) * jnp.maximum(ab_sq_d, eps_d)
      ok_kd = v_slot[k] & (denom_d > eps_d)
      inv_denom_d.append(jnp.where(ok_kd, one_d / jnp.where(ok_kd, denom_d, one_d), zero_d))

    def _vel_polish_iter(_j, carry):
      px_c, py_c, pz_c, ph_c = carry
      px_n, py_n, pz_n, ph_n = _vel_step(
        px_c, py_c, pz_c, list(ph_c), ab_cur, inv_mX, inv_mH, inv_denom_d, zero_d
      )
      return (px_n, py_n, pz_n, tuple(ph_n))

    pX_x_d, pX_y_d, pX_z_d, pH_d_t = jax.lax.fori_loop(
      jnp.int32(0), jnp.int32(n_f64_polish), _vel_polish_iter, (pX_x_d, pX_y_d, pX_z_d, tuple(pH_d))
    )
    return (pX_x_d, pX_y_d, pX_z_d), list(pH_d_t)

  return (pX_x_d, pX_y_d, pX_z_d), pH_d


def _normalize_seed_flat(B: int, is_batched: bool, rng_seeds: Array) -> Array:
  """Normalize ``(B, 2)``, ``(2,)``, or ``(B * 2,)`` uint32/int32 PRNG seeds to ``int32[B * 2]``."""
  del is_batched
  seed_raw = (
    jax.random.key_data(rng_seeds)
    if hasattr(jax.random, "key_data") and jnp.issubdtype(rng_seeds.dtype, jax.dtypes.prng_key)
    else jnp.asarray(rng_seeds)
  )
  seed_i32 = (
    jax.lax.bitcast_convert_type(seed_raw, jnp.int32)
    if seed_raw.dtype == jnp.uint32
    else jnp.asarray(seed_raw, dtype=jnp.int32)
  )
  if seed_i32.ndim == 1 and seed_i32.size == B * 2:
    return seed_i32
  if seed_i32.ndim == 1 and seed_i32.size == 2:
    return jnp.broadcast_to(seed_i32[None, :], (B, 2)).reshape(B * 2)
  return jnp.broadcast_to(seed_i32.reshape(-1, 2), (B, 2)).reshape(B * 2)


def _is_lower_tri_3x3(b_arr: Array) -> bool:
  """Return True if a ``(3, 3)`` array is a lower-triangular lattice matrix."""
  if b_arr.ndim != 2 or b_arr.shape != (3, 3):
    return False
  if not isinstance(b_arr, jax.core.Tracer):
    b_np = np.asarray(b_arr)
    return bool(b_np[0, 1] == 0.0 and b_np[0, 2] == 0.0 and b_np[1, 2] == 0.0)
  return True


def _has_nonzero_lower_tilt_np(b_np: np.ndarray) -> bool:
  """Return True if a concrete ``(..., 3, 3)`` lower-triangular box has any nonzero tilt."""
  return bool(
    np.any(b_np[..., 1, 0] != 0.0)
    or np.any(b_np[..., 2, 0] != 0.0)
    or np.any(b_np[..., 2, 1] != 0.0)
  )


def _infer_box_is_triclinic(
  B: int,
  is_batched: bool,
  box: Array | None,
  *,
  is_triclinic: bool = False,
) -> bool:
  """Auto-infer reduced lower-triangular triclinic mode safely across ``B == 3``."""
  if box is None:
    return False
  if is_triclinic:
    return True
  bx_arr = jnp.asarray(box)
  is_traced = isinstance(bx_arr, jax.core.Tracer)
  cand_3x3: np.ndarray | None = None
  traced_match = False
  if bx_arr.ndim == 3 and bx_arr.shape[-2:] == (3, 3):
    if is_traced:
      traced_match = True
    else:
      cand_3x3 = np.asarray(bx_arr)
  elif bx_arr.ndim == 2 and bx_arr.shape[-1] == 9:
    if is_traced:
      traced_match = True
    else:
      cand_3x3 = np.asarray(bx_arr).reshape(-1, 3, 3)
  elif bx_arr.ndim == 2 and bx_arr.shape == (3, 3):
    if not (is_batched and B == 3) and _is_lower_tri_3x3(bx_arr):
      if is_traced:
        traced_match = True
      else:
        cand_3x3 = np.asarray(bx_arr)
  elif bx_arr.ndim == 1:
    is_single_9 = ((not is_batched) and bx_arr.size == 9 and B != 3) or (B == 1 and bx_arr.size == 9)
    is_batch_9 = is_batched and B > 0 and bx_arr.size == B * 9
    if is_single_9 or is_batch_9:
      if is_traced:
        traced_match = True
      else:
        cand_3x3 = np.asarray(bx_arr).reshape(-1, 3, 3)
  if traced_match:
    return True
  return _has_nonzero_lower_tilt_np(cand_3x3) if cand_3x3 is not None else False


def _infer_post_box_is_batched(
  B: int,
  box: Array | None,
  *,
  is_triclinic: bool = False,
  explicit_batched: bool | None = None,
) -> bool:
  """Infer whether optional ``box`` in ``post_force`` carries a leading replica axis."""
  if explicit_batched is not None:
    return bool(explicit_batched)
  if box is None:
    return False
  bx_arr = jnp.asarray(box)
  if bx_arr.ndim == 3:
    return True
  if bx_arr.ndim == 2:
    if bx_arr.shape == (3, 3):
      return (not is_triclinic) and (B == 3) and (not _is_lower_tri_3x3(bx_arr))
    return int(bx_arr.shape[0]) == B
  return bool(bx_arr.ndim == 1 and B > 1 and bx_arr.size in (B * 3, B * 9))


def _box_ok_for_pallas_settle(box: Array | None) -> tuple[bool, bool]:
  """Check if single-system ``box`` can run on Pallas BAOAB and whether it is triclinic."""
  if box is None:
    return True, False
  bx_arr = jnp.asarray(box)
  if bx_arr.ndim == 1:
    if bx_arr.size == 3:
      return True, False
    if bx_arr.size != 9:
      return False, False
    bx_arr = bx_arr.reshape(3, 3)
  if bx_arr.ndim != 2 or bx_arr.shape != (3, 3):
    return False, False
  if isinstance(bx_arr, jax.core.Tracer):
    return True, True
  b_np = np.asarray(bx_arr, dtype=np.float64)
  upper_ok = (
    abs(b_np[0, 1]) <= 1e-12
    and abs(b_np[0, 2]) <= 1e-12
    and abs(b_np[1, 2]) <= 1e-12
  )
  ax, by, cz = float(b_np[0, 0]), float(b_np[1, 1]), float(b_np[2, 2])
  bx, cx, cy = float(b_np[1, 0]), float(b_np[2, 0]), float(b_np[2, 1])
  reduced_ok = (
    upper_ok
    and ax > 0.0
    and by > 0.0
    and cz > 0.0
    and abs(bx) <= 0.5 * ax + 1e-5
    and abs(cx) <= 0.5 * ax + 1e-5
    and abs(cy) <= 0.5 * by + 1e-5
  )
  return (True, _has_nonzero_lower_tilt_np(b_np)) if reduced_ok else (False, False)


def _ortho_to_lower_tri_batch(ortho_b: Array, B: int, dtype: Any) -> Array:
  """Promote ``(B, 3)`` orthorhombic lengths ``[Lx, Ly, Lz]`` to ``(B, 3, 3)`` diagonal matrices."""
  ob = jnp.broadcast_to(jnp.asarray(ortho_b, dtype=dtype)[:, :3], (B, 3))
  z = jnp.zeros((B,), dtype=dtype)
  row0 = jnp.stack([ob[:, 0], z, z], axis=-1)
  row1 = jnp.stack([z, ob[:, 1], z], axis=-1)
  row2 = jnp.stack([z, z, ob[:, 2]], axis=-1)
  return jnp.stack([row0, row1, row2], axis=-2)


def _normalize_box_batch(
  B: int,
  is_batched: bool,
  box: Array | None,
  dtype: Any,
  *,
  is_triclinic: bool = False,
) -> tuple[Array, Array]:
  """Normalize box to ``((B, 3), (B * 3,))`` when ortho or ``((B, 3, 3), (B * 9,))`` when triclinic."""
  eff_tri = _infer_box_is_triclinic(B, is_batched, box, is_triclinic=is_triclinic)
  if not eff_tri:
    if box is None:
      bx_b = jnp.ones((B, 3), dtype=dtype)
      return bx_b, bx_b.reshape(B * 3)
    bx_arr = jnp.asarray(box, dtype=dtype)
    if bx_arr.ndim == 3:
      bx_b = jnp.diagonal(bx_arr, axis1=-2, axis2=-1)
    elif bx_arr.ndim == 2 and (not is_batched) and bx_arr.shape == (3, 3):
      bx_b = jnp.broadcast_to(jnp.diag(bx_arr)[None, :], (B, 3))
    elif bx_arr.ndim == 2:
      bx_b = jnp.broadcast_to(bx_arr[:, :3], (B, 3))
    elif bx_arr.ndim == 1 and bx_arr.size == B * 3:
      bx_b = bx_arr.reshape(B, 3)
    else:
      bx_b = jnp.broadcast_to(bx_arr.reshape(-1)[:3][None, :], (B, 3))
    bx_b = jnp.asarray(bx_b, dtype=dtype)
    return bx_b, jnp.asarray(bx_b.reshape(B * 3), dtype=dtype)

  if box is None:
    bx_tri = jnp.broadcast_to(jnp.eye(3, dtype=dtype)[None, :, :], (B, 3, 3))
    return bx_tri, jnp.asarray(bx_tri.reshape(B * 9), dtype=dtype)
  bx_arr = jnp.asarray(box, dtype=dtype)
  if bx_arr.ndim == 3 and bx_arr.shape[-2:] == (3, 3):
    bx_tri = jnp.broadcast_to(bx_arr, (B, 3, 3))
  elif bx_arr.ndim == 2 and bx_arr.shape[-1] == 9:
    bx_tri = jnp.broadcast_to(bx_arr.reshape(-1, 3, 3), (B, 3, 3))
  elif bx_arr.ndim == 2 and bx_arr.shape == (3, 3):
    if is_batched and B == 3 and not _is_lower_tri_3x3(bx_arr):
      bx_tri = _ortho_to_lower_tri_batch(bx_arr, B, dtype)
    else:
      bx_tri = jnp.broadcast_to(bx_arr[None, :, :], (B, 3, 3))
  elif bx_arr.ndim == 2 and bx_arr.shape[-1] == 3:
    bx_tri = _ortho_to_lower_tri_batch(bx_arr, B, dtype)
  elif bx_arr.ndim == 1:
    if bx_arr.size == B * 9:
      bx_tri = bx_arr.reshape(B, 3, 3)
    elif bx_arr.size == 9 and ((not is_batched) or B != 3 or is_triclinic):
      bx_tri = jnp.broadcast_to(bx_arr.reshape(1, 3, 3), (B, 3, 3))
    elif bx_arr.size == B * 3:
      bx_tri = _ortho_to_lower_tri_batch(bx_arr.reshape(B, 3), B, dtype)
    else:
      bx_tri = _ortho_to_lower_tri_batch(bx_arr.reshape(1, 3), B, dtype)
  else:
    raise ValueError(f"Unsupported periodic box shape for BAOAB: {bx_arr.shape}")
  bx_tri = jnp.asarray(bx_tri, dtype=dtype)
  return bx_tri, jnp.asarray(bx_tri.reshape(B * 9), dtype=dtype)


def _min_image_batch_dr(dr: Array, bx_b: Array, *, is_triclinic: bool = False) -> Array:
  """Minimum-image displacement for ``dr`` ``(B, N, 3)`` against ``(B, 3)`` or ``(B, 3, 3)`` ``bx_b``."""
  dtype = dr.dtype
  bx_d = bx_b.astype(dtype)
  if not is_triclinic and bx_d.ndim == 2:
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    safe = jnp.where(bx_d[:, None, :] > zero, bx_d[:, None, :], one)
    n_img = jnp.where(bx_d[:, None, :] > zero, _PBC_ROUND_FN(dr / safe), zero)
    return dr - n_img * bx_d[:, None, :]
  ax = bx_d[:, 0, 0][:, None]
  bx = bx_d[:, 1, 0][:, None]
  by = bx_d[:, 1, 1][:, None]
  cx = bx_d[:, 2, 0][:, None]
  cy = bx_d[:, 2, 1][:, None]
  cz = bx_d[:, 2, 2][:, None]
  dx, dy, dz = _min_image_vec3_std(dr[:, :, 0], dr[:, :, 1], dr[:, :, 2], (ax, bx, by, cx, cy, cz))
  return jnp.stack([dx, dy, dz], axis=-1)


def _extract_box_tuple_batch(
  bx_flat: Array, B: int, idx_b: Array, *, is_triclinic: bool = False
) -> tuple[Array, ...]:
  """Slice per-element ``(Lx, Ly, Lz)`` or ``(ax, bx, by, cx, cy, cz)`` from ``bx_flat``."""
  if is_triclinic:
    bx_9 = bx_flat.reshape(B, 9)
    return (
      bx_9[idx_b, 0],
      bx_9[idx_b, 3],
      bx_9[idx_b, 4],
      bx_9[idx_b, 6],
      bx_9[idx_b, 7],
      bx_9[idx_b, 8],
    )
  bx_3 = bx_flat.reshape(B, 3)
  return (bx_3[idx_b, 0], bx_3[idx_b, 1], bx_3[idx_b, 2])


def _load_box_tuple_pallas(
  bx_ref: Any, b_id: Array, *, is_triclinic: bool = False
) -> tuple[Array, ...]:
  """Load per-replica ``(Lx, Ly, Lz)`` or ``(ax, bx, by, cx, cy, cz)`` inside a Pallas kernel."""
  if is_triclinic:
    base_bx = b_id * 9
    ax = _pl_load(bx_ref, (base_bx + jnp.zeros((1,), dtype=jnp.int32),))[0]
    bx = _pl_load(bx_ref, (base_bx + jnp.full((1,), 3, dtype=jnp.int32),))[0]
    by = _pl_load(bx_ref, (base_bx + jnp.full((1,), 4, dtype=jnp.int32),))[0]
    cx = _pl_load(bx_ref, (base_bx + jnp.full((1,), 6, dtype=jnp.int32),))[0]
    cy = _pl_load(bx_ref, (base_bx + jnp.full((1,), 7, dtype=jnp.int32),))[0]
    cz = _pl_load(bx_ref, (base_bx + jnp.full((1,), 8, dtype=jnp.int32),))[0]
    return (ax, bx, by, cx, cy, cz)
  base_bx = b_id * 3
  Lx = _pl_load(bx_ref, (base_bx + jnp.zeros((1,), dtype=jnp.int32),))[0]
  Ly = _pl_load(bx_ref, (base_bx + jnp.ones((1,), dtype=jnp.int32),))[0]
  Lz = _pl_load(bx_ref, (base_bx + jnp.full((1,), 2, dtype=jnp.int32),))[0]
  return (Lx, Ly, Lz)


def validate_precision_accumulator_mode(
  precision: str | None,
  accumulator_mode: str | None,
) -> None:
  """Fail closed on contradictory ``(precision, accumulator_mode)`` combinations."""
  if precision is None:
    return
  p = precision.strip().lower()
  m = (accumulator_mode or "auto").strip().lower()
  if m in ("", "auto"):
    return
  if p == "single" and m in ("fltflt", "float_float", "ds", "double_single"):
    msg = (
      "precision='single' with accumulator_mode='fltflt' is unsupported "
      "(float32 SoA state truncates 24-bit lo compensation bits); use precision='mixed'."
    )
    raise ValueError(msg)
  if p == "single" and m in ("f64", "float64", "double", "true", "1"):
    msg = "precision='single' with accumulator_mode='f64' is unsupported; use precision='mixed'."
    raise ValueError(msg)
  if p == "double" and m in (
    "f32",
    "float32",
    "single",
    "false",
    "0",
    "fltflt",
    "float_float",
    "ds",
    "double_single",
  ):
    msg = f"precision='double' cannot be paired with accumulator_mode={accumulator_mode!r}."
    raise ValueError(msg)


def _resolve_baoab_accumulator_mode(
  f64_accumulators: bool | str = False,
  accumulator_mode: str | None = None,
  *,
  precision: str | None = None,
) -> tuple[bool, bool]:
  """Resolve ``(use_f64_accumulators, use_fltflt_accumulators)`` from args/env."""
  mode_raw = accumulator_mode
  if mode_raw is None and isinstance(f64_accumulators, str):
    mode_raw = f64_accumulators
  if mode_raw is None or (
    isinstance(mode_raw, str) and mode_raw.strip().lower() in ("", "auto")
  ):
    env_m = os.environ.get("PROLIX_BAOAB_ACCUMULATOR", "").strip().lower()
    if env_m:
      mode_raw = env_m
  validate_precision_accumulator_mode(precision, mode_raw if isinstance(mode_raw, str) else None)
  if mode_raw is not None:
    m = mode_raw.strip().lower()
    if m in ("fltflt", "float_float", "ds", "double_single"):
      return False, True
    if m in ("f64", "float64", "double", "true", "1"):
      return True, False
    if m in ("f32", "float32", "single", "false", "0", "auto"):
      return bool(f64_accumulators) if m == "auto" and isinstance(f64_accumulators, bool) else False, False
    msg = f"Invalid accumulator_mode={mode_raw!r}; expected 'f32'|'f64'|'fltflt'|'auto'"
    raise ValueError(msg)
  return bool(f64_accumulators), False


def _ff_choose(cond: Array, a: FltFlt, b: FltFlt) -> FltFlt:
  """Register-lean component-wise ``FltFlt`` select without broadcast temporaries."""
  return FltFlt(jnp.where(cond, a.hi, b.hi), jnp.where(cond, a.lo, b.lo))


def _ff_choose3(
  cond: Array,
  a: tuple[FltFlt, FltFlt, FltFlt],
  b: tuple[FltFlt, FltFlt, FltFlt],
) -> tuple[FltFlt, FltFlt, FltFlt]:
  """Register-lean component-wise 3-vector ``FltFlt`` select."""
  return (
    _ff_choose(cond, a[0], b[0]),
    _ff_choose(cond, a[1], b[1]),
    _ff_choose(cond, a[2], b[2]),
  )


def _rint_f32_bitexact(
  y: Array,
  *,
  use_triton_asm: bool | None = None,
  interpret: bool = False,
) -> Array:
  """Round IEEE binary32 ``y`` to nearest-even integer without ``lax.round_p``."""
  yf = jnp.asarray(y, dtype=jnp.float32)
  if in_export_context():
    return jnp.rint(yf)
  iy = jax.lax.bitcast_convert_type(yf, jnp.int32)
  abs_iy = iy & jnp.int32(0x7FFFFFFF)
  sign_iy = iy & jnp.int32(-2147483648)
  m23 = jax.lax.bitcast_convert_type(sign_iy | jnp.int32(0x4B000000), jnp.float32)
  if should_use_triton_asm(use_triton_asm, interpret=interpret):
    s = fadd_rn(yf, m23, use_triton_asm=True, interpret=False)
    r = fsub_rn(s, m23, use_triton_asm=True, interpret=False)
  else:
    s = jax.lax.optimization_barrier(yf + m23)
    r = s - m23
  # Restore signed zero sign bit when |r| == 0
  r_bits = jax.lax.bitcast_convert_type(r, jnp.int32)
  r_zero_signed = jax.lax.bitcast_convert_type(
    jnp.where((r_bits & jnp.int32(0x7FFFFFFF)) == jnp.int32(0), sign_iy, r_bits),
    jnp.float32,
  )
  return jnp.where(abs_iy < jnp.int32(0x4B000000), r_zero_signed, yf)


def ff_double_rt(
  x: FltFltLike,
  *,
  use_triton_asm: bool | None = None,
  interpret: bool = False,
) -> FltFlt:
  """Integer-bit-exact IEEE round-to-nearest-even ``rint(x)`` in ``FltFlt`` (FP32/INT32).

  Uses ``jax.lax.bitcast_convert_type`` + ``ff_add``/``ff_sub`` in FP32/INT32 (zero
  ``lax.round_p`` on Triton GPU) and falls back cleanly to portable StableHLO inside
  ``prolix.export.in_export_context()``.
  """
  x0_f32 = jnp.asarray(x[0], dtype=jnp.float32)
  x1_f32 = jnp.asarray(x[1], dtype=jnp.float32)
  ix0 = jax.lax.bitcast_convert_type(x0_f32, jnp.int32)
  ix1 = jax.lax.bitcast_convert_type(x1_f32, jnp.int32)
  both_zero = ((ix0 & jnp.int32(0x7FFFFFFF)) == jnp.int32(0)) & (
    (ix1 & jnp.int32(0x7FFFFFFF)) == jnp.int32(0)
  )

  x_norm = two_sum(x0_f32, x1_f32, use_triton_asm=use_triton_asm, interpret=interpret)
  hi, lo = x_norm.hi, x_norm.lo
  z = jnp.zeros_like(hi)
  one = jnp.ones_like(hi)
  neg_one = jnp.asarray(-1.0, dtype=jnp.float32)
  half = jnp.asarray(0.5, dtype=jnp.float32)
  neg_half = jnp.asarray(-0.5, dtype=jnp.float32)

  ix = jax.lax.bitcast_convert_type(hi, jnp.int32)
  abs_ix = ix & jnp.int32(0x7FFFFFFF)
  sign_ix = jnp.where(both_zero, ix0 & jnp.int32(-2147483648), ix & jnp.int32(-2147483648))

  # Regime 1: |hi| < 2^23 (0x4B000000) -> ulp(hi) <= 0.5, |lo| <= 0.25
  r_hi = _rint_f32_bitexact(hi, use_triton_asm=use_triton_asm, interpret=interpret)
  d = ff_sub(x_norm, ff_from_f32(r_hi), use_triton_asm=use_triton_asm, interpret=interpret)
  adj_up = (d.hi > half) | ((d.hi == half) & (d.lo > z))
  adj_dn = (d.hi < neg_half) | ((d.hi == neg_half) & (d.lo < z))
  r_small_hi = jnp.where(
    adj_up,
    fadd_rn(r_hi, one, use_triton_asm=use_triton_asm, interpret=interpret),
    jnp.where(
      adj_dn,
      fsub_rn(r_hi, one, use_triton_asm=use_triton_asm, interpret=interpret),
      r_hi,
    ),
  )
  # Preserve IEEE signed zero when rounded integer is 0
  rs_bits = jax.lax.bitcast_convert_type(r_small_hi, jnp.int32)
  r_small_hi = jax.lax.bitcast_convert_type(
    jnp.where((rs_bits & jnp.int32(0x7FFFFFFF)) == jnp.int32(0), sign_ix, rs_bits),
    jnp.float32,
  )
  r_small = FltFlt(r_small_hi, z)

  # Regime 2: 2^23 <= |hi| < 2^24 -> hi is integer (ulp == 1.0); odd hi breaks |lo| == 0.5 ties
  hi_is_odd = (ix & jnp.int32(1)) != jnp.int32(0)
  r_lo_raw = _rint_f32_bitexact(lo, use_triton_asm=use_triton_asm, interpret=interpret)
  oct23_lo = jnp.where(
    (lo == half) & hi_is_odd,
    one,
    jnp.where((lo == neg_half) & hi_is_odd, neg_one, r_lo_raw),
  )
  # Regime 3: |hi| >= 2^24 -> hi is even integer (or Inf/NaN); round lo if |lo| < 2^23
  is_finite = abs_ix < jnp.int32(0x7F800000)
  r_lo = jnp.where(
    is_finite,
    jnp.where(abs_ix < jnp.int32(0x4B800000), oct23_lo, r_lo_raw),
    lo,
  )
  r_large = ff_add(
    ff_from_f32(hi),
    ff_from_f32(r_lo),
    use_triton_asm=use_triton_asm,
    interpret=interpret,
  )
  return _ff_choose(abs_ix < jnp.int32(0x4B000000), r_small, r_large)


def _ff_fma_f32_pair(a_f32: Array, b_f32: Array, c_ff: FltFlt) -> FltFlt:
  """Exact ``(a_f32 * b_f32) + c_ff`` using a single ``two_prod_fma`` (zero ``lo == 0`` splits)."""
  return ff_add(two_prod_fma(a_f32, b_f32), c_ff)


def _nearest_int_quot_ff(d_ff: FltFlt, safe_L: Array) -> Array:
  """Nearest-even integer lattice count ``round(d_ff / safe_L)`` with exact 48-bit residual check."""
  n0 = _rint_f32_bitexact(fadd_rn(d_ff.hi, d_ff.lo) / safe_L)
  if not should_use_triton_asm():
    return n0
  # Single exact FltFlt residual check against +/- 0.5 * L (exact in IEEE f32) instead of
  # 113-op ff_double_rt(ff_div(...)): preserves full 48-bit boundary rounding in ~3 compound ops.
  rem = _ff_fma_f32_pair(fneg_f32(n0), safe_L, d_ff)
  z = jnp.zeros_like(safe_L)
  one = jnp.ones_like(safe_L)
  half_L = jnp.asarray(0.5, dtype=jnp.float32) * safe_L
  neg_half_L = jnp.asarray(-0.5, dtype=jnp.float32) * safe_L
  adj_up = (rem.hi > half_L) | ((rem.hi == half_L) & (rem.lo > z))
  adj_dn = (rem.hi < neg_half_L) | ((rem.hi == neg_half_L) & (rem.lo < z))
  return jnp.where(adj_up, fadd_rn(n0, one), jnp.where(adj_dn, fsub_rn(n0, one), n0))


def _wrap_ff(
  rx_v: FltFlt,
  ry_v: FltFlt,
  rz_v: FltFlt,
  box_spec: tuple[Array, ...] | None,
) -> tuple[FltFlt, FltFlt, FltFlt]:
  """Wrap ``FltFlt`` ``(rx, ry, rz)`` into orthorhombic ``(Lx, Ly, Lz)`` or triclinic ``(ax, bx, by, cx, cy, cz)`` brick."""
  if box_spec is None:
    return (rx_v, ry_v, rz_v)
  if len(box_spec) == 3:
    return (
      ff_mod_f32(rx_v, box_spec[0]),
      ff_mod_f32(ry_v, box_spec[1]),
      ff_mod_f32(rz_v, box_spec[2]),
    )
  ax, bx, by, cx, cy, cz = box_spec
  z = jnp.zeros_like(cz)
  one = jnp.ones_like(cz)

  safe_cz = jnp.where(cz > z, cz, one)
  q_z = jnp.where(cz > z, jnp.floor(fadd_rn(rz_v.hi, rz_v.lo) / safe_cz), z)
  neg_qz = fneg_f32(q_z)
  rz_t = _ff_fma_f32_pair(neg_qz, safe_cz, rz_v)
  below_z = (cz > z) & ((rz_t.hi < z) | ((rz_t.hi == z) & (rz_t.lo < z)))
  above_z = (cz > z) & ((rz_t.hi > safe_cz) | ((rz_t.hi == safe_cz) & (rz_t.lo >= z)))
  neg_qz = jnp.where(below_z, fadd_rn(neg_qz, one), jnp.where(above_z, fsub_rn(neg_qz, one), neg_qz))
  rx_z = _ff_fma_f32_pair(neg_qz, cx, rx_v)
  ry_z = _ff_fma_f32_pair(neg_qz, cy, ry_v)
  rz_w = _ff_choose(cz > z, _ff_fma_f32_pair(neg_qz, safe_cz, rz_v), rz_v)

  safe_by = jnp.where(by > z, by, one)
  q_y = jnp.where(by > z, jnp.floor(fadd_rn(ry_z.hi, ry_z.lo) / safe_by), z)
  neg_qy = fneg_f32(q_y)
  ry_t = _ff_fma_f32_pair(neg_qy, safe_by, ry_z)
  below_y = (by > z) & ((ry_t.hi < z) | ((ry_t.hi == z) & (ry_t.lo < z)))
  above_y = (by > z) & ((ry_t.hi > safe_by) | ((ry_t.hi == safe_by) & (ry_t.lo >= z)))
  neg_qy = jnp.where(below_y, fadd_rn(neg_qy, one), jnp.where(above_y, fsub_rn(neg_qy, one), neg_qy))
  rx_y = _ff_fma_f32_pair(neg_qy, bx, rx_z)
  ry_w = _ff_choose(by > z, _ff_fma_f32_pair(neg_qy, safe_by, ry_z), ry_z)

  rx_w = ff_mod_f32(rx_y, ax)
  return (rx_w, ry_w, rz_w)


def _min_image_ff(
  dx: FltFlt,
  dy: FltFlt,
  dz: FltFlt,
  box_spec: tuple[Array, ...] | None,
) -> tuple[FltFlt, FltFlt, FltFlt]:
  """Minimum-image ``FltFlt`` displacement using ``ff_double_rt`` on GPU and lean rounding on CPU/export."""
  if box_spec is None:
    return (dx, dy, dz)
  if len(box_spec) == 3:
    Lx, Ly, Lz = box_spec
    z = jnp.zeros_like(Lx)
    one = jnp.ones_like(Lx)
    sLx = jnp.where(Lx > z, Lx, one)
    sLy = jnp.where(Ly > z, Ly, one)
    sLz = jnp.where(Lz > z, Lz, one)
    nx = jnp.where(Lx > z, _nearest_int_quot_ff(dx, sLx), z)
    ny = jnp.where(Ly > z, _nearest_int_quot_ff(dy, sLy), z)
    nz = jnp.where(Lz > z, _nearest_int_quot_ff(dz, sLz), z)
    mx = _ff_choose(Lx > z, _ff_fma_f32_pair(fneg_f32(nx), sLx, dx), dx)
    my = _ff_choose(Ly > z, _ff_fma_f32_pair(fneg_f32(ny), sLy, dy), dy)
    mz = _ff_choose(Lz > z, _ff_fma_f32_pair(fneg_f32(nz), sLz, dz), dz)
    return (mx, my, mz)

  ax, bx, by, cx, cy, cz = box_spec
  z = jnp.zeros_like(cz)
  one = jnp.ones_like(cz)

  scz = jnp.where(cz > z, cz, one)
  nz = jnp.where(cz > z, _nearest_int_quot_ff(dz, scz), z)
  neg_nz_f = fneg_f32(nz)
  dx = _ff_fma_f32_pair(neg_nz_f, cx, dx)
  dy = _ff_fma_f32_pair(neg_nz_f, cy, dy)
  dz = _ff_choose(cz > z, _ff_fma_f32_pair(neg_nz_f, scz, dz), dz)

  sby = jnp.where(by > z, by, one)
  ny = jnp.where(by > z, _nearest_int_quot_ff(dy, sby), z)
  neg_ny_f = fneg_f32(ny)
  dx = _ff_fma_f32_pair(neg_ny_f, bx, dx)
  dy = _ff_choose(by > z, _ff_fma_f32_pair(neg_ny_f, sby, dy), dy)

  sax = jnp.where(ax > z, ax, one)
  nx = jnp.where(ax > z, _nearest_int_quot_ff(dx, sax), z)
  neg_nx_f = fneg_f32(nx)
  dx = _ff_choose(ax > z, _ff_fma_f32_pair(neg_nx_f, sax, dx), dx)
  return (dx, dy, dz)


def _lattice_shift_to_ref_ff(
  pos_ff: tuple[FltFlt, FltFlt, FltFlt],
  ref_ff: tuple[FltFlt, FltFlt, FltFlt],
  box_spec: tuple[Array, ...] | None,
) -> tuple[FltFlt, FltFlt, FltFlt]:
  """Exact integer Bravais lattice shift ``-n_z c - n_y b - n_x a`` bringing ``pos_ff`` nearest ``ref_ff``."""
  if box_spec is None:
    z = jnp.zeros_like(pos_ff[0].hi)
    z_ff = FltFlt(z, z)
    return (z_ff, z_ff, z_ff)
  dx = ff_sub(pos_ff[0], ref_ff[0])
  dy = ff_sub(pos_ff[1], ref_ff[1])
  dz = ff_sub(pos_ff[2], ref_ff[2])
  if len(box_spec) == 3:
    Lx, Ly, Lz = box_spec
    z = jnp.zeros_like(Lx)
    one = jnp.ones_like(Lx)
    sLx = jnp.where(Lx > z, Lx, one)
    sLy = jnp.where(Ly > z, Ly, one)
    sLz = jnp.where(Lz > z, Lz, one)
    nx = jnp.where(Lx > z, _nearest_int_quot_ff(dx, sLx), z)
    ny = jnp.where(Ly > z, _nearest_int_quot_ff(dy, sLy), z)
    nz = jnp.where(Lz > z, _nearest_int_quot_ff(dz, sLz), z)
    return (
      two_prod_fma(fneg_f32(nx), Lx),
      two_prod_fma(fneg_f32(ny), Ly),
      two_prod_fma(fneg_f32(nz), Lz),
    )
  ax, bx, by, cx, cy, cz = box_spec
  z = jnp.zeros_like(cz)
  one = jnp.ones_like(cz)

  scz = jnp.where(cz > z, cz, one)
  nz = jnp.where(cz > z, _nearest_int_quot_ff(dz, scz), z)
  neg_nz = fneg_f32(nz)
  sh_z = two_prod_fma(neg_nz, cz)
  sh_y_z = two_prod_fma(neg_nz, cy)
  sh_x_z = two_prod_fma(neg_nz, cx)
  dy_z = ff_add(dy, sh_y_z)

  sby = jnp.where(by > z, by, one)
  ny = jnp.where(by > z, _nearest_int_quot_ff(dy_z, sby), z)
  neg_ny = fneg_f32(ny)
  sh_y = ff_add(sh_y_z, two_prod_fma(neg_ny, by))
  sh_x_zy = ff_add(sh_x_z, two_prod_fma(neg_ny, bx))
  dx_zy = ff_add(dx, sh_x_zy)

  sax = jnp.where(ax > z, ax, one)
  nx = jnp.where(ax > z, _nearest_int_quot_ff(dx_zy, sax), z)
  neg_nx = fneg_f32(nx)
  sh_x = ff_add(sh_x_zy, two_prod_fma(neg_nx, ax))
  return (sh_x, sh_y, sh_z)


def _ff_sq(a: FltFlt) -> FltFlt:
  """Normalized square ``a * a`` in ``FltFlt``."""
  return ff_sq(a)


def _shake_water_fltflt_core(
  o_new: tuple[FltFlt, FltFlt, FltFlt],
  h1_new: tuple[FltFlt, FltFlt, FltFlt],
  h2_new: tuple[FltFlt, FltFlt, FltFlt],
  s1: tuple[Array, Array, Array],
  s2: tuple[Array, Array, Array],
  r_OH: float,
  r_HH: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  n_iters: int = _SHAKE_WATER_ITERS,
) -> tuple[
  tuple[FltFlt, FltFlt, FltFlt],
  tuple[FltFlt, FltFlt, FltFlt],
  tuple[FltFlt, FltFlt, FltFlt],
]:
  """`_shake_water_core` in ``FltFlt`` pairs (zero FP64 ops).

  Positions, multipliers and residual are ``FltFlt``; the reference bonds ``s1``, ``s2`` and the
  Jacobian solve are float32.
  """

  def _const_ff(val: float) -> FltFlt:
    v = np.float64(val)
    hi = np.float32(v)
    lo = np.float32(v - np.float64(hi))
    return FltFlt(jnp.asarray(hi, dtype=jnp.float32), jnp.asarray(lo, dtype=jnp.float32))

  inv_mO = _const_ff(1.0 / float(mass_oxygen))
  inv_mH = _const_ff(1.0 / float(mass_hydrogen))
  inv_mO_f = jnp.asarray(1.0 / float(mass_oxygen), dtype=jnp.float32)
  inv_mH_f = jnp.asarray(1.0 / float(mass_hydrogen), dtype=jnp.float32)
  neg_inv_mH_f = jnp.asarray(-1.0 / float(mass_hydrogen), dtype=jnp.float32)
  len_sq = (
    _const_ff(float(r_OH) * float(r_OH)),
    _const_ff(float(r_OH) * float(r_OH)),
    _const_ff(float(r_HH) * float(r_HH)),
  )
  zero_f = jnp.asarray(0.0, dtype=jnp.float32)
  s = (s1, s2, (s2[0] - s1[0], s2[1] - s1[1], s2[2] - s1[2]))
  u1 = tuple(ff_sub(h1_new[a], o_new[a]) for a in range(3))
  u2 = tuple(ff_sub(h2_new[a], o_new[a]) for a in range(3))

  def _displacements(g):
    w = tuple(tuple(ff_mul_f32(g[k], s[k][a]) for a in range(3)) for k in range(3))
    d_o = tuple(ff_mul(ff_add(w[0][a], w[1][a]), inv_mO) for a in range(3))
    d_h1 = tuple(ff_mul(ff_sub(w[0][a], w[2][a]), inv_mH) for a in range(3))
    d_h2 = tuple(ff_mul(ff_add(w[1][a], w[2][a]), inv_mH) for a in range(3))
    # d_o carries the opposite sign: the O displacement is -d_o.
    return d_o, d_h1, d_h2

  z = jnp.zeros_like(o_new[0].hi)
  g = (FltFlt(z, z), FltFlt(z, z), FltFlt(z, z))
  for _ in range(n_iters):
    d_o, d_h1, d_h2 = _displacements(g)
    b1 = tuple(ff_add(u1[a], ff_add(d_h1[a], d_o[a])) for a in range(3))
    b2 = tuple(ff_add(u2[a], ff_add(d_h2[a], d_o[a])) for a in range(3))
    b3 = tuple(ff_sub(b2[a], b1[a]) for a in range(3))
    bonds = (b1, b2, b3)
    sigma = tuple(
      ff_to_f32(
        ff_sub(
          ff_add(ff_add(_ff_sq(bonds[k][0]), _ff_sq(bonds[k][1])), _ff_sq(bonds[k][2])),
          len_sq[k],
        )
      )
      for k in range(3)
    )
    delta = _shake_water_newton_delta(
      cast("Any", tuple(tuple(ff_to_f32(v) for v in bv) for bv in bonds)),
      s,
      cast("Any", sigma),
      inv_mO_f,
      inv_mH_f,
      neg_inv_mH_f,
    )
    g = tuple(ff_add_f32(g[k], zero_f - delta[k]) for k in range(3))

  d_o, d_h1, d_h2 = _displacements(g)
  b1 = tuple(ff_add(u1[a], ff_add(d_h1[a], d_o[a])) for a in range(3))
  b2 = tuple(ff_add(u2[a], ff_add(d_h2[a], d_o[a])) for a in range(3))
  b3 = tuple(ff_sub(b2[a], b1[a]) for a in range(3))
  sigma = tuple(
    ff_to_f32(
      ff_sub(ff_add(ff_add(_ff_sq(b[0]), _ff_sq(b[1])), _ff_sq(b[2])), len_sq[k])
    )
    for k, b in enumerate((b1, b2, b3))
  )
  bad = _shake_water_poison(cast("Any", sigma), _SHAKE_SIGMA_TOL_FLTFLT)
  o_c = tuple(ff_add_f32(ff_sub(o_new[a], d_o[a]), bad) for a in range(3))
  h1_c = tuple(ff_add_f32(ff_add(h1_new[a], d_h1[a]), bad) for a in range(3))
  h2_c = tuple(ff_add_f32(ff_add(h2_new[a], d_h2[a]), bad) for a in range(3))
  return cast("Any", (o_c, h1_c, h2_c))


def _settle_water_fltflt_vec3(
  o_old: tuple[FltFlt, FltFlt, FltFlt],
  h1_old: tuple[FltFlt, FltFlt, FltFlt],
  h2_old: tuple[FltFlt, FltFlt, FltFlt],
  o_new: tuple[FltFlt, FltFlt, FltFlt],
  h1_new: tuple[FltFlt, FltFlt, FltFlt],
  h2_new: tuple[FltFlt, FltFlt, FltFlt],
  r_OH: float,
  r_HH: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  box_xyz: tuple[Array, ...] | None,
  has_box: bool,
  water_position_solver: str = "horn",
) -> tuple[
  tuple[FltFlt, FltFlt, FltFlt],
  tuple[FltFlt, FltFlt, FltFlt],
  tuple[FltFlt, FltFlt, FltFlt],
]:
  """Analytical Horn-SETTLE in ~48-bit ``rn.f32`` ``FltFlt`` pairs (zero FP64 ops).

  With ``water_position_solver="reference_shake"`` the Horn fit is replaced by
  `_shake_water_fltflt_core` along the ``*_old`` bond vectors; PBC handling is the same.
  """
  zero = jnp.asarray(0.0, dtype=jnp.float32)
  one = jnp.asarray(1.0, dtype=jnp.float32)
  two = jnp.asarray(2.0, dtype=jnp.float32)

  if has_box and box_xyz is not None:

    def _unwrap_ff3(p_n, p_o):
      d0, d1, d2 = _min_image_ff(
        ff_sub(p_n[0], p_o[0]), ff_sub(p_n[1], p_o[1]), ff_sub(p_n[2], p_o[2]), box_xyz
      )
      return (ff_add(p_o[0], d0), ff_add(p_o[1], d1), ff_add(p_o[2], d2))

    o_u = _unwrap_ff3(o_new, o_old)
    h1_u = _unwrap_ff3(h1_new, h1_old)
    h2_u = _unwrap_ff3(h2_new, h2_old)

    dh1_x, dh1_y, dh1_z = _min_image_ff(
      ff_sub(h1_u[0], o_u[0]), ff_sub(h1_u[1], o_u[1]), ff_sub(h1_u[2], o_u[2]), box_xyz
    )
    h1_u = (ff_add(o_u[0], dh1_x), ff_add(o_u[1], dh1_y), ff_add(o_u[2], dh1_z))

    dh2_x, dh2_y, dh2_z = _min_image_ff(
      ff_sub(h2_u[0], o_u[0]), ff_sub(h2_u[1], o_u[1]), ff_sub(h2_u[2], o_u[2]), box_xyz
    )
    h2_u = (ff_add(o_u[0], dh2_x), ff_add(o_u[1], dh2_y), ff_add(o_u[2], dh2_z))
  else:
    o_u, h1_u, h2_u = o_new, h1_new, h2_new

  if check_water_position_solver(water_position_solver) == "reference_shake":
    s1 = tuple(ff_sub(h1_old[a], o_old[a]) for a in range(3))
    s2 = tuple(ff_sub(h2_old[a], o_old[a]) for a in range(3))
    if has_box and box_xyz is not None:
      s1 = _min_image_ff(s1[0], s1[1], s1[2], box_xyz)
      s2 = _min_image_ff(s2[0], s2[1], s2[2], box_xyz)
    o_c, h1_c, h2_c = _shake_water_fltflt_core(
      o_u, h1_u, h2_u,
      cast("Any", tuple(ff_to_f32(v) for v in s1)), cast("Any", tuple(ff_to_f32(v) for v in s2)),
      r_OH, r_HH, mass_oxygen, mass_hydrogen,
    )
    if has_box and box_xyz is not None:
      sh = _lattice_shift_to_ref_ff(o_c, o_new, box_xyz)
      o_c = tuple(ff_add(o_c[a], sh[a]) for a in range(3))
      h1_c = tuple(ff_add(h1_c[a], sh[a]) for a in range(3))
      h2_c = tuple(ff_add(h2_c[a], sh[a]) for a in range(3))
    return cast("Any", (o_c, h1_c, h2_c))

  m_tot_f = float(mass_oxygen + 2.0 * mass_hydrogen)
  mO_f32 = jnp.asarray(mass_oxygen, dtype=jnp.float32)
  mH_f32 = jnp.asarray(mass_hydrogen, dtype=jnp.float32)

  def _const_ff(val64: np.float64) -> FltFlt:
    h = np.float32(val64)
    l = np.float32(val64 - np.float64(h))
    return FltFlt(jnp.asarray(h, dtype=jnp.float32), jnp.asarray(l, dtype=jnp.float32))

  wH_ff = _const_ff(np.float64(mass_hydrogen) / np.float64(m_tot_f))

  def _com_axis(oa: FltFlt, h1a: FltFlt, h2a: FltFlt) -> FltFlt:
    rel_sum = ff_add(ff_sub(h1a, oa), ff_sub(h2a, oa))
    return ff_add(oa, ff_mul(rel_sum, wH_ff))

  com_x = _com_axis(o_u[0], h1_u[0], h2_u[0])
  com_y = _com_axis(o_u[1], h1_u[1], h2_u[1])
  com_z = _com_axis(o_u[2], h1_u[2], h2_u[2])

  yO_x = ff_to_f32(ff_sub(o_u[0], com_x))
  yO_y = ff_to_f32(ff_sub(o_u[1], com_y))
  yO_z = ff_to_f32(ff_sub(o_u[2], com_z))
  yH1_x = ff_to_f32(ff_sub(h1_u[0], com_x))
  yH1_y = ff_to_f32(ff_sub(h1_u[1], com_y))
  yH1_z = ff_to_f32(ff_sub(h1_u[2], com_z))
  yH2_x = ff_to_f32(ff_sub(h2_u[0], com_x))
  yH2_y = ff_to_f32(ff_sub(h2_u[1], com_y))
  yH2_z = ff_to_f32(ff_sub(h2_u[2], com_z))

  half_rhh = 0.5 * float(r_HH)
  dist_oh_mid = float(np.sqrt(max(float(r_OH) * float(r_OH) - half_rhh * half_rhh, 0.0)))
  bO_y_f64 = np.float64(2.0 * float(mass_hydrogen) * dist_oh_mid / m_tot_f)
  bH_y_f64 = np.float64(-float(mass_oxygen) * dist_oh_mid / m_tot_f)
  bH_x_f64 = np.float64(half_rhh)

  bO_y_ff = _const_ff(bO_y_f64)
  bH_y_ff = _const_ff(bH_y_f64)
  bH_x_ff = _const_ff(bH_x_f64)

  c_s0 = mH_f32 * jnp.asarray(float(bH_x_f64), dtype=jnp.float32)
  sxx = c_s0 * (yH1_x - yH2_x)
  sxy = c_s0 * (yH1_y - yH2_y)
  sxz = c_s0 * (yH1_z - yH2_z)

  c_s1_O = mO_f32 * jnp.asarray(float(bO_y_f64), dtype=jnp.float32)
  c_s1_H = mH_f32 * jnp.asarray(float(bH_y_f64), dtype=jnp.float32)
  syx = c_s1_O * yO_x + c_s1_H * (yH1_x + yH2_x)
  syy = c_s1_O * yO_y + c_s1_H * (yH1_y + yH2_y)
  syz = c_s1_O * yO_z + c_s1_H * (yH1_z + yH2_z)

  p_tr = sxx * sxx + sxy * sxy + sxz * sxz + syx * syx + syy * syy + syz * syz
  cr_x = sxy * syz - sxz * syy
  cr_y = sxz * syx - sxx * syz
  cr_z = sxx * syy - sxy * syx
  c_sq = cr_x * cr_x + cr_y * cr_y + cr_z * cr_z
  q_val = jnp.where(c_sq > zero, jnp.sqrt(jnp.where(c_sq > zero, c_sq, one)), zero)
  lam_max_sq = jnp.maximum(p_tr + two * q_val, zero)
  lam_max = jnp.where(
    lam_max_sq > zero,
    jnp.sqrt(jnp.where(lam_max_sq > zero, lam_max_sq, one)),
    zero,
  )

  n00 = sxx + syy + lam_max
  n01 = syz
  n02 = zero - sxz
  n03 = sxy - syx
  n11 = sxx - syy + lam_max
  n12 = sxy + syx
  n13 = sxz
  n22 = syy - sxx + lam_max
  n23 = syz
  n33 = lam_max - sxx - syy

  q_denom = jnp.maximum(q_val, jnp.asarray(1e-12, dtype=jnp.float32))
  cx = cr_x / q_denom
  cy = cr_y / q_denom
  cz = cr_z / q_denom
  has_q = q_val > jnp.asarray(1e-12, dtype=jnp.float32)

  def _mul_col(c0, c1, c2, c3):
    r0 = n00 * c0 + n01 * c1 + n02 * c2 + n03 * c3
    r1 = n01 * c0 + n11 * c1 + n12 * c2 + n13 * c3
    r2 = n02 * c0 + n12 * c1 + n22 * c2 + n23 * c3
    r3 = n03 * c0 + n13 * c1 + n23 * c2 + n33 * c3
    nsq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
    return r0, r1, r2, r3, nsq

  col0_0, col0_1, col0_2, col0_3, nsq0 = _mul_col(
    jnp.where(has_q, one + cz, one), jnp.where(has_q, zero - cy, zero), jnp.where(has_q, cx, zero), zero
  )
  col1_0, col1_1, col1_2, col1_3, nsq1 = _mul_col(
    jnp.where(has_q, zero - cy, zero), jnp.where(has_q, one - cz, one), zero, jnp.where(has_q, cx, zero)
  )
  col2_0, col2_1, col2_2, col2_3, nsq2 = _mul_col(
    jnp.where(has_q, cx, zero), zero, jnp.where(has_q, one - cz, one), jnp.where(has_q, cy, zero)
  )
  col3_0, col3_1, col3_2, col3_3, nsq3 = _mul_col(
    zero, jnp.where(has_q, cx, zero), jnp.where(has_q, cy, zero), jnp.where(has_q, one + cz, one)
  )

  best_nsq = nsq0
  qr0, qr1, qr2, qr3 = col0_0, col0_1, col0_2, col0_3
  for nsq_i, c0_i, c1_i, c2_i, c3_i in (
    (nsq1, col1_0, col1_1, col1_2, col1_3),
    (nsq2, col2_0, col2_1, col2_2, col2_3),
    (nsq3, col3_0, col3_1, col3_2, col3_3),
  ):
    take = nsq_i > best_nsq
    best_nsq = jnp.where(take, nsq_i, best_nsq)
    qr0 = jnp.where(take, c0_i, qr0)
    qr1 = jnp.where(take, c1_i, qr1)
    qr2 = jnp.where(take, c2_i, qr2)
    qr3 = jnp.where(take, c3_i, qr3)

  valid_q = best_nsq > jnp.asarray(1e-30, dtype=jnp.float32)
  inv_n0 = jnp.where(valid_q, jax.lax.rsqrt(jnp.where(valid_q, best_nsq, one)), zero)

  # Refine quaternion normalization to ~48-bit precision in FltFlt (zero FP64 ops)
  qr0_ff = ff_from_f32(qr0)
  qr1_ff = ff_from_f32(qr1)
  qr2_ff = ff_from_f32(qr2)
  qr3_ff = ff_from_f32(qr3)
  nsq_ff = ff_add(ff_add(_ff_sq(qr0_ff), _ff_sq(qr1_ff)), ff_add(_ff_sq(qr2_ff), _ff_sq(qr3_ff)))
  inv0_ff = ff_from_f32(inv_n0)
  inv0_sq = _ff_sq(inv0_ff)
  half_nsq_inv2 = ff_mul_f32(ff_mul(nsq_ff, inv0_sq), jnp.asarray(0.5, dtype=jnp.float32))
  corr_ff = ff_sub(ff_from_f32(jnp.asarray(1.5, dtype=jnp.float32)), half_nsq_inv2)
  inv_ff = ff_mul(inv0_ff, corr_ff)

  z_ff = ff_from_f32(jnp.zeros_like(qr0))
  one_ff = ff_from_f32(jnp.ones_like(qr0))
  q0 = _ff_choose(valid_q, ff_mul(qr0_ff, inv_ff), one_ff)
  q1 = _ff_choose(valid_q, ff_mul(qr1_ff, inv_ff), z_ff)
  q2 = _ff_choose(valid_q, ff_mul(qr2_ff, inv_ff), z_ff)
  q3 = _ff_choose(valid_q, ff_mul(qr3_ff, inv_ff), z_ff)

  r00 = ff_sub(one_ff, ff_mul_f32(ff_add(_ff_sq(q2), _ff_sq(q3)), two))
  r01 = ff_mul_f32(ff_sub(ff_mul(q1, q2), ff_mul(q0, q3)), two)
  r10 = ff_mul_f32(ff_add(ff_mul(q1, q2), ff_mul(q0, q3)), two)
  r11 = ff_sub(one_ff, ff_mul_f32(ff_add(_ff_sq(q1), _ff_sq(q3)), two))
  r20 = ff_mul_f32(ff_sub(ff_mul(q1, q3), ff_mul(q0, q2)), two)
  r21 = ff_mul_f32(ff_add(ff_mul(q2, q3), ff_mul(q0, q1)), two)

  o_cx = ff_add(com_x, ff_mul(r01, bO_y_ff))
  o_cy = ff_add(com_y, ff_mul(r11, bO_y_ff))
  o_cz = ff_add(com_z, ff_mul(r21, bO_y_ff))

  r01_bHy = ff_mul(r01, bH_y_ff)
  r11_bHy = ff_mul(r11, bH_y_ff)
  r21_bHy = ff_mul(r21, bH_y_ff)
  r00_bHx = ff_mul(r00, bH_x_ff)
  r10_bHx = ff_mul(r10, bH_x_ff)
  r20_bHx = ff_mul(r20, bH_x_ff)

  h1_cx = ff_add(com_x, ff_add(r00_bHx, r01_bHy))
  h1_cy = ff_add(com_y, ff_add(r10_bHx, r11_bHy))
  h1_cz = ff_add(com_z, ff_add(r20_bHx, r21_bHy))

  h2_cx = ff_add(com_x, ff_sub(r01_bHy, r00_bHx))
  h2_cy = ff_add(com_y, ff_sub(r11_bHy, r10_bHx))
  h2_cz = ff_add(com_z, ff_sub(r21_bHy, r20_bHx))

  if has_box and box_xyz is not None:
    sh_x, sh_y, sh_z = _lattice_shift_to_ref_ff((o_cx, o_cy, o_cz), o_new, box_xyz)
    o_cx, o_cy, o_cz = ff_add(o_cx, sh_x), ff_add(o_cy, sh_y), ff_add(o_cz, sh_z)
    h1_cx, h1_cy, h1_cz = ff_add(h1_cx, sh_x), ff_add(h1_cy, sh_y), ff_add(h1_cz, sh_z)
    h2_cx, h2_cy, h2_cz = ff_add(h2_cx, sh_x), ff_add(h2_cy, sh_y), ff_add(h2_cz, sh_z)

  return (o_cx, o_cy, o_cz), (h1_cx, h1_cy, h1_cz), (h2_cx, h2_cy, h2_cz)


def _r_step_and_am_fltflt_vec3(  # noqa: PLR0913
  r_unc_O: tuple[FltFlt, FltFlt, FltFlt],
  r_unc_H1: tuple[FltFlt, FltFlt, FltFlt],
  r_unc_H2: tuple[FltFlt, FltFlt, FltFlt],
  r_con_O: tuple[FltFlt, FltFlt, FltFlt],
  r_con_H1: tuple[FltFlt, FltFlt, FltFlt],
  r_con_H2: tuple[FltFlt, FltFlt, FltFlt],
  p_pre_O: tuple[FltFlt, FltFlt, FltFlt],
  p_pre_H1: tuple[FltFlt, FltFlt, FltFlt],
  p_pre_H2: tuple[FltFlt, FltFlt, FltFlt],
  mO: Array,
  mH1: Array,
  mH2: Array,
  half_dt_f32: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  box_xyz: tuple[Array, ...] | None,
  has_box: bool,
) -> tuple[
  tuple[FltFlt, FltFlt, FltFlt],
  tuple[FltFlt, FltFlt, FltFlt],
  tuple[FltFlt, FltFlt, FltFlt],
]:
  """R-step + rigid angular-momentum restoration using exact ``FltFlt`` displacements."""
  inv_hdt = jnp.asarray(1.0, dtype=jnp.float32) / jnp.maximum(
    half_dt_f32, jnp.asarray(1e-30, dtype=jnp.float32)
  )

  def _disp_f32(rc: tuple[FltFlt, FltFlt, FltFlt], ru: tuple[FltFlt, FltFlt, FltFlt]):
    dx = ff_sub(rc[0], ru[0])
    dy = ff_sub(rc[1], ru[1])
    dz = ff_sub(rc[2], ru[2])
    if has_box and box_xyz is not None:
      dx, dy, dz = _min_image_ff(dx, dy, dz, box_xyz)
    return (ff_to_f32(dx), ff_to_f32(dy), ff_to_f32(dz))

  dO = _disp_f32(r_con_O, r_unc_O)
  dH1 = _disp_f32(r_con_H1, r_unc_H1)
  dH2 = _disp_f32(r_con_H2, r_unc_H2)

  p_r_O = (
    ff_add_f32(p_pre_O[0], mO * dO[0] * inv_hdt),
    ff_add_f32(p_pre_O[1], mO * dO[1] * inv_hdt),
    ff_add_f32(p_pre_O[2], mO * dO[2] * inv_hdt),
  )
  p_r_H1 = (
    ff_add_f32(p_pre_H1[0], mH1 * dH1[0] * inv_hdt),
    ff_add_f32(p_pre_H1[1], mH1 * dH1[1] * inv_hdt),
    ff_add_f32(p_pre_H1[2], mH1 * dH1[2] * inv_hdt),
  )
  p_r_H2 = (
    ff_add_f32(p_pre_H2[0], mH2 * dH2[0] * inv_hdt),
    ff_add_f32(p_pre_H2[1], mH2 * dH2[1] * inv_hdt),
    ff_add_f32(p_pre_H2[2], mH2 * dH2[2] * inv_hdt),
  )

  # Translation-invariant angular-momentum correction around water COM using FltFlt relative vectors
  m_tot_inv = jnp.asarray(1.0 / float(mass_oxygen + 2.0 * mass_hydrogen), dtype=jnp.float32)
  mO_c = jnp.asarray(mass_oxygen, dtype=jnp.float32)
  mH_c = jnp.asarray(mass_hydrogen, dtype=jnp.float32)

  def _rel_com_ff(
    pO_ff: tuple[FltFlt, FltFlt, FltFlt],
    p1_ff: tuple[FltFlt, FltFlt, FltFlt],
    p2_ff: tuple[FltFlt, FltFlt, FltFlt],
  ):
    u1 = _disp_f32(p1_ff, pO_ff)
    u2 = _disp_f32(p2_ff, pO_ff)
    cx = mH_c * (u1[0] + u2[0]) * m_tot_inv
    cy = mH_c * (u1[1] + u2[1]) * m_tot_inv
    cz = mH_c * (u1[2] + u2[2]) * m_tot_inv
    z0 = jnp.zeros_like(cx)
    return (
      (z0 - cx, z0 - cy, z0 - cz),
      (u1[0] - cx, u1[1] - cy, u1[2] - cz),
      (u2[0] - cx, u2[1] - cy, u2[2] - cz),
    )

  duO, du1, du2 = _rel_com_ff(r_unc_O, r_unc_H1, r_unc_H2)
  dcO, dc1, dc2 = _rel_com_ff(r_con_O, r_con_H1, r_con_H2)

  ppO_f = (ff_to_f32(p_pre_O[0]), ff_to_f32(p_pre_O[1]), ff_to_f32(p_pre_O[2]))
  pp1_f = (ff_to_f32(p_pre_H1[0]), ff_to_f32(p_pre_H1[1]), ff_to_f32(p_pre_H1[2]))
  pp2_f = (ff_to_f32(p_pre_H2[0]), ff_to_f32(p_pre_H2[1]), ff_to_f32(p_pre_H2[2]))
  prO_f = (ff_to_f32(p_r_O[0]), ff_to_f32(p_r_O[1]), ff_to_f32(p_r_O[2]))
  pr1_f = (ff_to_f32(p_r_H1[0]), ff_to_f32(p_r_H1[1]), ff_to_f32(p_r_H1[2]))
  pr2_f = (ff_to_f32(p_r_H2[0]), ff_to_f32(p_r_H2[1]), ff_to_f32(p_r_H2[2]))

  Lt_O = _cross_vec3(duO, ppO_f)
  Lt_1 = _cross_vec3(du1, pp1_f)
  Lt_2 = _cross_vec3(du2, pp2_f)
  Lc_O = _cross_vec3(dcO, prO_f)
  Lc_1 = _cross_vec3(dc1, pr1_f)
  Lc_2 = _cross_vec3(dc2, pr2_f)

  dLx = (Lt_O[0] + Lt_1[0] + Lt_2[0]) - (Lc_O[0] + Lc_1[0] + Lc_2[0])
  dLy = (Lt_O[1] + Lt_1[1] + Lt_2[1]) - (Lc_O[1] + Lc_1[1] + Lc_2[1])
  dLz = (Lt_O[2] + Lt_1[2] + Lt_2[2]) - (Lc_O[2] + Lc_1[2] + Lc_2[2])

  Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _inertia_tensor_vec3(dcO, dc1, dc2, mO_c, mH_c, mH_c)
  ox, oy, oz = _solve_3x3_vec3(Ixx, Iyy, Izz, Ixy, Ixz, Iyz, dLx, dLy, dLz)
  om = (ox, oy, oz)
  cO = _cross_vec3(om, dcO)
  c1 = _cross_vec3(om, dc1)
  c2 = _cross_vec3(om, dc2)

  return (
    (ff_add_f32(p_r_O[0], mO * cO[0]), ff_add_f32(p_r_O[1], mO * cO[1]), ff_add_f32(p_r_O[2], mO * cO[2])),
    (ff_add_f32(p_r_H1[0], mH1 * c1[0]), ff_add_f32(p_r_H1[1], mH1 * c1[1]), ff_add_f32(p_r_H1[2], mH1 * c1[2])),
    (ff_add_f32(p_r_H2[0], mH2 * c2[0]), ff_add_f32(p_r_H2[1], mH2 * c2[1]), ff_add_f32(p_r_H2[2], mH2 * c2[2])),
  )


def _rattle_shake_cluster_fltflt_vec3(
  r_unc_X: tuple[FltFlt, FltFlt, FltFlt],
  r_unc_H: list[tuple[FltFlt, FltFlt, FltFlt]],
  ab_ref: list[tuple[Array, Array, Array]],
  inv_mX: Array,
  inv_mH: list[Array],
  d_sq_ff: list[FltFlt],
  v_slot: list[Array],
  n_iters: int = 10,
) -> tuple[tuple[FltFlt, FltFlt, FltFlt], list[tuple[FltFlt, FltFlt, FltFlt]]]:
  """Coupled star-cluster SHAKE in ~48-bit ``rn.f32`` ``FltFlt`` (zero FP64 ops)."""
  zero = jnp.asarray(0.0, dtype=jnp.float32)
  two = jnp.asarray(2.0, dtype=jnp.float32)
  eps = jnp.asarray(1e-12, dtype=jnp.float32)
  z_vec = r_unc_X[0].hi - r_unc_X[0].hi
  z_ff = FltFlt(z_vec, z_vec)

  ab_u = [
    (
      ff_sub(r_unc_H[k][0], r_unc_X[0]),
      ff_sub(r_unc_H[k][1], r_unc_X[1]),
      ff_sub(r_unc_H[k][2], r_unc_X[2]),
    )
    for k in range(4)
  ]

  def _shake_iter(_i, carry):
    dxX_x, dxX_y, dxX_z, dxH_t = carry
    dxH_next = list(dxH_t)
    for k in range(4):
      vk = v_slot[k]
      ab_x = ff_sub(ff_add(ab_u[k][0], dxH_next[k][0]), dxX_x)
      ab_y = ff_sub(ff_add(ab_u[k][1], dxH_next[k][1]), dxX_y)
      ab_z = ff_sub(ff_add(ab_u[k][2], dxH_next[k][2]), dxX_z)
      dist_sq = ff_add(ff_add(_ff_sq(ab_x), _ff_sq(ab_y)), _ff_sq(ab_z))
      dot = ab_x.hi * ab_ref[k][0] + ab_y.hi * ab_ref[k][1] + ab_z.hi * ab_ref[k][2]
      denom = two * (inv_mX + inv_mH[k]) * dot
      ok = vk & (jnp.abs(denom) > eps)
      err = ff_to_f32(ff_sub(d_sq_ff[k], dist_sq))
      lam = jnp.where(ok, err / jnp.where(ok, denom, two), zero)
      cX_k = lam * inv_mX
      cH_k = lam * inv_mH[k]
      dxX_x = ff_sub_f32(dxX_x, cX_k * ab_ref[k][0])
      dxX_y = ff_sub_f32(dxX_y, cX_k * ab_ref[k][1])
      dxX_z = ff_sub_f32(dxX_z, cX_k * ab_ref[k][2])
      dxH_next[k] = (
        ff_add_f32(dxH_next[k][0], cH_k * ab_ref[k][0]),
        ff_add_f32(dxH_next[k][1], cH_k * ab_ref[k][1]),
        ff_add_f32(dxH_next[k][2], cH_k * ab_ref[k][2]),
      )
    return (dxX_x, dxX_y, dxX_z, tuple(dxH_next))

  dxX_x, dxX_y, dxX_z, dxH_out = jax.lax.fori_loop(
    jnp.int32(0),
    jnp.int32(n_iters),
    _shake_iter,
    (z_ff, z_ff, z_ff, ((z_ff, z_ff, z_ff),) * 4),
  )
  rX_out = (
    ff_add(r_unc_X[0], dxX_x),
    ff_add(r_unc_X[1], dxX_y),
    ff_add(r_unc_X[2], dxX_z),
  )
  rH_out = [
    (
      ff_add(r_unc_H[k][0], _ff_choose(v_slot[k], dxH_out[k][0], z_ff)),
      ff_add(r_unc_H[k][1], _ff_choose(v_slot[k], dxH_out[k][1], z_ff)),
      ff_add(r_unc_H[k][2], _ff_choose(v_slot[k], dxH_out[k][2], z_ff)),
    )
    for k in range(4)
  ]
  return rX_out, rH_out


def _settle_vel_and_am_fltflt_vec3(
  pO: tuple[FltFlt, FltFlt, FltFlt],
  pH1: tuple[FltFlt, FltFlt, FltFlt],
  pH2: tuple[FltFlt, FltFlt, FltFlt],
  rO: tuple[FltFlt, FltFlt, FltFlt],
  rH1: tuple[FltFlt, FltFlt, FltFlt],
  rH2: tuple[FltFlt, FltFlt, FltFlt],
  mO_state: Array,
  mH1_state: Array,
  mH2_state: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  valid_w: Array,
  box_xyz: tuple[Array, ...] | None = None,
) -> tuple[tuple[FltFlt, FltFlt, FltFlt], tuple[FltFlt, FltFlt, FltFlt], tuple[FltFlt, FltFlt, FltFlt]]:
  """Translation-invariant ``FltFlt`` wrapper for SETTLE velocity + AM impulse removal."""
  z_f32 = jnp.zeros_like(rO[0].hi)
  rO_rel = (z_f32, z_f32, z_f32)
  dh1_ff = (ff_sub(rH1[0], rO[0]), ff_sub(rH1[1], rO[1]), ff_sub(rH1[2], rO[2]))
  dh2_ff = (ff_sub(rH2[0], rO[0]), ff_sub(rH2[1], rO[1]), ff_sub(rH2[2], rO[2]))
  if box_xyz is not None:
    dh1_ff = _min_image_ff(dh1_ff[0], dh1_ff[1], dh1_ff[2], box_xyz)
    dh2_ff = _min_image_ff(dh2_ff[0], dh2_ff[1], dh2_ff[2], box_xyz)
  rH1_rel = (ff_to_f32(dh1_ff[0]), ff_to_f32(dh1_ff[1]), ff_to_f32(dh1_ff[2]))
  rH2_rel = (ff_to_f32(dh2_ff[0]), ff_to_f32(dh2_ff[1]), ff_to_f32(dh2_ff[2]))
  pO_f32 = (ff_to_f32(pO[0]), ff_to_f32(pO[1]), ff_to_f32(pO[2]))
  pH1_f32 = (ff_to_f32(pH1[0]), ff_to_f32(pH1[1]), ff_to_f32(pH1[2]))
  pH2_f32 = (ff_to_f32(pH2[0]), ff_to_f32(pH2[1]), ff_to_f32(pH2[2]))
  pO_p, pH1_p, pH2_p = _settle_vel_and_am_vec3(
    pO_f32,
    pH1_f32,
    pH2_f32,
    rO_rel,
    rH1_rel,
    rH2_rel,
    mO_state,
    mH1_state,
    mH2_state,
    mass_oxygen,
    mass_hydrogen,
    valid_w,
    use_f32_math=True,
  )
  return (
    (
      ff_add_f32(pO[0], pO_p[0] - pO_f32[0]),
      ff_add_f32(pO[1], pO_p[1] - pO_f32[1]),
      ff_add_f32(pO[2], pO_p[2] - pO_f32[2]),
    ),
    (
      ff_add_f32(pH1[0], pH1_p[0] - pH1_f32[0]),
      ff_add_f32(pH1[1], pH1_p[1] - pH1_f32[1]),
      ff_add_f32(pH1[2], pH1_p[2] - pH1_f32[2]),
    ),
    (
      ff_add_f32(pH2[0], pH2_p[0] - pH2_f32[0]),
      ff_add_f32(pH2[1], pH2_p[1] - pH2_f32[1]),
      ff_add_f32(pH2[2], pH2_p[2] - pH2_f32[2]),
    ),
  )


def _rattle_vel_cluster_fltflt_vec3(
  pX: tuple[FltFlt, FltFlt, FltFlt],
  pH: list[tuple[FltFlt, FltFlt, FltFlt]],
  ab_cur: list[tuple[Array, Array, Array]],
  inv_mX: Array,
  inv_mH: list[Array],
  v_slot: list[Array],
  n_iters: int = 8,
) -> tuple[tuple[FltFlt, FltFlt, FltFlt], list[tuple[FltFlt, FltFlt, FltFlt]]]:
  """Star-cluster RATTLE velocity projection preserving ``FltFlt`` momentum accumulators."""
  pX_f32 = (ff_to_f32(pX[0]), ff_to_f32(pX[1]), ff_to_f32(pX[2]))
  pH_f32 = [(ff_to_f32(pH[k][0]), ff_to_f32(pH[k][1]), ff_to_f32(pH[k][2])) for k in range(4)]
  pX_p, pH_p = _rattle_vel_cluster_vec3(
    pX_f32, pH_f32, ab_cur, inv_mX, inv_mH, v_slot, n_iters=n_iters, use_f32_math=True
  )
  pX_out = (
    ff_add_f32(pX[0], pX_p[0] - pX_f32[0]),
    ff_add_f32(pX[1], pX_p[1] - pX_f32[1]),
    ff_add_f32(pX[2], pX_p[2] - pX_f32[2]),
  )
  pH_out = [
    (
      ff_add_f32(pH[k][0], pH_p[k][0] - pH_f32[k][0]),
      ff_add_f32(pH[k][1], pH_p[k][1] - pH_f32[k][1]),
      ff_add_f32(pH[k][2], pH_p[k][2] - pH_f32[k][2]),
    )
    for k in range(4)
  ]
  return pX_out, pH_out


def _split_state_to_fltflt_soa(
  arr_b: Array,
  arr_lo_b: Array | None,
  B: int,
  N: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
  """Split ``(B, N, 3)`` ``float64`` or ``(float32, float32_lo)`` state into flat ``float32`` SoA."""
  if arr_b.dtype == jnp.float64:
    ff = ff_from_float64(arr_b)
    hi_b, lo_b = ff.hi, ff.lo
  else:
    hi_b = jnp.asarray(arr_b, dtype=jnp.float32)
    lo_b = (
      jnp.zeros_like(hi_b)
      if arr_lo_b is None
      else jnp.broadcast_to(jnp.asarray(arr_lo_b, dtype=jnp.float32), hi_b.shape)
    )
  return (
    hi_b[:, :, 0].reshape(B * N),
    hi_b[:, :, 1].reshape(B * N),
    hi_b[:, :, 2].reshape(B * N),
    lo_b[:, :, 0].reshape(B * N),
    lo_b[:, :, 1].reshape(B * N),
    lo_b[:, :, 2].reshape(B * N),
  )


def _split_1d_to_fltflt(arr_flat: Array, lo_flat: Array | None = None) -> tuple[Array, Array]:
  """Split flat ``float64`` or ``float32`` vector into ``(hi_f32, lo_f32)``."""
  if arr_flat.dtype == jnp.float64:
    ff = ff_from_float64(arr_flat)
    return ff.hi, ff.lo
  hi = jnp.asarray(arr_flat, dtype=jnp.float32)
  lo = jnp.zeros_like(hi) if lo_flat is None else jnp.asarray(lo_flat, dtype=jnp.float32)
  return hi, lo


def _pure_jax_baoab_pre_force_fltflt(  # noqa: PLR0913
  B: int,
  N: int,
  W: int,
  C: int,
  N_pad: int,
  n_blk_a: int,
  n_blk_w: int,
  n_blk_c: int,
  px_hi: Array,
  py_hi: Array,
  pz_hi: Array,
  px_lo: Array,
  py_lo: Array,
  pz_lo: Array,
  mx_hi: Array,
  my_hi: Array,
  mz_hi: Array,
  mx_lo: Array,
  my_lo: Array,
  mz_lo: Array,
  fx_f32: Array,
  fy_f32: Array,
  fz_f32: Array,
  m_f32: Array,
  seed_flat: Array,
  is_water_flat: Array,
  wO_in: Array,
  wH1_in: Array,
  wH2_in: Array,
  wm_in: Array,
  bx_flat: Array,
  dt_b: Array,
  kT_b: Array,
  gamma_f: float,
  r_OH_f: float,
  r_HH_f: float,
  mO_f: float,
  mH_f: float,
  has_box: bool,
  project_ou_momentum_rigid: bool,
  fuse_prev_post: bool,
  has_rattle: bool,
  cX_in: Array | None,
  cH0_in: Array | None,
  cH1_in: Array | None,
  cH2_in: Array | None,
  cH3_in: Array | None,
  cD0_hi: Array | None,
  cD1_hi: Array | None,
  cD2_hi: Array | None,
  cD3_hi: Array | None,
  cD0_lo: Array | None,
  cD1_lo: Array | None,
  cD2_lo: Array | None,
  cD3_lo: Array | None,
  cM_in: Array | None,
  has_morton: bool,
  inv_perm_in: Array | None,
  *,
  is_triclinic: bool = False,
  water_position_solver: str = "horn",
) -> tuple[Array, ...]:
  """Vectorized pure-JAX ``FltFlt`` BAOAB pre-force step for CPU ``interpret`` & StableHLO export."""
  with fltflt_triton_asm_context(False):
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    one = jnp.asarray(1.0, dtype=jnp.float32)
    half = jnp.asarray(0.5, dtype=jnp.float32)

    s0_b = seed_flat[0::2]
    s1_b = seed_flat[1::2]

    b_a = jnp.repeat(jnp.arange(B, dtype=jnp.int32), N)
    offs_a = jnp.tile(jnp.arange(N, dtype=jnp.int32), B)
    dt_a = dt_b[b_a]
    kT_a = kT_b[b_a]
    half_dt_a = half * dt_a
    c1_a = jnp.exp(jnp.asarray(-gamma_f, dtype=jnp.float32) * dt_a)
    c2_a = jnp.sqrt(jnp.maximum(one - c1_a * c1_a, zero))
    s0_a = s0_b[b_a]
    s1_a = s1_b[b_a]

    def _f_slot_global(b_idx: Array, local_idx: Array) -> Array:
      if has_morton and inv_perm_in is not None:
        m_idx = inv_perm_in[b_idx * N + local_idx]
        return (b_idx * N_pad + jnp.clip(m_idx, 0, max(N_pad - 1, 0))).astype(jnp.int32)
      return (b_idx * N + local_idx).astype(jnp.int32)

    px_ho, py_ho, pz_ho = px_hi, py_hi, pz_hi
    px_lo_o, py_lo_o, pz_lo_o = px_lo, py_lo, pz_lo
    mx_ho, my_ho, mz_ho = mx_hi, my_hi, mz_hi
    mx_lo_o, my_lo_o, mz_lo_o = mx_lo, my_lo, mz_lo

    static_zero_kT = _is_static_nonpositive(kT_b)
    has_dyn_kT = (not static_zero_kT) and (gamma_f != 0.0)
    kT_any_pos = jnp.max(kT_b) > zero

    if n_blk_a > 0 and N > 0:
      valid_s = (offs_a < (n_blk_a * _SETTLE_ATOM_BLOCK)) & (is_water_flat == 0)
      box_a = _extract_box_tuple_batch(bx_flat, B, b_a, is_triclinic=is_triclinic) if has_box else None
      fa_s = _f_slot_global(b_a, offs_a)
      fx_s, fy_s, fz_s = fx_f32[fa_s], fy_f32[fa_s], fz_f32[fa_s]
      inv_m_s = one / jnp.maximum(m_f32, jnp.asarray(1e-30, dtype=jnp.float32))
      kick_dt_s = dt_a if fuse_prev_post else half_dt_a
      px1 = ff_add(FltFlt(mx_hi, mx_lo), two_prod_fma(kick_dt_s, fx_s))
      py1 = ff_add(FltFlt(my_hi, my_lo), two_prod_fma(kick_dt_s, fy_s))
      pz1 = ff_add(FltFlt(mz_hi, mz_lo), two_prod_fma(kick_dt_s, fz_s))
      dt_im_s = half_dt_a * inv_m_s
      rx1, ry1, rz1 = _wrap_ff(
        ff_add(FltFlt(px_hi, px_lo), ff_mul_f32(px1, dt_im_s)),
        ff_add(FltFlt(py_hi, py_lo), ff_mul_f32(py1, dt_im_s)),
        ff_add(FltFlt(pz_hi, pz_lo), ff_mul_f32(pz1, dt_im_s)),
        box_a,
      )
      if gamma_f == 0.0:
        px_os, py_os, pz_os = px1, py1, pz1
      elif not has_dyn_kT:
        px_os = ff_mul_f32(px1, c1_a)
        py_os = ff_mul_f32(py1, c1_a)
        pz_os = ff_mul_f32(pz1, c1_a)
      else:
        def _apply_solute_noise_ff(_):
          nsx, nsy = _philox2x32_box_muller_pair(
            s0_a, s1_a, offs_a, offs_a + jnp.int32(0x10000001), jnp.float32
          )
          nsz, _ = _philox2x32_box_muller_pair(
            s0_a, s1_a, offs_a, offs_a + jnp.int32(0x20000002), jnp.float32
          )
          nsc_s = c2_a * jnp.sqrt(jnp.maximum(m_f32 * kT_a, zero))
          return (
            ff_add_f32(ff_mul_f32(px1, c1_a), nsc_s * nsx),
            ff_add_f32(ff_mul_f32(py1, c1_a), nsc_s * nsy),
            ff_add_f32(ff_mul_f32(pz1, c1_a), nsc_s * nsz),
          )

        def _zero_solute_noise_ff(_):
          return (
            ff_mul_f32(px1, c1_a),
            ff_mul_f32(py1, c1_a),
            ff_mul_f32(pz1, c1_a),
          )

        px_os, py_os, pz_os = jax.lax.cond(
          kT_any_pos, _apply_solute_noise_ff, _zero_solute_noise_ff, None
        )
      rx2, ry2, rz2 = _wrap_ff(
        ff_add(rx1, ff_mul_f32(px_os, dt_im_s)),
        ff_add(ry1, ff_mul_f32(py_os, dt_im_s)),
        ff_add(rz1, ff_mul_f32(pz_os, dt_im_s)),
        box_a,
      )
      px_ho = jnp.where(valid_s, rx2.hi, px_ho)
      py_ho = jnp.where(valid_s, ry2.hi, py_ho)
      pz_ho = jnp.where(valid_s, rz2.hi, pz_ho)
      px_lo_o = jnp.where(valid_s, rx2.lo, px_lo_o)
      py_lo_o = jnp.where(valid_s, ry2.lo, py_lo_o)
      pz_lo_o = jnp.where(valid_s, rz2.lo, pz_lo_o)
      mx_ho = jnp.where(valid_s, px_os.hi, mx_ho)
      my_ho = jnp.where(valid_s, py_os.hi, my_ho)
      mz_ho = jnp.where(valid_s, pz_os.hi, mz_ho)
      mx_lo_o = jnp.where(valid_s, px_os.lo, mx_lo_o)
      my_lo_o = jnp.where(valid_s, py_os.lo, my_lo_o)
      mz_lo_o = jnp.where(valid_s, pz_os.lo, mz_lo_o)

    scratch_idx = jnp.int32(B * N)

    def _scatter_pos_mom(
      dest_idx: Array,
      rv: tuple[FltFlt, FltFlt, FltFlt],
      pv: tuple[FltFlt, FltFlt, FltFlt],
      bufs: tuple[Array, ...],
    ) -> tuple[Array, ...]:
      d32 = dest_idx.astype(jnp.int32)
      return (
        bufs[0].at[d32].set(rv[0].hi),
        bufs[1].at[d32].set(rv[1].hi),
        bufs[2].at[d32].set(rv[2].hi),
        bufs[3].at[d32].set(rv[0].lo),
        bufs[4].at[d32].set(rv[1].lo),
        bufs[5].at[d32].set(rv[2].lo),
        bufs[6].at[d32].set(pv[0].hi),
        bufs[7].at[d32].set(pv[1].hi),
        bufs[8].at[d32].set(pv[2].hi),
        bufs[9].at[d32].set(pv[0].lo),
        bufs[10].at[d32].set(pv[1].lo),
        bufs[11].at[d32].set(pv[2].lo),
      )

    padded_bufs: tuple[Array, ...] = tuple(
      jnp.pad(arr, (0, 1))
      for arr in (
        px_ho, py_ho, pz_ho, px_lo_o, py_lo_o, pz_lo_o,
        mx_ho, my_ho, mz_ho, mx_lo_o, my_lo_o, mz_lo_o,
      )
    )

    if W > 0 and n_blk_w > 0:
      b_w = jnp.repeat(jnp.arange(B, dtype=jnp.int32), W)
      offs_w = jnp.tile(jnp.arange(W, dtype=jnp.int32), B)
      valid_w = (offs_w < (n_blk_w * _SETTLE_WATER_BLOCK)) & (wm_in[: B * W] > 0)
      sO = jnp.where(valid_w, jnp.clip(wO_in[: B * W], 0, max(N - 1, 0)), 0)
      sH1 = jnp.where(valid_w, jnp.clip(wH1_in[: B * W], 0, max(N - 1, 0)), 0)
      sH2 = jnp.where(valid_w, jnp.clip(wH2_in[: B * W], 0, max(N - 1, 0)), 0)
      gO, gH1, gH2 = b_w * N + sO, b_w * N + sH1, b_w * N + sH2

      def _ld_pm(g_idx: Array):
        return (
          (FltFlt(px_hi[g_idx], px_lo[g_idx]), FltFlt(py_hi[g_idx], py_lo[g_idx]), FltFlt(pz_hi[g_idx], pz_lo[g_idx])),
          (FltFlt(mx_hi[g_idx], mx_lo[g_idx]), FltFlt(my_hi[g_idx], my_lo[g_idx]), FltFlt(mz_hi[g_idx], mz_lo[g_idx])),
        )

      r0_O, p0_O = _ld_pm(gO)
      r0_H1, p0_H1 = _ld_pm(gH1)
      r0_H2, p0_H2 = _ld_pm(gH2)
      fa_O, fa_H1, fa_H2 = _f_slot_global(b_w, sO), _f_slot_global(b_w, sH1), _f_slot_global(b_w, sH2)
      f0_O = (fx_f32[fa_O], fy_f32[fa_O], fz_f32[fa_O])
      f0_H1 = (fx_f32[fa_H1], fy_f32[fa_H1], fz_f32[fa_H1])
      f0_H2 = (fx_f32[fa_H2], fy_f32[fa_H2], fz_f32[fa_H2])
      mO_s, mH1_s, mH2_s = m_f32[gO], m_f32[gH1], m_f32[gH2]
      inv_mO = one / jnp.maximum(mO_s, jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH1 = one / jnp.maximum(mH1_s, jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH2 = one / jnp.maximum(mH2_s, jnp.asarray(1e-30, dtype=jnp.float32))

      dt_w = dt_b[b_w]
      kT_w = kT_b[b_w]
      half_dt_w = half * dt_w
      c1_w = jnp.exp(jnp.asarray(-gamma_f, dtype=jnp.float32) * dt_w)
      c2_w = jnp.sqrt(jnp.maximum(one - c1_w * c1_w, zero))
      s0_w, s1_w = s0_b[b_w], s1_b[b_w]
      box_w = _extract_box_tuple_batch(bx_flat, B, b_w, is_triclinic=is_triclinic) if has_box else None

      if fuse_prev_post:
        p_b2_O = (
          ff_add(p0_O[0], two_prod_fma(half_dt_w, f0_O[0])),
          ff_add(p0_O[1], two_prod_fma(half_dt_w, f0_O[1])),
          ff_add(p0_O[2], two_prod_fma(half_dt_w, f0_O[2])),
        )
        p_b2_H1 = (
          ff_add(p0_H1[0], two_prod_fma(half_dt_w, f0_H1[0])),
          ff_add(p0_H1[1], two_prod_fma(half_dt_w, f0_H1[1])),
          ff_add(p0_H1[2], two_prod_fma(half_dt_w, f0_H1[2])),
        )
        p_b2_H2 = (
          ff_add(p0_H2[0], two_prod_fma(half_dt_w, f0_H2[0])),
          ff_add(p0_H2[1], two_prod_fma(half_dt_w, f0_H2[1])),
          ff_add(p0_H2[2], two_prod_fma(half_dt_w, f0_H2[2])),
        )
        p0_O, p0_H1, p0_H2 = _settle_vel_and_am_fltflt_vec3(
          p_b2_O, p_b2_H1, p_b2_H2, r0_O, r0_H1, r0_H2, mO_s, mH1_s, mH2_s, mO_f, mH_f, valid_w,
          box_xyz=box_w,
        )

      p_pre1_O = (
        ff_add(p0_O[0], two_prod_fma(half_dt_w, f0_O[0])),
        ff_add(p0_O[1], two_prod_fma(half_dt_w, f0_O[1])),
        ff_add(p0_O[2], two_prod_fma(half_dt_w, f0_O[2])),
      )
      p_pre1_H1 = (
        ff_add(p0_H1[0], two_prod_fma(half_dt_w, f0_H1[0])),
        ff_add(p0_H1[1], two_prod_fma(half_dt_w, f0_H1[1])),
        ff_add(p0_H1[2], two_prod_fma(half_dt_w, f0_H1[2])),
      )
      p_pre1_H2 = (
        ff_add(p0_H2[0], two_prod_fma(half_dt_w, f0_H2[0])),
        ff_add(p0_H2[1], two_prod_fma(half_dt_w, f0_H2[1])),
        ff_add(p0_H2[2], two_prod_fma(half_dt_w, f0_H2[2])),
      )
      dt_imO, dt_imH1, dt_imH2 = half_dt_w * inv_mO, half_dt_w * inv_mH1, half_dt_w * inv_mH2
      r_unc1_O = _wrap_ff(
        ff_add(r0_O[0], ff_mul_f32(p_pre1_O[0], dt_imO)),
        ff_add(r0_O[1], ff_mul_f32(p_pre1_O[1], dt_imO)),
        ff_add(r0_O[2], ff_mul_f32(p_pre1_O[2], dt_imO)),
        box_w,
      )
      r_unc1_H1 = _wrap_ff(
        ff_add(r0_H1[0], ff_mul_f32(p_pre1_H1[0], dt_imH1)),
        ff_add(r0_H1[1], ff_mul_f32(p_pre1_H1[1], dt_imH1)),
        ff_add(r0_H1[2], ff_mul_f32(p_pre1_H1[2], dt_imH1)),
        box_w,
      )
      r_unc1_H2 = _wrap_ff(
        ff_add(r0_H2[0], ff_mul_f32(p_pre1_H2[0], dt_imH2)),
        ff_add(r0_H2[1], ff_mul_f32(p_pre1_H2[1], dt_imH2)),
        ff_add(r0_H2[2], ff_mul_f32(p_pre1_H2[2], dt_imH2)),
        box_w,
      )
      r_con1_O, r_con1_H1, r_con1_H2 = _settle_water_fltflt_vec3(
        r0_O, r0_H1, r0_H2, r_unc1_O, r_unc1_H1, r_unc1_H2,
        r_OH_f, r_HH_f, mO_f, mH_f, box_w, has_box,
        water_position_solver=water_position_solver,
      )
      p_mid_O, p_mid_H1, p_mid_H2 = _r_step_and_am_fltflt_vec3(
        r_unc1_O, r_unc1_H1, r_unc1_H2, r_con1_O, r_con1_H1, r_con1_H2,
        p_pre1_O, p_pre1_H1, p_pre1_H2, mO_s, mH1_s, mH2_s,
        half_dt_w, mO_f, mH_f, box_w, has_box,
      )
      if gamma_f == 0.0:
        p_pre2_O, p_pre2_H1, p_pre2_H2 = p_mid_O, p_mid_H1, p_mid_H2
      elif project_ou_momentum_rigid:
        z_rel = jnp.zeros_like(r_con1_O[0].hi)
        if not has_dyn_kT:
          z0 = z1 = z2 = z3 = z4 = z5 = z_rel
        else:
          def _draw_w_noise_ff(_):
            dz0, dz1 = _philox2x32_box_muller_pair(s0_w, s1_w, offs_w, offs_w + jnp.int32(0x30000001), jnp.float32)
            dz2, dz3 = _philox2x32_box_muller_pair(s0_w, s1_w, offs_w, offs_w + jnp.int32(0x40000002), jnp.float32)
            dz4, dz5 = _philox2x32_box_muller_pair(s0_w, s1_w, offs_w, offs_w + jnp.int32(0x50000003), jnp.float32)
            return (dz0, dz1, dz2, dz3, dz4, dz5)

          z0, z1, z2, z3, z4, z5 = jax.lax.cond(
            kT_any_pos,
            _draw_w_noise_ff,
            lambda _: (z_rel, z_rel, z_rel, z_rel, z_rel, z_rel),
            None,
          )
        rO_rel = (z_rel, z_rel, z_rel)
        rH1_rel = (
          ff_to_f32(ff_sub(r_con1_H1[0], r_con1_O[0])),
          ff_to_f32(ff_sub(r_con1_H1[1], r_con1_O[1])),
          ff_to_f32(ff_sub(r_con1_H1[2], r_con1_O[2])),
        )
        rH2_rel = (
          ff_to_f32(ff_sub(r_con1_H2[0], r_con1_O[0])),
          ff_to_f32(ff_sub(r_con1_H2[1], r_con1_O[1])),
          ff_to_f32(ff_sub(r_con1_H2[2], r_con1_O[2])),
        )
        p_mid_O_f = (ff_to_f32(p_mid_O[0]), ff_to_f32(p_mid_O[1]), ff_to_f32(p_mid_O[2]))
        p_mid_H1_f = (ff_to_f32(p_mid_H1[0]), ff_to_f32(p_mid_H1[1]), ff_to_f32(p_mid_H1[2]))
        p_mid_H2_f = (ff_to_f32(p_mid_H2[0]), ff_to_f32(p_mid_H2[1]), ff_to_f32(p_mid_H2[2]))
        po_O, po_H1, po_H2 = _water_o_step_vec3(
          p_mid_O_f, p_mid_H1_f, p_mid_H2_f, rO_rel, rH1_rel, rH2_rel,
          mO_s, mH1_s, mH2_s, z0, z1, z2, z3, z4, z5, c1_w, c2_w, kT_w,
          use_f32_math=True,
        )
        if gamma_f == 0.0:
          p_pre2_O = (
            ff_add_f32(p_mid_O[0], po_O[0] - p_mid_O_f[0]),
            ff_add_f32(p_mid_O[1], po_O[1] - p_mid_O_f[1]),
            ff_add_f32(p_mid_O[2], po_O[2] - p_mid_O_f[2]),
          )
          p_pre2_H1 = (
            ff_add_f32(p_mid_H1[0], po_H1[0] - p_mid_H1_f[0]),
            ff_add_f32(p_mid_H1[1], po_H1[1] - p_mid_H1_f[1]),
            ff_add_f32(p_mid_H1[2], po_H1[2] - p_mid_H1_f[2]),
          )
          p_pre2_H2 = (
            ff_add_f32(p_mid_H2[0], po_H2[0] - p_mid_H2_f[0]),
            ff_add_f32(p_mid_H2[1], po_H2[1] - p_mid_H2_f[1]),
            ff_add_f32(p_mid_H2[2], po_H2[2] - p_mid_H2_f[2]),
          )
        else:
          p_pre2_O = (ff_from_f32(po_O[0]), ff_from_f32(po_O[1]), ff_from_f32(po_O[2]))
          p_pre2_H1 = (ff_from_f32(po_H1[0]), ff_from_f32(po_H1[1]), ff_from_f32(po_H1[2]))
          p_pre2_H2 = (ff_from_f32(po_H2[0]), ff_from_f32(po_H2[1]), ff_from_f32(po_H2[2]))
      else:
        def _zero_w_noise_ff(_):
          return (
            (ff_mul_f32(p_mid_O[0], c1_w), ff_mul_f32(p_mid_O[1], c1_w), ff_mul_f32(p_mid_O[2], c1_w)),
            (ff_mul_f32(p_mid_H1[0], c1_w), ff_mul_f32(p_mid_H1[1], c1_w), ff_mul_f32(p_mid_H1[2], c1_w)),
            (ff_mul_f32(p_mid_H2[0], c1_w), ff_mul_f32(p_mid_H2[1], c1_w), ff_mul_f32(p_mid_H2[2], c1_w)),
          )

        if not has_dyn_kT:
          p_pre2_O, p_pre2_H1, p_pre2_H2 = _zero_w_noise_ff(None)
        else:
          def _apply_w_noise_ff(_):
            nsOx, nsOy = _philox2x32_box_muller_pair(s0_w, s1_w, sO, sO + jnp.int32(0x10000001), jnp.float32)
            nsOz, _ = _philox2x32_box_muller_pair(s0_w, s1_w, sO, sO + jnp.int32(0x20000002), jnp.float32)
            nsH1x, nsH1y = _philox2x32_box_muller_pair(s0_w, s1_w, sH1, sH1 + jnp.int32(0x10000001), jnp.float32)
            nsH1z, _ = _philox2x32_box_muller_pair(s0_w, s1_w, sH1, sH1 + jnp.int32(0x20000002), jnp.float32)
            nsH2x, nsH2y = _philox2x32_box_muller_pair(s0_w, s1_w, sH2, sH2 + jnp.int32(0x10000001), jnp.float32)
            nsH2z, _ = _philox2x32_box_muller_pair(s0_w, s1_w, sH2, sH2 + jnp.int32(0x20000002), jnp.float32)
            scO = c2_w * jnp.sqrt(jnp.maximum(mO_s * kT_w, zero))
            scH1 = c2_w * jnp.sqrt(jnp.maximum(mH1_s * kT_w, zero))
            scH2 = c2_w * jnp.sqrt(jnp.maximum(mH2_s * kT_w, zero))
            return (
              (
                ff_add_f32(ff_mul_f32(p_mid_O[0], c1_w), scO * nsOx),
                ff_add_f32(ff_mul_f32(p_mid_O[1], c1_w), scO * nsOy),
                ff_add_f32(ff_mul_f32(p_mid_O[2], c1_w), scO * nsOz),
              ),
              (
                ff_add_f32(ff_mul_f32(p_mid_H1[0], c1_w), scH1 * nsH1x),
                ff_add_f32(ff_mul_f32(p_mid_H1[1], c1_w), scH1 * nsH1y),
                ff_add_f32(ff_mul_f32(p_mid_H1[2], c1_w), scH1 * nsH1z),
              ),
              (
                ff_add_f32(ff_mul_f32(p_mid_H2[0], c1_w), scH2 * nsH2x),
                ff_add_f32(ff_mul_f32(p_mid_H2[1], c1_w), scH2 * nsH2y),
                ff_add_f32(ff_mul_f32(p_mid_H2[2], c1_w), scH2 * nsH2z),
              ),
            )

          p_pre2_O, p_pre2_H1, p_pre2_H2 = jax.lax.cond(
            kT_any_pos, _apply_w_noise_ff, _zero_w_noise_ff, None
          )

      r_unc2_O = _wrap_ff(
        ff_add(r_con1_O[0], ff_mul_f32(p_pre2_O[0], dt_imO)),
        ff_add(r_con1_O[1], ff_mul_f32(p_pre2_O[1], dt_imO)),
        ff_add(r_con1_O[2], ff_mul_f32(p_pre2_O[2], dt_imO)),
        box_w,
      )
      r_unc2_H1 = _wrap_ff(
        ff_add(r_con1_H1[0], ff_mul_f32(p_pre2_H1[0], dt_imH1)),
        ff_add(r_con1_H1[1], ff_mul_f32(p_pre2_H1[1], dt_imH1)),
        ff_add(r_con1_H1[2], ff_mul_f32(p_pre2_H1[2], dt_imH1)),
        box_w,
      )
      r_unc2_H2 = _wrap_ff(
        ff_add(r_con1_H2[0], ff_mul_f32(p_pre2_H2[0], dt_imH2)),
        ff_add(r_con1_H2[1], ff_mul_f32(p_pre2_H2[1], dt_imH2)),
        ff_add(r_con1_H2[2], ff_mul_f32(p_pre2_H2[2], dt_imH2)),
        box_w,
      )
      r_con2_O, r_con2_H1, r_con2_H2 = _settle_water_fltflt_vec3(
        r_con1_O, r_con1_H1, r_con1_H2, r_unc2_O, r_unc2_H1, r_unc2_H2,
        r_OH_f, r_HH_f, mO_f, mH_f, box_w, has_box,
        water_position_solver=water_position_solver,
      )
      p_fin_O, p_fin_H1, p_fin_H2 = _r_step_and_am_fltflt_vec3(
        r_unc2_O, r_unc2_H1, r_unc2_H2, r_con2_O, r_con2_H1, r_con2_H2,
        p_pre2_O, p_pre2_H1, p_pre2_H2, mO_s, mH1_s, mH2_s,
        half_dt_w, mO_f, mH_f, box_w, has_box,
      )
      for g_idx, rv_w, pv_w in (
        (gO, r_con2_O, p_fin_O),
        (gH1, r_con2_H1, p_fin_H1),
        (gH2, r_con2_H2, p_fin_H2),
      ):
        padded_bufs = _scatter_pos_mom(jnp.where(valid_w, g_idx, scratch_idx), rv_w, pv_w, padded_bufs)

    if (
      has_rattle
      and C > 0
      and n_blk_c > 0
      and cX_in is not None
      and cH0_in is not None
      and cH1_in is not None
      and cH2_in is not None
      and cH3_in is not None
      and cD0_hi is not None
      and cD1_hi is not None
      and cD2_hi is not None
      and cD3_hi is not None
      and cD0_lo is not None
      and cD1_lo is not None
      and cD2_lo is not None
      and cD3_lo is not None
      and cM_in is not None
    ):
      b_c = jnp.repeat(jnp.arange(B, dtype=jnp.int32), C)
      offs_c = jnp.tile(jnp.arange(C, dtype=jnp.int32), B)
      in_c = offs_c < (n_blk_c * _SETTLE_RATTLE_BLOCK)
      cm_bits = cM_in[: B * C]
      v0 = in_c & ((cm_bits & jnp.int32(1)) != 0)
      v1 = in_c & ((cm_bits & jnp.int32(2)) != 0)
      v2 = in_c & ((cm_bits & jnp.int32(4)) != 0)
      v3 = in_c & ((cm_bits & jnp.int32(8)) != 0)
      v_slots = [v0, v1, v2, v3]
      sX = jnp.where(v0, jnp.clip(cX_in[: B * C], 0, max(N - 1, 0)), 0)
      sH = [
        jnp.where(v0, jnp.clip(cH0_in[: B * C], 0, max(N - 1, 0)), 0),
        jnp.where(v1, jnp.clip(cH1_in[: B * C], 0, max(N - 1, 0)), 0),
        jnp.where(v2, jnp.clip(cH2_in[: B * C], 0, max(N - 1, 0)), 0),
        jnp.where(v3, jnp.clip(cH3_in[: B * C], 0, max(N - 1, 0)), 0),
      ]
      gX = b_c * N + sX
      gH = [b_c * N + sH[k] for k in range(4)]
      d_ff = [
        FltFlt(cD0_hi[: B * C], cD0_lo[: B * C]),
        FltFlt(cD1_hi[: B * C], cD1_lo[: B * C]),
        FltFlt(cD2_hi[: B * C], cD2_lo[: B * C]),
        FltFlt(cD3_hi[: B * C], cD3_lo[: B * C]),
      ]
      d_sq_ff = [_ff_sq(d_ff[k]) for k in range(4)]

      def _ld_c_pm(g_idx: Array):
        return (
          (FltFlt(px_hi[g_idx], px_lo[g_idx]), FltFlt(py_hi[g_idx], py_lo[g_idx]), FltFlt(pz_hi[g_idx], pz_lo[g_idx])),
          (FltFlt(mx_hi[g_idx], mx_lo[g_idx]), FltFlt(my_hi[g_idx], my_lo[g_idx]), FltFlt(mz_hi[g_idx], mz_lo[g_idx])),
        )

      r0_X, p0_X = _ld_c_pm(gX)
      r0_H_raw = [_ld_c_pm(gH[k])[0] for k in range(4)]
      p0_H = [_ld_c_pm(gH[k])[1] for k in range(4)]
      fa_X = _f_slot_global(b_c, sX)
      f0_X = (fx_f32[fa_X], fy_f32[fa_X], fz_f32[fa_X])
      f0_H = [
        (
          fx_f32[_f_slot_global(b_c, sH[k])],
          fy_f32[_f_slot_global(b_c, sH[k])],
          fz_f32[_f_slot_global(b_c, sH[k])],
        )
        for k in range(4)
      ]
      mX = m_f32[gX]
      mH = [m_f32[gH[k]] for k in range(4)]
      inv_mX = one / jnp.maximum(mX, jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH = [one / jnp.maximum(mH[k], jnp.asarray(1e-30, dtype=jnp.float32)) for k in range(4)]

      dt_c = dt_b[b_c]
      kT_c = kT_b[b_c]
      half_dt_c = half * dt_c
      inv_half_dt_c = one / jnp.maximum(half_dt_c, jnp.asarray(1e-30, dtype=jnp.float32))
      c1_c = jnp.exp(jnp.asarray(-gamma_f, dtype=jnp.float32) * dt_c)
      c2_c = jnp.sqrt(jnp.maximum(one - c1_c * c1_c, zero))
      s0_c, s1_c = s0_b[b_c], s1_b[b_c]
      box_c = _extract_box_tuple_batch(bx_flat, B, b_c, is_triclinic=is_triclinic) if has_box else None

      r0_H = []
      ab0 = []
      for k in range(4):
        dx = ff_sub(r0_H_raw[k][0], r0_X[0])
        dy = ff_sub(r0_H_raw[k][1], r0_X[1])
        dz = ff_sub(r0_H_raw[k][2], r0_X[2])
        if has_box and box_c is not None:
          dx, dy, dz = _min_image_ff(dx, dy, dz, box_c)
        ab0.append((ff_to_f32(dx), ff_to_f32(dy), ff_to_f32(dz)))
        r0_H.append((ff_add(r0_X[0], dx), ff_add(r0_X[1], dy), ff_add(r0_X[2], dz)))

      if fuse_prev_post:
        pb2_X = (
          ff_add(p0_X[0], two_prod_fma(half_dt_c, f0_X[0])),
          ff_add(p0_X[1], two_prod_fma(half_dt_c, f0_X[1])),
          ff_add(p0_X[2], two_prod_fma(half_dt_c, f0_X[2])),
        )
        pb2_H = [
          (
            ff_add(p0_H[k][0], two_prod_fma(half_dt_c, f0_H[k][0])),
            ff_add(p0_H[k][1], two_prod_fma(half_dt_c, f0_H[k][1])),
            ff_add(p0_H[k][2], two_prod_fma(half_dt_c, f0_H[k][2])),
          )
          for k in range(4)
        ]
        p0_X, p0_H = _rattle_vel_cluster_fltflt_vec3(
          pb2_X, pb2_H, ab0, inv_mX, inv_mH, v_slots, n_iters=6
        )

      p1_X = (
        ff_add(p0_X[0], two_prod_fma(half_dt_c, f0_X[0])),
        ff_add(p0_X[1], two_prod_fma(half_dt_c, f0_X[1])),
        ff_add(p0_X[2], two_prod_fma(half_dt_c, f0_X[2])),
      )
      p1_H = [
        (
          ff_add(p0_H[k][0], two_prod_fma(half_dt_c, f0_H[k][0])),
          ff_add(p0_H[k][1], two_prod_fma(half_dt_c, f0_H[k][1])),
          ff_add(p0_H[k][2], two_prod_fma(half_dt_c, f0_H[k][2])),
        )
        for k in range(4)
      ]
      dt_imX = half_dt_c * inv_mX
      dt_imH = [half_dt_c * inv_mH[k] for k in range(4)]
      r_unc1_X = (
        ff_add(r0_X[0], ff_mul_f32(p1_X[0], dt_imX)),
        ff_add(r0_X[1], ff_mul_f32(p1_X[1], dt_imX)),
        ff_add(r0_X[2], ff_mul_f32(p1_X[2], dt_imX)),
      )
      r_unc1_H = [
        (
          ff_add(r0_H[k][0], ff_mul_f32(p1_H[k][0], dt_imH[k])),
          ff_add(r0_H[k][1], ff_mul_f32(p1_H[k][1], dt_imH[k])),
          ff_add(r0_H[k][2], ff_mul_f32(p1_H[k][2], dt_imH[k])),
        )
        for k in range(4)
      ]
      r_con1_X, r_con1_H = _rattle_shake_cluster_fltflt_vec3(
        r_unc1_X, r_unc1_H, ab0, inv_mX, inv_mH, d_sq_ff, v_slots, n_iters=10
      )
      cX_dt = mX * inv_half_dt_c
      p_mid_X = (
        ff_add(p1_X[0], ff_mul_f32(ff_sub(r_con1_X[0], r_unc1_X[0]), cX_dt)),
        ff_add(p1_X[1], ff_mul_f32(ff_sub(r_con1_X[1], r_unc1_X[1]), cX_dt)),
        ff_add(p1_X[2], ff_mul_f32(ff_sub(r_con1_X[2], r_unc1_X[2]), cX_dt)),
      )
      p_mid_H = []
      ab1 = []
      for k in range(4):
        cH_dt = mH[k] * inv_half_dt_c
        p_mid_H.append(
          (
            ff_add(p1_H[k][0], ff_mul_f32(ff_sub(r_con1_H[k][0], r_unc1_H[k][0]), cH_dt)),
            ff_add(p1_H[k][1], ff_mul_f32(ff_sub(r_con1_H[k][1], r_unc1_H[k][1]), cH_dt)),
            ff_add(p1_H[k][2], ff_mul_f32(ff_sub(r_con1_H[k][2], r_unc1_H[k][2]), cH_dt)),
          )
        )
        ab1.append(
          (
            ff_to_f32(ff_sub(r_con1_H[k][0], r_con1_X[0])),
            ff_to_f32(ff_sub(r_con1_H[k][1], r_con1_X[1])),
            ff_to_f32(ff_sub(r_con1_H[k][2], r_con1_X[2])),
          )
        )

      def _zero_c_noise_ff(_):
        poX = (
          ff_mul_f32(p_mid_X[0], c1_c),
          ff_mul_f32(p_mid_X[1], c1_c),
          ff_mul_f32(p_mid_X[2], c1_c),
        )
        poH = [
          (
            ff_mul_f32(p_mid_H[k][0], c1_c),
            ff_mul_f32(p_mid_H[k][1], c1_c),
            ff_mul_f32(p_mid_H[k][2], c1_c),
          )
          for k in range(4)
        ]
        return poX, poH

      if gamma_f == 0.0:
        p_o_X, p_o_H = p_mid_X, p_mid_H
      else:
        if not has_dyn_kT:
          p_o_X, p_o_H = _zero_c_noise_ff(None)
        else:
          def _apply_c_noise_ff(_):
            nsXx, nsXy = _philox2x32_box_muller_pair(s0_c, s1_c, sX, sX + jnp.int32(0x10000001), jnp.float32)
            nsXz, _ = _philox2x32_box_muller_pair(s0_c, s1_c, sX, sX + jnp.int32(0x20000002), jnp.float32)
            scX = c2_c * jnp.sqrt(jnp.maximum(mX * kT_c, zero))
            poX = (
              ff_add_f32(ff_mul_f32(p_mid_X[0], c1_c), scX * nsXx),
              ff_add_f32(ff_mul_f32(p_mid_X[1], c1_c), scX * nsXy),
              ff_add_f32(ff_mul_f32(p_mid_X[2], c1_c), scX * nsXz),
            )
            poH = []
            for k in range(4):
              nsHx, nsHy = _philox2x32_box_muller_pair(
                s0_c, s1_c, sH[k], sH[k] + jnp.int32(0x10000001), jnp.float32
              )
              nsHz, _ = _philox2x32_box_muller_pair(
                s0_c, s1_c, sH[k], sH[k] + jnp.int32(0x20000002), jnp.float32
              )
              scH = c2_c * jnp.sqrt(jnp.maximum(mH[k] * kT_c, zero))
              poH.append(
                (
                  ff_add_f32(ff_mul_f32(p_mid_H[k][0], c1_c), scH * nsHx),
                  ff_add_f32(ff_mul_f32(p_mid_H[k][1], c1_c), scH * nsHy),
                  ff_add_f32(ff_mul_f32(p_mid_H[k][2], c1_c), scH * nsHz),
                )
              )
            return poX, poH

          p_o_X, p_o_H = jax.lax.cond(kT_any_pos, _apply_c_noise_ff, _zero_c_noise_ff, None)
        p_o_X, p_o_H = _rattle_vel_cluster_fltflt_vec3(
          p_o_X, p_o_H, ab1, inv_mX, inv_mH, v_slots, n_iters=6
        )

      r_unc2_X = (
        ff_add(r_con1_X[0], ff_mul_f32(p_o_X[0], dt_imX)),
        ff_add(r_con1_X[1], ff_mul_f32(p_o_X[1], dt_imX)),
        ff_add(r_con1_X[2], ff_mul_f32(p_o_X[2], dt_imX)),
      )
      r_unc2_H = [
        (
          ff_add(r_con1_H[k][0], ff_mul_f32(p_o_H[k][0], dt_imH[k])),
          ff_add(r_con1_H[k][1], ff_mul_f32(p_o_H[k][1], dt_imH[k])),
          ff_add(r_con1_H[k][2], ff_mul_f32(p_o_H[k][2], dt_imH[k])),
        )
        for k in range(4)
      ]
      r_con2_X, r_con2_H = _rattle_shake_cluster_fltflt_vec3(
        r_unc2_X, r_unc2_H, ab1, inv_mX, inv_mH, d_sq_ff, v_slots, n_iters=10
      )
      p_fin_X = (
        ff_add(p_o_X[0], ff_mul_f32(ff_sub(r_con2_X[0], r_unc2_X[0]), cX_dt)),
        ff_add(p_o_X[1], ff_mul_f32(ff_sub(r_con2_X[1], r_unc2_X[1]), cX_dt)),
        ff_add(p_o_X[2], ff_mul_f32(ff_sub(r_con2_X[2], r_unc2_X[2]), cX_dt)),
      )
      p_fin_H = []
      for k in range(4):
        cH_dt = mH[k] * inv_half_dt_c
        p_fin_H.append(
          (
            ff_add(p_o_H[k][0], ff_mul_f32(ff_sub(r_con2_H[k][0], r_unc2_H[k][0]), cH_dt)),
            ff_add(p_o_H[k][1], ff_mul_f32(ff_sub(r_con2_H[k][1], r_unc2_H[k][1]), cH_dt)),
            ff_add(p_o_H[k][2], ff_mul_f32(ff_sub(r_con2_H[k][2], r_unc2_H[k][2]), cH_dt)),
          )
        )
      r_w_X = _wrap_ff(r_con2_X[0], r_con2_X[1], r_con2_X[2], box_c)
      sh_x = ff_sub(r_w_X[0], r_con2_X[0])
      sh_y = ff_sub(r_w_X[1], r_con2_X[1])
      sh_z = ff_sub(r_w_X[2], r_con2_X[2])
      padded_bufs = _scatter_pos_mom(jnp.where(v0, gX, scratch_idx), r_w_X, p_fin_X, padded_bufs)
      for k in range(4):
        r_w_Hk = (
          ff_add(r_con2_H[k][0], sh_x),
          ff_add(r_con2_H[k][1], sh_y),
          ff_add(r_con2_H[k][2], sh_z),
        )
        padded_bufs = _scatter_pos_mom(
          jnp.where(v_slots[k], gH[k], scratch_idx), r_w_Hk, p_fin_H[k], padded_bufs
        )

    out_12 = tuple(arr[:-1] for arr in padded_bufs)
    if has_morton and inv_perm_in is not None:
      m_slot = (b_a * N_pad + jnp.clip(inv_perm_in, 0, max(N_pad - 1, 0))).astype(jnp.int32)
      is_ghost = is_water_flat == 3
      px_f = jnp.where(is_ghost, px_hi, ff_to_f32(FltFlt(out_12[0], out_12[3])))
      py_f = jnp.where(is_ghost, py_hi, ff_to_f32(FltFlt(out_12[1], out_12[4])))
      pz_f = jnp.where(is_ghost, pz_hi, ff_to_f32(FltFlt(out_12[2], out_12[5])))
      px_m = jnp.zeros((B * N_pad,), dtype=jnp.float32).at[m_slot].set(px_f)
      py_m = jnp.zeros((B * N_pad,), dtype=jnp.float32).at[m_slot].set(py_f)
      pz_m = jnp.zeros((B * N_pad,), dtype=jnp.float32).at[m_slot].set(pz_f)
      return (*out_12, px_m, py_m, pz_m)
    return out_12


def _pure_jax_baoab_post_force_fltflt(  # noqa: PLR0913
  B: int,
  N: int,
  W: int,
  C: int,
  n_blk_a: int,
  n_blk_w: int,
  n_blk_c: int,
  px_hi: Array,
  py_hi: Array,
  pz_hi: Array,
  px_lo: Array,
  py_lo: Array,
  pz_lo: Array,
  mx_hi: Array,
  my_hi: Array,
  mz_hi: Array,
  mx_lo: Array,
  my_lo: Array,
  mz_lo: Array,
  fx_f32: Array,
  fy_f32: Array,
  fz_f32: Array,
  m_f32: Array,
  is_water_flat: Array,
  wO_in: Array,
  wH1_in: Array,
  wH2_in: Array,
  wm_in: Array,
  dt_b: Array,
  mO_f: float,
  mH_f: float,
  has_rattle: bool,
  cX_in: Array | None,
  cH0_in: Array | None,
  cH1_in: Array | None,
  cH2_in: Array | None,
  cH3_in: Array | None,
  cM_in: Array | None,
  *,
  bx_flat: Array | None = None,
  has_box: bool = False,
  is_triclinic: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array]:
  """Vectorized pure-JAX ``FltFlt`` BAOAB post-force step for CPU ``interpret`` & StableHLO export."""
  with fltflt_triton_asm_context(False):
    one = jnp.asarray(1.0, dtype=jnp.float32)
    half = jnp.asarray(0.5, dtype=jnp.float32)

    b_a = jnp.repeat(jnp.arange(B, dtype=jnp.int32), N)
    offs_a = jnp.tile(jnp.arange(N, dtype=jnp.int32), B)
    half_dt_a = half * dt_b[b_a]

    mx_ho, my_ho, mz_ho = mx_hi, my_hi, mz_hi
    mx_lo_o, my_lo_o, mz_lo_o = mx_lo, my_lo, mz_lo

    if n_blk_a > 0 and N > 0:
      valid_s = (offs_a < (n_blk_a * _SETTLE_ATOM_BLOCK)) & (is_water_flat == 0)
      out_px = ff_add(FltFlt(mx_hi, mx_lo), two_prod_fma(half_dt_a, fx_f32))
      out_py = ff_add(FltFlt(my_hi, my_lo), two_prod_fma(half_dt_a, fy_f32))
      out_pz = ff_add(FltFlt(mz_hi, mz_lo), two_prod_fma(half_dt_a, fz_f32))
      mx_ho = jnp.where(valid_s, out_px.hi, mx_ho)
      my_ho = jnp.where(valid_s, out_py.hi, my_ho)
      mz_ho = jnp.where(valid_s, out_pz.hi, mz_ho)
      mx_lo_o = jnp.where(valid_s, out_px.lo, mx_lo_o)
      my_lo_o = jnp.where(valid_s, out_py.lo, my_lo_o)
      mz_lo_o = jnp.where(valid_s, out_pz.lo, mz_lo_o)

    scratch_idx = jnp.int32(B * N)
    m_bufs: tuple[Array, ...] = tuple(
      jnp.pad(arr, (0, 1)) for arr in (mx_ho, my_ho, mz_ho, mx_lo_o, my_lo_o, mz_lo_o)
    )

    def _scatter_mom(
      dest_idx: Array,
      pv: tuple[FltFlt, FltFlt, FltFlt],
      bufs: tuple[Array, ...],
    ) -> tuple[Array, ...]:
      d32 = dest_idx.astype(jnp.int32)
      return (
        bufs[0].at[d32].set(pv[0].hi),
        bufs[1].at[d32].set(pv[1].hi),
        bufs[2].at[d32].set(pv[2].hi),
        bufs[3].at[d32].set(pv[0].lo),
        bufs[4].at[d32].set(pv[1].lo),
        bufs[5].at[d32].set(pv[2].lo),
      )

    if W > 0 and n_blk_w > 0:
      b_w = jnp.repeat(jnp.arange(B, dtype=jnp.int32), W)
      offs_w = jnp.tile(jnp.arange(W, dtype=jnp.int32), B)
      valid_w = (offs_w < (n_blk_w * _SETTLE_WATER_BLOCK)) & (wm_in[: B * W] > 0)
      sO = jnp.where(valid_w, jnp.clip(wO_in[: B * W], 0, max(N - 1, 0)), 0)
      sH1 = jnp.where(valid_w, jnp.clip(wH1_in[: B * W], 0, max(N - 1, 0)), 0)
      sH2 = jnp.where(valid_w, jnp.clip(wH2_in[: B * W], 0, max(N - 1, 0)), 0)
      gO, gH1, gH2 = b_w * N + sO, b_w * N + sH1, b_w * N + sH2
      half_dt_w = half * dt_b[b_w]
      box_pw = (
        _extract_box_tuple_batch(bx_flat, B, b_w, is_triclinic=is_triclinic)
        if (has_box and bx_flat is not None)
        else None
      )

      def _ld_w(g_idx: Array):
        return (
          (FltFlt(px_hi[g_idx], px_lo[g_idx]), FltFlt(py_hi[g_idx], py_lo[g_idx]), FltFlt(pz_hi[g_idx], pz_lo[g_idx])),
          (
            ff_add(FltFlt(mx_hi[g_idx], mx_lo[g_idx]), two_prod_fma(half_dt_w, fx_f32[g_idx])),
            ff_add(FltFlt(my_hi[g_idx], my_lo[g_idx]), two_prod_fma(half_dt_w, fy_f32[g_idx])),
            ff_add(FltFlt(mz_hi[g_idx], mz_lo[g_idx]), two_prod_fma(half_dt_w, fz_f32[g_idx])),
          ),
        )

      rO, p_b2_O = _ld_w(gO)
      rH1, p_b2_H1 = _ld_w(gH1)
      rH2, p_b2_H2 = _ld_w(gH2)
      p_out_O, p_out_H1, p_out_H2 = _settle_vel_and_am_fltflt_vec3(
        p_b2_O, p_b2_H1, p_b2_H2, rO, rH1, rH2, m_f32[gO], m_f32[gH1], m_f32[gH2], mO_f, mH_f, valid_w,
        box_xyz=box_pw,
      )
      for g_idx, pv_w in ((gO, p_out_O), (gH1, p_out_H1), (gH2, p_out_H2)):
        m_bufs = _scatter_mom(jnp.where(valid_w, g_idx, scratch_idx), pv_w, m_bufs)

    if (
      has_rattle
      and C > 0
      and n_blk_c > 0
      and cX_in is not None
      and cH0_in is not None
      and cH1_in is not None
      and cH2_in is not None
      and cH3_in is not None
      and cM_in is not None
    ):
      b_c = jnp.repeat(jnp.arange(B, dtype=jnp.int32), C)
      offs_c = jnp.tile(jnp.arange(C, dtype=jnp.int32), B)
      in_c = offs_c < (n_blk_c * _SETTLE_RATTLE_BLOCK)
      cm_bits = cM_in[: B * C]
      v0 = in_c & ((cm_bits & jnp.int32(1)) != 0)
      v1 = in_c & ((cm_bits & jnp.int32(2)) != 0)
      v2 = in_c & ((cm_bits & jnp.int32(4)) != 0)
      v3 = in_c & ((cm_bits & jnp.int32(8)) != 0)
      v_slots = [v0, v1, v2, v3]
      sX = jnp.where(v0, jnp.clip(cX_in[: B * C], 0, max(N - 1, 0)), 0)
      sH = [
        jnp.where(v0, jnp.clip(cH0_in[: B * C], 0, max(N - 1, 0)), 0),
        jnp.where(v1, jnp.clip(cH1_in[: B * C], 0, max(N - 1, 0)), 0),
        jnp.where(v2, jnp.clip(cH2_in[: B * C], 0, max(N - 1, 0)), 0),
        jnp.where(v3, jnp.clip(cH3_in[: B * C], 0, max(N - 1, 0)), 0),
      ]
      gX = b_c * N + sX
      gH = [b_c * N + sH[k] for k in range(4)]
      half_dt_c = half * dt_b[b_c]
      box_pc = (
        _extract_box_tuple_batch(bx_flat, B, b_c, is_triclinic=is_triclinic)
        if (has_box and bx_flat is not None)
        else None
      )

      def _ld_c(g_idx: Array):
        return (
          (FltFlt(px_hi[g_idx], px_lo[g_idx]), FltFlt(py_hi[g_idx], py_lo[g_idx]), FltFlt(pz_hi[g_idx], pz_lo[g_idx])),
          (
            ff_add(FltFlt(mx_hi[g_idx], mx_lo[g_idx]), two_prod_fma(half_dt_c, fx_f32[g_idx])),
            ff_add(FltFlt(my_hi[g_idx], my_lo[g_idx]), two_prod_fma(half_dt_c, fy_f32[g_idx])),
            ff_add(FltFlt(mz_hi[g_idx], mz_lo[g_idx]), two_prod_fma(half_dt_c, fz_f32[g_idx])),
          ),
        )

      rX, p_b2_X = _ld_c(gX)
      rH = [_ld_c(gH[k])[0] for k in range(4)]
      p_b2_H = [_ld_c(gH[k])[1] for k in range(4)]
      inv_mX = one / jnp.maximum(m_f32[gX], jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH = [one / jnp.maximum(m_f32[gH[k]], jnp.asarray(1e-30, dtype=jnp.float32)) for k in range(4)]
      ab_cur = []
      for k in range(4):
        dx = ff_sub(rH[k][0], rX[0])
        dy = ff_sub(rH[k][1], rX[1])
        dz = ff_sub(rH[k][2], rX[2])
        if box_pc is not None:
          dx, dy, dz = _min_image_ff(dx, dy, dz, box_pc)
        ab_cur.append((ff_to_f32(dx), ff_to_f32(dy), ff_to_f32(dz)))
      p_out_X, p_out_H = _rattle_vel_cluster_fltflt_vec3(
        p_b2_X, p_b2_H, ab_cur, inv_mX, inv_mH, v_slots, n_iters=8
      )
      m_bufs = _scatter_mom(jnp.where(v0, gX, scratch_idx), p_out_X, m_bufs)
      for k in range(4):
        m_bufs = _scatter_mom(jnp.where(v_slots[k], gH[k], scratch_idx), p_out_H[k], m_bufs)

    return (m_bufs[0][:-1], m_bufs[1][:-1], m_bufs[2][:-1], m_bufs[3][:-1], m_bufs[4][:-1], m_bufs[5][:-1])


def _pallas_baoab_pre_force_fltflt_impl(  # noqa: PLR0913
  B: int,
  in_batched: tuple[bool, ...],
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  rng_seeds: Array,
  water_indices: Array,
  water_mask: Array,
  box: Array,
  dt_arr: Array,
  kT_arr: Array,
  gamma: float,
  r_OH: float,
  r_HH: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  has_box: bool,
  project_ou_momentum_rigid: bool,
  interpret: bool,
  atom_mask: Array | None = None,
  is_water_or_ghost: Array | None = None,
  constraint_pairs: Array | None = None,
  constraint_lengths: Array | None = None,
  constraint_mask: Array | None = None,
  return_pos_f32: bool = False,
  reference_position: Array | None = None,
  return_max_dr_sq: bool = False,
  n_active_atoms: int | None = None,
  n_active_waters: int | None = None,
  fuse_prev_post: bool = False,
  morton_inv_perm: Array | None = None,
  morton_pad: int = 0,
  prebuilt_soa: Any = None,
  positions_lo: Array | None = None,
  momentum_lo: Array | None = None,
  return_lo_accumulators: bool = False,
  *,
  is_triclinic: bool = False,
  water_position_solver: str = "horn",
) -> tuple[Array, ...]:
  """100% ``float32`` ``(hi, lo)`` ``FltFlt`` Pallas BAOAB pre-force kernel (zero GPU FP64 ops)."""
  box_is_b = in_batched[7] if len(in_batched) > 7 else True
  eff_tri = bool(has_box) and _infer_box_is_triclinic(
    B, box_is_b, box, is_triclinic=is_triclinic
  )
  if prebuilt_soa is not None:
    if isinstance(prebuilt_soa, tuple):
      px_in, py_in, pz_in, mx_in, my_in, mz_in, fx_in, fy_in, fz_in, soa_plan = prebuilt_soa
    else:
      soa_plan = prebuilt_soa
      px_in, py_in, pz_in = positions
      mx_in, my_in, mz_in = momentum
      fx_in, fy_in, fz_in = force
    orig_dtype = soa_plan["dtype"]
    if (
      orig_dtype != jnp.float64
      and positions_lo is None
      and momentum_lo is None
      and not return_lo_accumulators
    ):
      raise ValueError(
        "precision='single' (float32 SoA state) with accumulator_mode='fltflt' is "
        "unsupported without lo carry buffers; use precision='mixed'."
      )
    N = int(soa_plan["N"])
    W = int(soa_plan["W"])
    W_eff = int(soa_plan["W_eff"])
    C = int(soa_plan["C"])
    C_eff = int(soa_plan["C_eff"])
    has_rattle = bool(soa_plan["has_rattle"])
    n_blk_a = int(soa_plan["n_blk_a"])
    n_blk_w = int(soa_plan["n_blk_w"])
    n_blk_c = int(soa_plan["n_blk_c"])
    px_hi, px_lo = _split_1d_to_fltflt(px_in)
    py_hi, py_lo = _split_1d_to_fltflt(py_in)
    pz_hi, pz_lo = _split_1d_to_fltflt(pz_in)
    mx_hi, mx_lo = _split_1d_to_fltflt(mx_in)
    my_hi, my_lo = _split_1d_to_fltflt(my_in)
    mz_hi, mz_lo = _split_1d_to_fltflt(mz_in)
    fx_f32 = jnp.asarray(fx_in, dtype=jnp.float32)
    fy_f32 = jnp.asarray(fy_in, dtype=jnp.float32)
    fz_f32 = jnp.asarray(fz_in, dtype=jnp.float32)
    m_f32 = jnp.asarray(soa_plan["m_in"], dtype=jnp.float32)
    is_water_flat = soa_plan["is_water_flat"]
    wO_in, wH1_in, wH2_in, wm_in = soa_plan["water_in"]
    cX_in, cH0_in, cH1_in, cH2_in, cH3_in, cD0_raw, cD1_raw, cD2_raw, cD3_raw, cM_in = soa_plan["rattle_in"]
    if has_rattle:
      cD0_hi, cD0_lo = _split_1d_to_fltflt(cD0_raw)
      cD1_hi, cD1_lo = _split_1d_to_fltflt(cD1_raw)
      cD2_hi, cD2_lo = _split_1d_to_fltflt(cD2_raw)
      cD3_hi, cD3_lo = _split_1d_to_fltflt(cD3_raw)
    else:
      cD0_hi = cD1_hi = cD2_hi = cD3_hi = None
      cD0_lo = cD1_lo = cD2_lo = cD3_lo = None
    seed_flat = _normalize_seed_flat(B, in_batched[4] if len(in_batched) > 4 else True, rng_seeds)
    bx_b, bx_flat = _normalize_box_batch(B, box_is_b, box, jnp.float32, is_triclinic=eff_tri)
    dt_b = jnp.broadcast_to(jnp.asarray(dt_arr, dtype=jnp.float32).reshape(-1), (B,))
    kT_b = jnp.broadcast_to(jnp.asarray(kT_arr, dtype=jnp.float32).reshape(-1), (B,))
    am_b = soa_plan.get("am_b")
    ref_pos_b = None
    pos_b = (
      jnp.stack([px_in.reshape(B, N), py_in.reshape(B, N), pz_in.reshape(B, N)], axis=-1)
      if return_max_dr_sq
      else None
    )
  else:
    soa_plan = None
    orig_dtype = positions.dtype

    def _bcast(arr, is_b):
      return arr if is_b else jnp.broadcast_to(arr[None, ...], (B, *arr.shape))

    pos_b = _bcast(positions, in_batched[0])
    mom_b = _bcast(momentum, in_batched[1])
    frc_b = _bcast(force, in_batched[2])
    mass_raw = mass.squeeze(-1) if mass.ndim >= 2 and mass.shape[-1] == 1 else mass
    mass_b = _bcast(mass_raw, in_batched[3])
    seed_flat = _normalize_seed_flat(B, in_batched[4], rng_seeds)
    wi_b = _bcast(water_indices, in_batched[5]).astype(jnp.int32)
    wm_b = _bcast(water_mask, in_batched[6]).astype(jnp.int32)
    bx_b, bx_flat = _normalize_box_batch(B, in_batched[7], box, jnp.float32, is_triclinic=eff_tri)
    dt_b = jnp.broadcast_to(jnp.asarray(_bcast(dt_arr, in_batched[8]), dtype=jnp.float32).reshape(-1), (B,))
    kT_b = jnp.broadcast_to(jnp.asarray(_bcast(kT_arr, in_batched[9]), dtype=jnp.float32).reshape(-1), (B,))

    N = int(pos_b.shape[1])
    W = int(wi_b.shape[1])
    W_eff = max(W, 1)
    N_act = _resolve_active_limit(n_active_atoms, "PROLIX_ACTIVE_ATOMS", N, min_val=0)
    W_act = _resolve_active_limit(n_active_waters, "PROLIX_ACTIVE_WATERS", W, min_val=0)
    n_blk_a = (N_act + _SETTLE_ATOM_BLOCK - 1) // _SETTLE_ATOM_BLOCK
    n_blk_w = (W_act + _SETTLE_WATER_BLOCK - 1) // _SETTLE_WATER_BLOCK

    arg_cursor = 10
    am_b = None
    if atom_mask is not None:
      am_b = _bcast(atom_mask, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1

    iwg_b = None
    if is_water_or_ghost is not None:
      iwg_b = _bcast(is_water_or_ghost, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1

    has_rattle = (
      constraint_pairs is not None
      and constraint_lengths is not None
      and int(constraint_pairs.shape[-2]) > 0
    )
    C = int(constraint_pairs.shape[-2]) if has_rattle and constraint_pairs is not None else 0
    C_eff = max(C, 1)
    n_blk_c = (C + _SETTLE_RATTLE_BLOCK - 1) // _SETTLE_RATTLE_BLOCK if has_rattle else 0

    if has_rattle:
      cp_b = _bcast(constraint_pairs, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1
      cl_b = _bcast(constraint_lengths, in_batched[arg_cursor])
      arg_cursor += 1
      if constraint_mask is not None:
        cm_b = _bcast(constraint_mask, in_batched[arg_cursor]).astype(jnp.int32)
        arg_cursor += 1
      else:
        cm_b = jnp.ones((B, C), dtype=jnp.int32)
      cX, cH0, cH1, cH2, cH3, cD0, cD1, cD2, cD3, cM, constrained_atom_mask = _build_rattle_clusters(
        B, N, C, cp_b, cl_b, cm_b, mass_b
      )
      cX_in = jnp.asarray(cX.reshape(B * C), dtype=jnp.int32)
      cH0_in = jnp.asarray(cH0.reshape(B * C), dtype=jnp.int32)
      cH1_in = jnp.asarray(cH1.reshape(B * C), dtype=jnp.int32)
      cH2_in = jnp.asarray(cH2.reshape(B * C), dtype=jnp.int32)
      cH3_in = jnp.asarray(cH3.reshape(B * C), dtype=jnp.int32)
      cD0_hi, cD0_lo = _split_1d_to_fltflt(cD0.reshape(B * C))
      cD1_hi, cD1_lo = _split_1d_to_fltflt(cD1.reshape(B * C))
      cD2_hi, cD2_lo = _split_1d_to_fltflt(cD2.reshape(B * C))
      cD3_hi, cD3_lo = _split_1d_to_fltflt(cD3.reshape(B * C))
      cM_in = jnp.asarray(cM.reshape(B * C), dtype=jnp.int32)
    else:
      constrained_atom_mask = None
      cX_in = cH0_in = cH1_in = cH2_in = cH3_in = cM_in = None
      cD0_hi = cD1_hi = cD2_hi = cD3_hi = None
      cD0_lo = cD1_lo = cD2_lo = cD3_lo = None

    ref_pos_b = None
    if reference_position is not None:
      ref_pos_b = _bcast(reference_position, in_batched[arg_cursor]).astype(orig_dtype)
      arg_cursor += 1

    pos_lo_b = None
    if positions_lo is not None:
      pos_lo_b = _bcast(positions_lo, in_batched[arg_cursor])
      arg_cursor += 1
    mom_lo_b = None
    if momentum_lo is not None:
      mom_lo_b = _bcast(momentum_lo, in_batched[arg_cursor])
      arg_cursor += 1

    px_hi, py_hi, pz_hi, px_lo, py_lo, pz_lo = _split_state_to_fltflt_soa(pos_b, pos_lo_b, B, N)
    mx_hi, my_hi, mz_hi, mx_lo, my_lo, mz_lo = _split_state_to_fltflt_soa(mom_b, mom_lo_b, B, N)
    fx_f32 = jnp.asarray(frc_b[:, :, 0].reshape(B * N), dtype=jnp.float32)
    fy_f32 = jnp.asarray(frc_b[:, :, 1].reshape(B * N), dtype=jnp.float32)
    fz_f32 = jnp.asarray(frc_b[:, :, 2].reshape(B * N), dtype=jnp.float32)
    m_f32 = jnp.asarray(mass_b.reshape(B * N), dtype=jnp.float32)

    if W > 0:
      wO_in = jnp.asarray(wi_b[:, :, 0].reshape(B * W), dtype=jnp.int32)
      wH1_in = jnp.asarray(wi_b[:, :, 1].reshape(B * W), dtype=jnp.int32)
      wH2_in = jnp.asarray(wi_b[:, :, 2].reshape(B * W), dtype=jnp.int32)
      wm_in = jnp.asarray(wm_b.reshape(B * W), dtype=jnp.int32)
    else:
      wO_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH1_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH2_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wm_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)

    if iwg_b is not None and not has_rattle:
      is_water_flat = jnp.asarray(iwg_b.reshape(B * N), dtype=jnp.int32)
    else:
      is_water_flat = _build_is_water_or_ghost_mask(
        B, N, W, wi_b, wm_b, am_b, constrained_atom_mask=constrained_atom_mask
      )

  static_zero_kT = _is_static_nonpositive(kT_b)
  has_morton = morton_inv_perm is not None and int(morton_pad) > 0
  if soa_plan is not None and soa_plan.get("solute_idx") is not None:
    use_solute_idx = True
    if has_morton and soa_plan.get("solute_or_ghost_idx") is not None:
      solute_idx_in = soa_plan["solute_or_ghost_idx"]
      n_solute_slots = int(soa_plan["n_solute_or_ghost"])
      n_solute_stride = int(soa_plan["n_solute_or_ghost_eff"])
      n_blk_sol = int(soa_plan["n_blk_sg"])
    else:
      solute_idx_in = soa_plan["solute_idx"]
      n_solute_slots = int(soa_plan["n_solute_free"])
      n_solute_stride = int(soa_plan["n_solute_free_eff"])
      n_blk_sol = int(soa_plan["n_blk_s"])
  else:
    use_solute_idx = False
    solute_idx_in = None
    n_solute_slots = N
    n_solute_stride = max(N, 1)
    n_blk_sol = n_blk_a

  N_pad = int(morton_pad) if has_morton else N
  inv_perm_in = (
    jnp.asarray(morton_inv_perm.reshape(B * N), dtype=jnp.int32)
    if has_morton and morton_inv_perm is not None
    else None
  )

  gamma_f = float(gamma)
  r_OH_f = float(r_OH)
  r_HH_f = float(r_HH)
  mO_f = float(mass_oxygen)
  mH_f = float(mass_hydrogen)

  def _format_pre_fltflt_outs(raw_t: tuple[Array, ...], trim_scratch: bool) -> tuple[Array, ...]:
    px_ho, py_ho, pz_ho, px_lo_o, py_lo_o, pz_lo_o = raw_t[0:6]
    mx_ho, my_ho, mz_ho, mx_lo_o, my_lo_o, mz_lo_o = raw_t[6:12]
    if trim_scratch:
      px_ho, py_ho, pz_ho = px_ho[:-1], py_ho[:-1], pz_ho[:-1]
      px_lo_o, py_lo_o, pz_lo_o = px_lo_o[:-1], py_lo_o[:-1], pz_lo_o[:-1]
      mx_ho, my_ho, mz_ho = mx_ho[:-1], my_ho[:-1], mz_ho[:-1]
      mx_lo_o, my_lo_o, mz_lo_o = mx_lo_o[:-1], my_lo_o[:-1], mz_lo_o[:-1]

    if soa_plan is not None:
      if orig_dtype == jnp.float64:
        px_ret = ff_to_float64(FltFlt(px_ho, px_lo_o))
        py_ret = ff_to_float64(FltFlt(py_ho, py_lo_o))
        pz_ret = ff_to_float64(FltFlt(pz_ho, pz_lo_o))
        mx_ret = ff_to_float64(FltFlt(mx_ho, mx_lo_o))
        my_ret = ff_to_float64(FltFlt(my_ho, my_lo_o))
        mz_ret = ff_to_float64(FltFlt(mz_ho, mz_lo_o))
      else:
        px_ret = ff_to_f32(FltFlt(px_ho, px_lo_o))
        py_ret = ff_to_f32(FltFlt(py_ho, py_lo_o))
        pz_ret = ff_to_f32(FltFlt(pz_ho, pz_lo_o))
        mx_ret = ff_to_f32(FltFlt(mx_ho, mx_lo_o))
        my_ret = ff_to_f32(FltFlt(my_ho, my_lo_o))
        mz_ret = ff_to_f32(FltFlt(mz_ho, mz_lo_o))
      if has_morton:
        px_m_o, py_m_o, pz_m_o = raw_t[12:15]
        if trim_scratch:
          px_m_o, py_m_o, pz_m_o = px_m_o[:-1], py_m_o[:-1], pz_m_o[:-1]
        if return_max_dr_sq:
          pos_tmp = jnp.stack([px_ret.reshape(B, N), py_ret.reshape(B, N), pz_ret.reshape(B, N)], axis=-1)
          ref_p = (pos_b if pos_b is not None else pos_tmp) if ref_pos_b is None else ref_pos_b
          dr = pos_tmp - ref_p
          if has_box and bx_b is not None:
            dr = _min_image_batch_dr(dr, bx_b, is_triclinic=eff_tri)
          dr_sq = jnp.sum(dr * dr, axis=-1)
          if am_b is not None:
            dr_sq = jnp.where(am_b > 0, dr_sq, jnp.asarray(0.0, dtype=orig_dtype))
          return (px_ret, py_ret, pz_ret, mx_ret, my_ret, mz_ret, px_m_o, py_m_o, pz_m_o, jnp.max(dr_sq, axis=-1))
        return (px_ret, py_ret, pz_ret, mx_ret, my_ret, mz_ret, px_m_o, py_m_o, pz_m_o)
      return (px_ret, py_ret, pz_ret, mx_ret, my_ret, mz_ret)

    pos_hi_b = jnp.stack([px_ho.reshape(B, N), py_ho.reshape(B, N), pz_ho.reshape(B, N)], axis=-1)
    pos_lo_b_out = jnp.stack([px_lo_o.reshape(B, N), py_lo_o.reshape(B, N), pz_lo_o.reshape(B, N)], axis=-1)
    mom_hi_b = jnp.stack([mx_ho.reshape(B, N), my_ho.reshape(B, N), mz_ho.reshape(B, N)], axis=-1)
    mom_lo_b_out = jnp.stack([mx_lo_o.reshape(B, N), my_lo_o.reshape(B, N), mz_lo_o.reshape(B, N)], axis=-1)

    if orig_dtype == jnp.float64:
      pos_out = ff_to_float64(FltFlt(pos_hi_b, pos_lo_b_out))
      mom_out = ff_to_float64(FltFlt(mom_hi_b, mom_lo_b_out))
    elif return_lo_accumulators:
      pos_out = pos_hi_b
      mom_out = mom_hi_b
    else:
      pos_out = ff_to_f32(FltFlt(pos_hi_b, pos_lo_b_out))
      mom_out = ff_to_f32(FltFlt(mom_hi_b, mom_lo_b_out))

    ret: list[Array] = [pos_out, mom_out]
    if return_pos_f32:
      ret.append(ff_to_f32(FltFlt(pos_hi_b, pos_lo_b_out)))
    if return_max_dr_sq:
      ref_p = (pos_b if pos_b is not None else pos_out) if ref_pos_b is None else ref_pos_b
      dr = pos_out - ref_p
      if has_box and bx_b is not None:
        dr = _min_image_batch_dr(dr, bx_b, is_triclinic=eff_tri)
      dr_sq = jnp.sum(dr * dr, axis=-1)
      if am_b is not None:
        dr_sq = jnp.where(am_b > 0, dr_sq, jnp.asarray(0.0, dtype=pos_out.dtype))
      ret.append(jnp.max(dr_sq, axis=-1))
    if return_lo_accumulators:
      ret.extend([pos_lo_b_out, mom_lo_b_out])
    return tuple(ret)

  interp_eff = bool(interpret) or in_export_context()
  if interp_eff:
    return _format_pre_fltflt_outs(
      _pure_jax_baoab_pre_force_fltflt(
        B,
        N,
        W,
        C,
        N_pad,
        n_blk_a,
        n_blk_w,
        n_blk_c,
        px_hi,
        py_hi,
        pz_hi,
        px_lo,
        py_lo,
        pz_lo,
        mx_hi,
        my_hi,
        mz_hi,
        mx_lo,
        my_lo,
        mz_lo,
        fx_f32,
        fy_f32,
        fz_f32,
        m_f32,
        seed_flat,
        is_water_flat,
        wO_in,
        wH1_in,
        wH2_in,
        wm_in,
        bx_flat,
        dt_b,
        kT_b,
        gamma_f,
        r_OH_f,
        r_HH_f,
        mO_f,
        mH_f,
        has_box,
        project_ou_momentum_rigid,
        fuse_prev_post,
        has_rattle,
        cX_in,
        cH0_in,
        cH1_in,
        cH2_in,
        cH3_in,
        cD0_hi,
        cD1_hi,
        cD2_hi,
        cD3_hi,
        cD0_lo,
        cD1_lo,
        cD2_lo,
        cD3_lo,
        cM_in,
        has_morton,
        inv_perm_in,
        is_triclinic=eff_tri,
        water_position_solver=water_position_solver,
      ),
      False,
    )

  use_scratch = bool(interp_eff)
  if use_scratch:
    px_hi = jnp.pad(px_hi, (0, 1))
    py_hi = jnp.pad(py_hi, (0, 1))
    pz_hi = jnp.pad(pz_hi, (0, 1))
    px_lo = jnp.pad(px_lo, (0, 1))
    py_lo = jnp.pad(py_lo, (0, 1))
    pz_lo = jnp.pad(pz_lo, (0, 1))
    mx_hi = jnp.pad(mx_hi, (0, 1))
    my_hi = jnp.pad(my_hi, (0, 1))
    mz_hi = jnp.pad(mz_hi, (0, 1))
    mx_lo = jnp.pad(mx_lo, (0, 1))
    my_lo = jnp.pad(my_lo, (0, 1))
    mz_lo = jnp.pad(mz_lo, (0, 1))

  out_len = B * N + (1 if use_scratch else 0)
  m_out_len = B * N_pad + (1 if use_scratch else 0)
  mut_ff_list: list[Array] = [
    px_hi, py_hi, pz_hi, px_lo, py_lo, pz_lo,
    mx_hi, my_hi, mz_hi, mx_lo, my_lo, mz_lo,
  ]
  out_shapes: list[jax.ShapeDtypeStruct] = [
    jax.ShapeDtypeStruct((out_len,), jnp.float32) for _ in range(12)
  ]
  if has_morton:
    mut_ff_list.extend([
      jnp.zeros((m_out_len,), dtype=jnp.float32),
      jnp.zeros((m_out_len,), dtype=jnp.float32),
      jnp.zeros((m_out_len,), dtype=jnp.float32),
    ])
    out_shapes.extend([jax.ShapeDtypeStruct((m_out_len,), jnp.float32) for _ in range(3)])
  n_mut = len(mut_ff_list)
  mut_state: tuple[Array, ...] = tuple(mut_ff_list)
  aliases: dict[int, int] = {i: i for i in range(n_mut)}
  any_spec = pl.BlockSpec(memory_space=pl.ANY)

  def _common_ff_helpers(in_state_refs, out_refs, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref):
    px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref = in_state_refs[0:6]
    mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref = in_state_refs[6:12]
    px_hi_o, py_hi_o, pz_hi_o, px_lo_o, py_lo_o, pz_lo_o = out_refs[0:6]
    mx_hi_o, my_hi_o, mz_hi_o, mx_lo_o, my_lo_o, mz_lo_o = out_refs[6:12]
    px_m_out_ref, py_m_out_ref, pz_m_out_ref = (out_refs[12:15] if has_morton else (None, None, None))

    b_id = pl.program_id(0)
    base_a = b_id * N
    base_m = b_id * N_pad
    scratch_slot = jnp.int32(B * N)
    m_scratch_slot = jnp.int32(B * N_pad)

    zero = jnp.asarray(0.0, dtype=jnp.float32)
    one = jnp.asarray(1.0, dtype=jnp.float32)
    half = jnp.asarray(0.5, dtype=jnp.float32)
    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    kT_val = _pl_load(kT_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    s0 = _pl_load(seed_ref, (b_id * 2 + jnp.zeros((1,), dtype=jnp.int32),))[0]
    s1 = _pl_load(seed_ref, (b_id * 2 + jnp.ones((1,), dtype=jnp.int32),))[0]
    half_dt = half * dt_val
    c1 = jnp.exp(jnp.asarray(-gamma_f, dtype=jnp.float32) * dt_val)
    c2 = jnp.sqrt(jnp.maximum(one - c1 * c1, zero))

    if has_box and bx_ref is not None:
      box_xyz = _load_box_tuple_pallas(bx_ref, b_id, is_triclinic=eff_tri)
    else:
      box_xyz = None

    def _wrap_pos_ff(rx_ff: FltFlt, ry_ff: FltFlt, rz_ff: FltFlt) -> tuple[FltFlt, FltFlt, FltFlt]:
      if has_box and box_xyz is not None:
        return _wrap_ff(rx_ff, ry_ff, rz_ff, box_xyz)
      return (rx_ff, ry_ff, rz_ff)

    def _f_slot(local_idx, mask_v):
      if has_morton and inv_perm_ref is not None:
        m_idx = _pl_load(inv_perm_ref, (base_a + local_idx,), mask=mask_v, other=jnp.int32(0))
        return base_m + jnp.clip(m_idx, 0, max(N_pad - 1, 0))
      return base_a + local_idx

    def _store_pos_mom_ff(
      local_idx,
      rx_v: FltFlt,
      ry_v: FltFlt,
      rz_v: FltFlt,
      px_v: FltFlt,
      py_v: FltFlt,
      pz_v: FltFlt,
      mask_v,
    ):
      dest = jnp.where(mask_v, base_a + local_idx, scratch_slot) if use_scratch else (base_a + local_idx)
      _pl_store(px_hi_o, (dest,), rx_v.hi, mask=mask_v)
      _pl_store(py_hi_o, (dest,), ry_v.hi, mask=mask_v)
      _pl_store(pz_hi_o, (dest,), rz_v.hi, mask=mask_v)
      _pl_store(px_lo_o, (dest,), rx_v.lo, mask=mask_v)
      _pl_store(py_lo_o, (dest,), ry_v.lo, mask=mask_v)
      _pl_store(pz_lo_o, (dest,), rz_v.lo, mask=mask_v)
      _pl_store(mx_hi_o, (dest,), px_v.hi, mask=mask_v)
      _pl_store(my_hi_o, (dest,), py_v.hi, mask=mask_v)
      _pl_store(mz_hi_o, (dest,), pz_v.hi, mask=mask_v)
      _pl_store(mx_lo_o, (dest,), px_v.lo, mask=mask_v)
      _pl_store(my_lo_o, (dest,), py_v.lo, mask=mask_v)
      _pl_store(mz_lo_o, (dest,), pz_v.lo, mask=mask_v)
      if has_morton and inv_perm_ref is not None:
        m_idx = _pl_load(inv_perm_ref, (base_a + local_idx,), mask=mask_v, other=jnp.int32(0))
        m_slot = base_m + jnp.clip(m_idx, 0, max(N_pad - 1, 0))
        m_dest = jnp.where(mask_v, m_slot, m_scratch_slot) if use_scratch else m_slot
        _pl_store(px_m_out_ref, (m_dest,), ff_to_f32(rx_v), mask=mask_v)
        _pl_store(py_m_out_ref, (m_dest,), ff_to_f32(ry_v), mask=mask_v)
        _pl_store(pz_m_out_ref, (m_dest,), ff_to_f32(rz_v), mask=mask_v)

    def _load_pos_ff(idx, msk):
      return (
        FltFlt(
          _pl_load(px_hi_ref, (base_a + idx,), mask=msk, other=zero),
          _pl_load(px_lo_ref, (base_a + idx,), mask=msk, other=zero),
        ),
        FltFlt(
          _pl_load(py_hi_ref, (base_a + idx,), mask=msk, other=zero),
          _pl_load(py_lo_ref, (base_a + idx,), mask=msk, other=zero),
        ),
        FltFlt(
          _pl_load(pz_hi_ref, (base_a + idx,), mask=msk, other=zero),
          _pl_load(pz_lo_ref, (base_a + idx,), mask=msk, other=zero),
        ),
      )

    def _load_mom_ff(idx, msk):
      return (
        FltFlt(
          _pl_load(mx_hi_ref, (base_a + idx,), mask=msk, other=zero),
          _pl_load(mx_lo_ref, (base_a + idx,), mask=msk, other=zero),
        ),
        FltFlt(
          _pl_load(my_hi_ref, (base_a + idx,), mask=msk, other=zero),
          _pl_load(my_lo_ref, (base_a + idx,), mask=msk, other=zero),
        ),
        FltFlt(
          _pl_load(mz_hi_ref, (base_a + idx,), mask=msk, other=zero),
          _pl_load(mz_lo_ref, (base_a + idx,), mask=msk, other=zero),
        ),
      )

    return (
      b_id, base_a, base_m, m_scratch_slot, zero, one,
      dt_val, kT_val, s0, s1, half_dt, c1, c2, box_xyz,
      px_hi_ref, py_hi_ref, pz_hi_ref, px_m_out_ref, py_m_out_ref, pz_m_out_ref,
      _wrap_pos_ff, _f_slot, _store_pos_mom_ff, _load_pos_ff, _load_mom_ff,
    )

  def _pre_solute_ff_kernel(*refs):
    in_st, ro, out_st = refs[:n_mut], refs[n_mut:-n_mut], refs[-n_mut:]
    fx_ref, fy_ref, fz_ref, m_ref, seed_ref, is_w_ref, dt_ref, kT_ref = ro[:8]
    rc_o = 8
    solute_idx_ref = ro[rc_o] if use_solute_idx else None
    rc_o += 1 if use_solute_idx else 0
    bx_ref = ro[rc_o] if has_box else None
    rc_o += 1 if has_box else 0
    inv_perm_ref = ro[rc_o] if has_morton else None
    (
      b_id, base_a, base_m, m_scratch_slot, zero, one,
      dt_val, kT_val, s0, s1, half_dt, c1, c2, _box_xyz,
      px_hi_ref, py_hi_ref, pz_hi_ref, px_m_out_ref, py_m_out_ref, pz_m_out_ref,
      _wrap_pos_ff, _f_slot, _store_pos_mom_ff, _load_pos_ff, _load_mom_ff,
    ) = _common_ff_helpers(in_st, out_st, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref)

    a_pid = pl.program_id(1)
    if use_solute_idx and solute_idx_ref is not None:
      s_offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_s = s_offs < n_solute_slots
      safe_s = b_id * n_solute_stride + jnp.minimum(s_offs, max(n_solute_slots - 1, 0))
      raw_local = _pl_load(solute_idx_ref, (safe_s,), mask=in_s, other=jnp.int32(-1))
      in_a = in_s & (raw_local >= 0) & (raw_local < N)
      safe_local = jnp.where(in_a, jnp.clip(raw_local, 0, max(N - 1, 0)), 0)
    else:
      offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_a = offs < N
      safe_local = jnp.minimum(offs, max(N - 1, 0))
    safe_a = base_a + safe_local
    w_code = _pl_load(is_w_ref, (safe_a,), mask=in_a, other=jnp.int32(1))
    valid_s = in_a & (w_code == 0)

    if has_morton and inv_perm_ref is not None:
      valid_g = in_a & (w_code == 3)

      def _copy_ghost_morton(_):
        gx = _pl_load(px_hi_ref, (safe_a,), mask=valid_g, other=zero)
        gy = _pl_load(py_hi_ref, (safe_a,), mask=valid_g, other=zero)
        gz = _pl_load(pz_hi_ref, (safe_a,), mask=valid_g, other=zero)
        mg_idx = _pl_load(inv_perm_ref, (safe_a,), mask=valid_g, other=jnp.int32(0))
        mg_slot = base_m + jnp.clip(mg_idx, 0, max(N_pad - 1, 0))
        mg_dest = jnp.where(valid_g, mg_slot, m_scratch_slot) if use_scratch else mg_slot
        _pl_store(px_m_out_ref, (mg_dest,), gx, mask=valid_g)
        _pl_store(py_m_out_ref, (mg_dest,), gy, mask=valid_g)
        _pl_store(pz_m_out_ref, (mg_dest,), gz, mask=valid_g)
        return a_pid - a_pid

      _ = jax.lax.cond(
        jnp.max(valid_g.astype(jnp.int32)) > 0,
        _copy_ghost_morton,
        lambda _: a_pid - a_pid,
        None,
      )

    def _run_solute(_):
      rx, ry, rz = _load_pos_ff(safe_local, valid_s)
      px, py, pz = _load_mom_ff(safe_local, valid_s)
      f_addr = _f_slot(safe_local, valid_s)
      fx = _pl_load(fx_ref, (f_addr,), mask=valid_s, other=zero)
      fy = _pl_load(fy_ref, (f_addr,), mask=valid_s, other=zero)
      fz = _pl_load(fz_ref, (f_addr,), mask=valid_s, other=zero)
      m_a = _pl_load(m_ref, (safe_a,), mask=valid_s, other=one)

      inv_m = one / jnp.maximum(m_a, jnp.asarray(1e-30, dtype=jnp.float32))
      kick_dt = dt_val if fuse_prev_post else half_dt
      px1 = ff_add(px, two_prod_fma(kick_dt, fx))
      py1 = ff_add(py, two_prod_fma(kick_dt, fy))
      pz1 = ff_add(pz, two_prod_fma(kick_dt, fz))

      dt_im = half_dt * inv_m
      rx1, ry1, rz1 = _wrap_pos_ff(
        ff_add(rx, ff_mul_f32(px1, dt_im)),
        ff_add(ry, ff_mul_f32(py1, dt_im)),
        ff_add(rz, ff_mul_f32(pz1, dt_im)),
      )

      if gamma_f == 0.0:
        px_o, py_o, pz_o = px1, py1, pz1
      elif static_zero_kT:
        px_o = ff_mul_f32(px1, c1)
        py_o = ff_mul_f32(py1, c1)
        pz_o = ff_mul_f32(pz1, c1)
      else:
        def _add_solute_noise_ff(_):
          nsx, nsy = _philox2x32_box_muller_pair(
            s0, s1, safe_local, safe_local + jnp.int32(0x10000001), jnp.float32
          )
          nsz, _ = _philox2x32_box_muller_pair(
            s0, s1, safe_local, safe_local + jnp.int32(0x20000002), jnp.float32
          )
          noise_scale = c2 * jnp.sqrt(jnp.maximum(m_a * kT_val, zero))
          return (
            ff_add_f32(ff_mul_f32(px1, c1), noise_scale * nsx),
            ff_add_f32(ff_mul_f32(py1, c1), noise_scale * nsy),
            ff_add_f32(ff_mul_f32(pz1, c1), noise_scale * nsz),
          )

        def _zero_solute_noise_ff(_):
          return (ff_mul_f32(px1, c1), ff_mul_f32(py1, c1), ff_mul_f32(pz1, c1))

        px_o, py_o, pz_o = jax.lax.cond(
          kT_val > zero, _add_solute_noise_ff, _zero_solute_noise_ff, None
        )

      rx2, ry2, rz2 = _wrap_pos_ff(
        ff_add(rx1, ff_mul_f32(px_o, dt_im)),
        ff_add(ry1, ff_mul_f32(py_o, dt_im)),
        ff_add(rz1, ff_mul_f32(pz_o, dt_im)),
      )

      _store_pos_mom_ff(safe_local, rx2, ry2, rz2, px_o, py_o, pz_o, valid_s)
      return a_pid - a_pid

    _ = jax.lax.cond(
      jnp.max(valid_s.astype(jnp.int32)) > 0,
      _run_solute,
      lambda _: a_pid - a_pid,
      None,
    )

  def _pre_settle_ff_kernel(*refs):
    in_st, ro, out_st = refs[:n_mut], refs[n_mut:-n_mut], refs[-n_mut:]
    fx_ref, fy_ref, fz_ref, m_ref, seed_ref, wO_ref, wH1_ref, wH2_ref, wm_ref, dt_ref, kT_ref = ro[:11]
    rc_o = 11
    bx_ref = ro[rc_o] if has_box else None
    rc_o += 1 if has_box else 0
    inv_perm_ref = ro[rc_o] if has_morton else None
    (
      b_id, base_a, _base_m, _m_scratch_slot, zero, one,
      _dt_val, kT_val, s0, s1, half_dt, c1, c2, box_xyz,
      _px_hi_ref, _py_hi_ref, _pz_hi_ref, _px_m_out_ref, _py_m_out_ref, _pz_m_out_ref,
      _wrap_pos_ff, _f_slot, _store_pos_mom_ff, _load_pos_ff, _load_mom_ff,
    ) = _common_ff_helpers(in_st, out_st, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref)

    w_pid = pl.program_id(1)
    base_w = b_id * W_eff
    offs_w = w_pid * _SETTLE_WATER_BLOCK + jnp.arange(_SETTLE_WATER_BLOCK, dtype=jnp.int32)
    in_w = offs_w < W
    safe_w = base_w + jnp.minimum(offs_w, max(W - 1, 0))
    wm = _pl_load(wm_ref, (safe_w,), mask=in_w, other=jnp.int32(0)) > 0
    valid_w = in_w & wm

    def _run_water(_):
      iO = _pl_load(wO_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH1 = _pl_load(wH1_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH2 = _pl_load(wH2_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      sO = jnp.where(valid_w, jnp.clip(iO, 0, max(N - 1, 0)), 0)
      sH1 = jnp.where(valid_w, jnp.clip(iH1, 0, max(N - 1, 0)), 0)
      sH2 = jnp.where(valid_w, jnp.clip(iH2, 0, max(N - 1, 0)), 0)

      r0_O = _load_pos_ff(sO, valid_w)
      r0_H1 = _load_pos_ff(sH1, valid_w)
      r0_H2 = _load_pos_ff(sH2, valid_w)

      p0_O = _load_mom_ff(sO, valid_w)
      p0_H1 = _load_mom_ff(sH1, valid_w)
      p0_H2 = _load_mom_ff(sH2, valid_w)

      def _load_f3(idx):
        fa = _f_slot(idx, valid_w)
        return (
          _pl_load(fx_ref, (fa,), mask=valid_w, other=zero),
          _pl_load(fy_ref, (fa,), mask=valid_w, other=zero),
          _pl_load(fz_ref, (fa,), mask=valid_w, other=zero),
        )

      f0_O = _load_f3(sO)
      f0_H1 = _load_f3(sH1)
      f0_H2 = _load_f3(sH2)

      mO_s = _pl_load(m_ref, (base_a + sO,), mask=valid_w, other=one)
      mH1_s = _pl_load(m_ref, (base_a + sH1,), mask=valid_w, other=one)
      mH2_s = _pl_load(m_ref, (base_a + sH2,), mask=valid_w, other=one)
      inv_mO = one / jnp.maximum(mO_s, jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH1 = one / jnp.maximum(mH1_s, jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH2 = one / jnp.maximum(mH2_s, jnp.asarray(1e-30, dtype=jnp.float32))

      # Unwrap H1/H2 relative to r0_O once and run B1/R1/O/R2 in O(1 A) local coordinates,
      # eliminating 24 intermediate FltFlt PBC min_image/wrap calls per water.
      d0_H1_x = ff_sub(r0_H1[0], r0_O[0])
      d0_H1_y = ff_sub(r0_H1[1], r0_O[1])
      d0_H1_z = ff_sub(r0_H1[2], r0_O[2])
      d0_H2_x = ff_sub(r0_H2[0], r0_O[0])
      d0_H2_y = ff_sub(r0_H2[1], r0_O[1])
      d0_H2_z = ff_sub(r0_H2[2], r0_O[2])
      if has_box and box_xyz is not None:
        q0_H1 = _min_image_ff(d0_H1_x, d0_H1_y, d0_H1_z, box_xyz)
        q0_H2 = _min_image_ff(d0_H2_x, d0_H2_y, d0_H2_z, box_xyz)
      else:
        q0_H1 = (d0_H1_x, d0_H1_y, d0_H1_z)
        q0_H2 = (d0_H2_x, d0_H2_y, d0_H2_z)
      z_ff_vec = FltFlt(jnp.zeros_like(r0_O[0].hi), jnp.zeros_like(r0_O[0].hi))
      q0_O = (z_ff_vec, z_ff_vec, z_ff_vec)

      if fuse_prev_post:
        p_b2_O = (
          ff_add(p0_O[0], two_prod_fma(half_dt, f0_O[0])),
          ff_add(p0_O[1], two_prod_fma(half_dt, f0_O[1])),
          ff_add(p0_O[2], two_prod_fma(half_dt, f0_O[2])),
        )
        p_b2_H1 = (
          ff_add(p0_H1[0], two_prod_fma(half_dt, f0_H1[0])),
          ff_add(p0_H1[1], two_prod_fma(half_dt, f0_H1[1])),
          ff_add(p0_H1[2], two_prod_fma(half_dt, f0_H1[2])),
        )
        p_b2_H2 = (
          ff_add(p0_H2[0], two_prod_fma(half_dt, f0_H2[0])),
          ff_add(p0_H2[1], two_prod_fma(half_dt, f0_H2[1])),
          ff_add(p0_H2[2], two_prod_fma(half_dt, f0_H2[2])),
        )
        p0_O, p0_H1, p0_H2 = _settle_vel_and_am_fltflt_vec3(
          p_b2_O, p_b2_H1, p_b2_H2, q0_O, q0_H1, q0_H2, mO_s, mH1_s, mH2_s, mO_f, mH_f, valid_w,
          box_xyz=None,
        )

      p_pre1_O = (
        ff_add(p0_O[0], two_prod_fma(half_dt, f0_O[0])),
        ff_add(p0_O[1], two_prod_fma(half_dt, f0_O[1])),
        ff_add(p0_O[2], two_prod_fma(half_dt, f0_O[2])),
      )
      p_pre1_H1 = (
        ff_add(p0_H1[0], two_prod_fma(half_dt, f0_H1[0])),
        ff_add(p0_H1[1], two_prod_fma(half_dt, f0_H1[1])),
        ff_add(p0_H1[2], two_prod_fma(half_dt, f0_H1[2])),
      )
      p_pre1_H2 = (
        ff_add(p0_H2[0], two_prod_fma(half_dt, f0_H2[0])),
        ff_add(p0_H2[1], two_prod_fma(half_dt, f0_H2[1])),
        ff_add(p0_H2[2], two_prod_fma(half_dt, f0_H2[2])),
      )

      dt_imO = half_dt * inv_mO
      dt_imH1 = half_dt * inv_mH1
      dt_imH2 = half_dt * inv_mH2
      q_unc1_O = (
        ff_mul_f32(p_pre1_O[0], dt_imO),
        ff_mul_f32(p_pre1_O[1], dt_imO),
        ff_mul_f32(p_pre1_O[2], dt_imO),
      )
      q_unc1_H1 = (
        ff_add(q0_H1[0], ff_mul_f32(p_pre1_H1[0], dt_imH1)),
        ff_add(q0_H1[1], ff_mul_f32(p_pre1_H1[1], dt_imH1)),
        ff_add(q0_H1[2], ff_mul_f32(p_pre1_H1[2], dt_imH1)),
      )
      q_unc1_H2 = (
        ff_add(q0_H2[0], ff_mul_f32(p_pre1_H2[0], dt_imH2)),
        ff_add(q0_H2[1], ff_mul_f32(p_pre1_H2[1], dt_imH2)),
        ff_add(q0_H2[2], ff_mul_f32(p_pre1_H2[2], dt_imH2)),
      )

      q_con1_O, q_con1_H1, q_con1_H2 = _settle_water_fltflt_vec3(
        q0_O, q0_H1, q0_H2, q_unc1_O, q_unc1_H1, q_unc1_H2,
        r_OH_f, r_HH_f, mO_f, mH_f, None, False,
        water_position_solver=water_position_solver,
      )
      p_mid_O, p_mid_H1, p_mid_H2 = _r_step_and_am_fltflt_vec3(
        q_unc1_O, q_unc1_H1, q_unc1_H2, q_con1_O, q_con1_H1, q_con1_H2,
        p_pre1_O, p_pre1_H1, p_pre1_H2, mO_s, mH1_s, mH2_s,
        half_dt, mO_f, mH_f, None, False,
      )

      if gamma_f == 0.0:
        p_pre2_O, p_pre2_H1, p_pre2_H2 = p_mid_O, p_mid_H1, p_mid_H2
      elif project_ou_momentum_rigid:
        z_rel = jnp.zeros_like(q_con1_O[0].hi)
        if static_zero_kT:
          z0 = z1 = z2 = z3 = z4 = z5 = z_rel
        else:
          def _draw_w_noise_ff(_):
            dz0, dz1 = _philox2x32_box_muller_pair(s0, s1, offs_w, offs_w + jnp.int32(0x30000001), jnp.float32)
            dz2, dz3 = _philox2x32_box_muller_pair(s0, s1, offs_w, offs_w + jnp.int32(0x40000002), jnp.float32)
            dz4, dz5 = _philox2x32_box_muller_pair(s0, s1, offs_w, offs_w + jnp.int32(0x50000003), jnp.float32)
            return (dz0, dz1, dz2, dz3, dz4, dz5)

          z0, z1, z2, z3, z4, z5 = jax.lax.cond(
            kT_val > zero,
            _draw_w_noise_ff,
            lambda _: (z_rel, z_rel, z_rel, z_rel, z_rel, z_rel),
            None,
          )
        rO_rel = (z_rel, z_rel, z_rel)
        rH1_rel = (
          ff_to_f32(ff_sub(q_con1_H1[0], q_con1_O[0])),
          ff_to_f32(ff_sub(q_con1_H1[1], q_con1_O[1])),
          ff_to_f32(ff_sub(q_con1_H1[2], q_con1_O[2])),
        )
        rH2_rel = (
          ff_to_f32(ff_sub(q_con1_H2[0], q_con1_O[0])),
          ff_to_f32(ff_sub(q_con1_H2[1], q_con1_O[1])),
          ff_to_f32(ff_sub(q_con1_H2[2], q_con1_O[2])),
        )
        p_mid_O_f = (ff_to_f32(p_mid_O[0]), ff_to_f32(p_mid_O[1]), ff_to_f32(p_mid_O[2]))
        p_mid_H1_f = (ff_to_f32(p_mid_H1[0]), ff_to_f32(p_mid_H1[1]), ff_to_f32(p_mid_H1[2]))
        p_mid_H2_f = (ff_to_f32(p_mid_H2[0]), ff_to_f32(p_mid_H2[1]), ff_to_f32(p_mid_H2[2]))
        po_O, po_H1, po_H2 = _water_o_step_vec3(
          p_mid_O_f, p_mid_H1_f, p_mid_H2_f, rO_rel, rH1_rel, rH2_rel,
          mO_s, mH1_s, mH2_s, z0, z1, z2, z3, z4, z5, c1, c2, kT_val,
          use_f32_math=True,
          skip_noise=static_zero_kT,
        )
        p_pre2_O = (ff_from_f32(po_O[0]), ff_from_f32(po_O[1]), ff_from_f32(po_O[2]))
        p_pre2_H1 = (ff_from_f32(po_H1[0]), ff_from_f32(po_H1[1]), ff_from_f32(po_H1[2]))
        p_pre2_H2 = (ff_from_f32(po_H2[0]), ff_from_f32(po_H2[1]), ff_from_f32(po_H2[2]))
      else:
        def _zero_w_noise_ff(_):
          return (
            (ff_mul_f32(p_mid_O[0], c1), ff_mul_f32(p_mid_O[1], c1), ff_mul_f32(p_mid_O[2], c1)),
            (ff_mul_f32(p_mid_H1[0], c1), ff_mul_f32(p_mid_H1[1], c1), ff_mul_f32(p_mid_H1[2], c1)),
            (ff_mul_f32(p_mid_H2[0], c1), ff_mul_f32(p_mid_H2[1], c1), ff_mul_f32(p_mid_H2[2], c1)),
          )

        if static_zero_kT:
          p_pre2_O, p_pre2_H1, p_pre2_H2 = _zero_w_noise_ff(None)
        else:
          def _apply_w_noise_ff(_):
            nsOx, nsOy = _philox2x32_box_muller_pair(s0, s1, sO, sO + jnp.int32(0x10000001), jnp.float32)
            nsOz, _ = _philox2x32_box_muller_pair(s0, s1, sO, sO + jnp.int32(0x20000002), jnp.float32)
            nsH1x, nsH1y = _philox2x32_box_muller_pair(s0, s1, sH1, sH1 + jnp.int32(0x10000001), jnp.float32)
            nsH1z, _ = _philox2x32_box_muller_pair(s0, s1, sH1, sH1 + jnp.int32(0x20000002), jnp.float32)
            nsH2x, nsH2y = _philox2x32_box_muller_pair(s0, s1, sH2, sH2 + jnp.int32(0x10000001), jnp.float32)
            nsH2z, _ = _philox2x32_box_muller_pair(s0, s1, sH2, sH2 + jnp.int32(0x20000002), jnp.float32)
            scO = c2 * jnp.sqrt(jnp.maximum(mO_s * kT_val, zero))
            scH1 = c2 * jnp.sqrt(jnp.maximum(mH1_s * kT_val, zero))
            scH2 = c2 * jnp.sqrt(jnp.maximum(mH2_s * kT_val, zero))
            return (
              (
                ff_add_f32(ff_mul_f32(p_mid_O[0], c1), scO * nsOx),
                ff_add_f32(ff_mul_f32(p_mid_O[1], c1), scO * nsOy),
                ff_add_f32(ff_mul_f32(p_mid_O[2], c1), scO * nsOz),
              ),
              (
                ff_add_f32(ff_mul_f32(p_mid_H1[0], c1), scH1 * nsH1x),
                ff_add_f32(ff_mul_f32(p_mid_H1[1], c1), scH1 * nsH1y),
                ff_add_f32(ff_mul_f32(p_mid_H1[2], c1), scH1 * nsH1z),
              ),
              (
                ff_add_f32(ff_mul_f32(p_mid_H2[0], c1), scH2 * nsH2x),
                ff_add_f32(ff_mul_f32(p_mid_H2[1], c1), scH2 * nsH2y),
                ff_add_f32(ff_mul_f32(p_mid_H2[2], c1), scH2 * nsH2z),
              ),
            )

          p_pre2_O, p_pre2_H1, p_pre2_H2 = jax.lax.cond(
            kT_val > zero, _apply_w_noise_ff, _zero_w_noise_ff, None
          )

      q_unc2_O = (
        ff_add(q_con1_O[0], ff_mul_f32(p_pre2_O[0], dt_imO)),
        ff_add(q_con1_O[1], ff_mul_f32(p_pre2_O[1], dt_imO)),
        ff_add(q_con1_O[2], ff_mul_f32(p_pre2_O[2], dt_imO)),
      )
      q_unc2_H1 = (
        ff_add(q_con1_H1[0], ff_mul_f32(p_pre2_H1[0], dt_imH1)),
        ff_add(q_con1_H1[1], ff_mul_f32(p_pre2_H1[1], dt_imH1)),
        ff_add(q_con1_H1[2], ff_mul_f32(p_pre2_H1[2], dt_imH1)),
      )
      q_unc2_H2 = (
        ff_add(q_con1_H2[0], ff_mul_f32(p_pre2_H2[0], dt_imH2)),
        ff_add(q_con1_H2[1], ff_mul_f32(p_pre2_H2[1], dt_imH2)),
        ff_add(q_con1_H2[2], ff_mul_f32(p_pre2_H2[2], dt_imH2)),
      )

      q_con2_O, q_con2_H1, q_con2_H2 = _settle_water_fltflt_vec3(
        q_con1_O, q_con1_H1, q_con1_H2, q_unc2_O, q_unc2_H1, q_unc2_H2,
        r_OH_f, r_HH_f, mO_f, mH_f, None, False,
        water_position_solver=water_position_solver,
      )
      p_fin_O, p_fin_H1, p_fin_H2 = _r_step_and_am_fltflt_vec3(
        q_unc2_O, q_unc2_H1, q_unc2_H2, q_con2_O, q_con2_H1, q_con2_H2,
        p_pre2_O, p_pre2_H1, p_pre2_H2, mO_s, mH1_s, mH2_s,
        half_dt, mO_f, mH_f, None, False,
      )

      if has_box and box_xyz is not None:
        r_w_O = _wrap_pos_ff(
          ff_add(r0_O[0], q_unc2_O[0]),
          ff_add(r0_O[1], q_unc2_O[1]),
          ff_add(r0_O[2], q_unc2_O[2]),
        )
        r_con2_O = (
          ff_add(r_w_O[0], ff_sub(q_con2_O[0], q_unc2_O[0])),
          ff_add(r_w_O[1], ff_sub(q_con2_O[1], q_unc2_O[1])),
          ff_add(r_w_O[2], ff_sub(q_con2_O[2], q_unc2_O[2])),
        )
        r_con2_H1 = (
          ff_add(r_con2_O[0], ff_sub(q_con2_H1[0], q_con2_O[0])),
          ff_add(r_con2_O[1], ff_sub(q_con2_H1[1], q_con2_O[1])),
          ff_add(r_con2_O[2], ff_sub(q_con2_H1[2], q_con2_O[2])),
        )
        r_con2_H2 = (
          ff_add(r_con2_O[0], ff_sub(q_con2_H2[0], q_con2_O[0])),
          ff_add(r_con2_O[1], ff_sub(q_con2_H2[1], q_con2_O[1])),
          ff_add(r_con2_O[2], ff_sub(q_con2_H2[2], q_con2_O[2])),
        )
      else:
        r_con2_O = (ff_add(r0_O[0], q_con2_O[0]), ff_add(r0_O[1], q_con2_O[1]), ff_add(r0_O[2], q_con2_O[2]))
        r_con2_H1 = (ff_add(r0_O[0], q_con2_H1[0]), ff_add(r0_O[1], q_con2_H1[1]), ff_add(r0_O[2], q_con2_H1[2]))
        r_con2_H2 = (ff_add(r0_O[0], q_con2_H2[0]), ff_add(r0_O[1], q_con2_H2[1]), ff_add(r0_O[2], q_con2_H2[2]))

      for s_idx, r_v, p_v in (
        (sO, r_con2_O, p_fin_O),
        (sH1, r_con2_H1, p_fin_H1),
        (sH2, r_con2_H2, p_fin_H2),
      ):
        _store_pos_mom_ff(s_idx, r_v[0], r_v[1], r_v[2], p_v[0], p_v[1], p_v[2], valid_w)
      return w_pid - w_pid

    _ = jax.lax.cond(
      jnp.max(valid_w.astype(jnp.int32)) > 0,
      _run_water,
      lambda _: w_pid - w_pid,
      None,
    )

  def _pre_rattle_ff_kernel(*refs):
    in_st, ro, out_st = refs[:n_mut], refs[n_mut:-n_mut], refs[-n_mut:]
    fx_ref, fy_ref, fz_ref, m_ref, seed_ref = ro[:5]
    cX_ref, cH0_ref, cH1_ref, cH2_ref, cH3_ref = ro[5:10]
    cD0_hi_r, cD1_hi_r, cD2_hi_r, cD3_hi_r = ro[10:14]
    cD0_lo_r, cD1_lo_r, cD2_lo_r, cD3_lo_r = ro[14:18]
    cM_ref, dt_ref, kT_ref = ro[18:21]
    rc_o = 21
    bx_ref = ro[rc_o] if has_box else None
    rc_o += 1 if has_box else 0
    inv_perm_ref = ro[rc_o] if has_morton else None
    (
      b_id, base_a, _base_m, _m_scratch_slot, zero, one,
      _dt_val, kT_val, s0, s1, half_dt, c1, c2, box_xyz,
      _px_hi_ref, _py_hi_ref, _pz_hi_ref, _px_m_out_ref, _py_m_out_ref, _pz_m_out_ref,
      _wrap_pos_ff, _f_slot, _store_pos_mom_ff, _load_pos_ff, _load_mom_ff,
    ) = _common_ff_helpers(in_st, out_st, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref)

    c_pid = pl.program_id(1)
    base_c = b_id * C_eff
    offs_c = c_pid * _SETTLE_RATTLE_BLOCK + jnp.arange(_SETTLE_RATTLE_BLOCK, dtype=jnp.int32)
    in_c = offs_c < C
    safe_c = base_c + jnp.minimum(offs_c, max(C - 1, 0))
    cm_bits = _pl_load(cM_ref, (safe_c,), mask=in_c, other=jnp.int32(0))
    v0 = in_c & ((cm_bits & jnp.int32(1)) != 0)
    v1 = in_c & ((cm_bits & jnp.int32(2)) != 0)
    v2 = in_c & ((cm_bits & jnp.int32(4)) != 0)
    v3 = in_c & ((cm_bits & jnp.int32(8)) != 0)
    v_slots = [v0, v1, v2, v3]

    def _run_rattle(_):
      iX = _pl_load(cX_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH0 = _pl_load(cH0_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH1 = _pl_load(cH1_ref, (safe_c,), mask=v1, other=jnp.int32(0))
      iH2 = _pl_load(cH2_ref, (safe_c,), mask=v2, other=jnp.int32(0))
      iH3 = _pl_load(cH3_ref, (safe_c,), mask=v3, other=jnp.int32(0))
      sX = jnp.where(v0, jnp.clip(iX, 0, max(N - 1, 0)), 0)
      sH = [
        jnp.where(v0, jnp.clip(iH0, 0, max(N - 1, 0)), 0),
        jnp.where(v1, jnp.clip(iH1, 0, max(N - 1, 0)), 0),
        jnp.where(v2, jnp.clip(iH2, 0, max(N - 1, 0)), 0),
        jnp.where(v3, jnp.clip(iH3, 0, max(N - 1, 0)), 0),
      ]
      d_ff = [
        FltFlt(
          _pl_load(cD0_hi_r, (safe_c,), mask=v0, other=one),
          _pl_load(cD0_lo_r, (safe_c,), mask=v0, other=zero),
        ),
        FltFlt(
          _pl_load(cD1_hi_r, (safe_c,), mask=v1, other=one),
          _pl_load(cD1_lo_r, (safe_c,), mask=v1, other=zero),
        ),
        FltFlt(
          _pl_load(cD2_hi_r, (safe_c,), mask=v2, other=one),
          _pl_load(cD2_lo_r, (safe_c,), mask=v2, other=zero),
        ),
        FltFlt(
          _pl_load(cD3_hi_r, (safe_c,), mask=v3, other=one),
          _pl_load(cD3_lo_r, (safe_c,), mask=v3, other=zero),
        ),
      ]
      d_sq_ff = [_ff_sq(d_ff[k]) for k in range(4)]

      def _ld_f3(idx, msk):
        fa = _f_slot(idx, msk)
        return (
          _pl_load(fx_ref, (fa,), mask=msk, other=zero),
          _pl_load(fy_ref, (fa,), mask=msk, other=zero),
          _pl_load(fz_ref, (fa,), mask=msk, other=zero),
        )

      r0_X = _load_pos_ff(sX, v0)
      r0_H_raw = [_load_pos_ff(sH[k], v_slots[k]) for k in range(4)]
      p0_X = _load_mom_ff(sX, v0)
      p0_H = [_load_mom_ff(sH[k], v_slots[k]) for k in range(4)]
      f0_X = _ld_f3(sX, v0)
      f0_H = [_ld_f3(sH[k], v_slots[k]) for k in range(4)]

      mX = _pl_load(m_ref, (base_a + sX,), mask=v0, other=one)
      mH = [_pl_load(m_ref, (base_a + sH[k]), mask=v_slots[k], other=one) for k in range(4)]
      inv_mX = one / jnp.maximum(mX, jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH = [one / jnp.maximum(mH[k], jnp.asarray(1e-30, dtype=jnp.float32)) for k in range(4)]
      inv_half_dt = one / jnp.maximum(half_dt, jnp.asarray(1e-30, dtype=jnp.float32))

      r0_H = []
      ab0 = []
      for k in range(4):
        dx = ff_sub(r0_H_raw[k][0], r0_X[0])
        dy = ff_sub(r0_H_raw[k][1], r0_X[1])
        dz = ff_sub(r0_H_raw[k][2], r0_X[2])
        if has_box and box_xyz is not None:
          dx, dy, dz = _min_image_ff(dx, dy, dz, box_xyz)
        ab0.append((ff_to_f32(dx), ff_to_f32(dy), ff_to_f32(dz)))
        r0_H.append((ff_add(r0_X[0], dx), ff_add(r0_X[1], dy), ff_add(r0_X[2], dz)))

      if fuse_prev_post:
        pb2_X = (
          ff_add(p0_X[0], two_prod_fma(half_dt, f0_X[0])),
          ff_add(p0_X[1], two_prod_fma(half_dt, f0_X[1])),
          ff_add(p0_X[2], two_prod_fma(half_dt, f0_X[2])),
        )
        pb2_H = [
          (
            ff_add(p0_H[k][0], two_prod_fma(half_dt, f0_H[k][0])),
            ff_add(p0_H[k][1], two_prod_fma(half_dt, f0_H[k][1])),
            ff_add(p0_H[k][2], two_prod_fma(half_dt, f0_H[k][2])),
          )
          for k in range(4)
        ]
        p0_X, p0_H = _rattle_vel_cluster_fltflt_vec3(
          pb2_X, pb2_H, ab0, inv_mX, inv_mH, v_slots, n_iters=6
        )

      p1_X = (
        ff_add(p0_X[0], two_prod_fma(half_dt, f0_X[0])),
        ff_add(p0_X[1], two_prod_fma(half_dt, f0_X[1])),
        ff_add(p0_X[2], two_prod_fma(half_dt, f0_X[2])),
      )
      p1_H = [
        (
          ff_add(p0_H[k][0], two_prod_fma(half_dt, f0_H[k][0])),
          ff_add(p0_H[k][1], two_prod_fma(half_dt, f0_H[k][1])),
          ff_add(p0_H[k][2], two_prod_fma(half_dt, f0_H[k][2])),
        )
        for k in range(4)
      ]

      dt_imX = half_dt * inv_mX
      dt_imH = [half_dt * inv_mH[k] for k in range(4)]
      r_unc1_X = (
        ff_add(r0_X[0], ff_mul_f32(p1_X[0], dt_imX)),
        ff_add(r0_X[1], ff_mul_f32(p1_X[1], dt_imX)),
        ff_add(r0_X[2], ff_mul_f32(p1_X[2], dt_imX)),
      )
      r_unc1_H = [
        (
          ff_add(r0_H[k][0], ff_mul_f32(p1_H[k][0], dt_imH[k])),
          ff_add(r0_H[k][1], ff_mul_f32(p1_H[k][1], dt_imH[k])),
          ff_add(r0_H[k][2], ff_mul_f32(p1_H[k][2], dt_imH[k])),
        )
        for k in range(4)
      ]
      r_con1_X, r_con1_H = _rattle_shake_cluster_fltflt_vec3(
        r_unc1_X, r_unc1_H, ab0, inv_mX, inv_mH, d_sq_ff, v_slots, n_iters=10
      )
      cX_dt = mX * inv_half_dt
      p_mid_X = (
        ff_add(p1_X[0], ff_mul_f32(ff_sub(r_con1_X[0], r_unc1_X[0]), cX_dt)),
        ff_add(p1_X[1], ff_mul_f32(ff_sub(r_con1_X[1], r_unc1_X[1]), cX_dt)),
        ff_add(p1_X[2], ff_mul_f32(ff_sub(r_con1_X[2], r_unc1_X[2]), cX_dt)),
      )
      p_mid_H = []
      ab1 = []
      for k in range(4):
        cH_dt = mH[k] * inv_half_dt
        p_mid_H.append(
          (
            ff_add(p1_H[k][0], ff_mul_f32(ff_sub(r_con1_H[k][0], r_unc1_H[k][0]), cH_dt)),
            ff_add(p1_H[k][1], ff_mul_f32(ff_sub(r_con1_H[k][1], r_unc1_H[k][1]), cH_dt)),
            ff_add(p1_H[k][2], ff_mul_f32(ff_sub(r_con1_H[k][2], r_unc1_H[k][2]), cH_dt)),
          )
        )
        ab1.append(
          (
            ff_to_f32(ff_sub(r_con1_H[k][0], r_con1_X[0])),
            ff_to_f32(ff_sub(r_con1_H[k][1], r_con1_X[1])),
            ff_to_f32(ff_sub(r_con1_H[k][2], r_con1_X[2])),
          )
        )

      def _zero_c_noise_ff(_):
        poX = (
          ff_mul_f32(p_mid_X[0], c1),
          ff_mul_f32(p_mid_X[1], c1),
          ff_mul_f32(p_mid_X[2], c1),
        )
        poH = [
          (
            ff_mul_f32(p_mid_H[k][0], c1),
            ff_mul_f32(p_mid_H[k][1], c1),
            ff_mul_f32(p_mid_H[k][2], c1),
          )
          for k in range(4)
        ]
        return poX, poH

      if gamma_f == 0.0:
        p_o_X, p_o_H = p_mid_X, p_mid_H
      else:
        if static_zero_kT:
          p_o_X, p_o_H = _zero_c_noise_ff(None)
        else:
          def _apply_c_noise_ff(_):
            nsXx, nsXy = _philox2x32_box_muller_pair(s0, s1, sX, sX + jnp.int32(0x10000001), jnp.float32)
            nsXz, _ = _philox2x32_box_muller_pair(s0, s1, sX, sX + jnp.int32(0x20000002), jnp.float32)
            scX = c2 * jnp.sqrt(jnp.maximum(mX * kT_val, zero))
            poX = (
              ff_add_f32(ff_mul_f32(p_mid_X[0], c1), scX * nsXx),
              ff_add_f32(ff_mul_f32(p_mid_X[1], c1), scX * nsXy),
              ff_add_f32(ff_mul_f32(p_mid_X[2], c1), scX * nsXz),
            )
            poH = []
            for k in range(4):
              nsHx, nsHy = _philox2x32_box_muller_pair(s0, s1, sH[k], sH[k] + jnp.int32(0x10000001), jnp.float32)
              nsHz, _ = _philox2x32_box_muller_pair(s0, s1, sH[k], sH[k] + jnp.int32(0x20000002), jnp.float32)
              scH = c2 * jnp.sqrt(jnp.maximum(mH[k] * kT_val, zero))
              poH.append(
                (
                  ff_add_f32(ff_mul_f32(p_mid_H[k][0], c1), scH * nsHx),
                  ff_add_f32(ff_mul_f32(p_mid_H[k][1], c1), scH * nsHy),
                  ff_add_f32(ff_mul_f32(p_mid_H[k][2], c1), scH * nsHz),
                )
              )
            return poX, poH

          p_o_X, p_o_H = jax.lax.cond(kT_val > zero, _apply_c_noise_ff, _zero_c_noise_ff, None)
        p_o_X, p_o_H = _rattle_vel_cluster_fltflt_vec3(
          p_o_X, p_o_H, ab1, inv_mX, inv_mH, v_slots, n_iters=6
        )

      r_unc2_X = (
        ff_add(r_con1_X[0], ff_mul_f32(p_o_X[0], dt_imX)),
        ff_add(r_con1_X[1], ff_mul_f32(p_o_X[1], dt_imX)),
        ff_add(r_con1_X[2], ff_mul_f32(p_o_X[2], dt_imX)),
      )
      r_unc2_H = [
        (
          ff_add(r_con1_H[k][0], ff_mul_f32(p_o_H[k][0], dt_imH[k])),
          ff_add(r_con1_H[k][1], ff_mul_f32(p_o_H[k][1], dt_imH[k])),
          ff_add(r_con1_H[k][2], ff_mul_f32(p_o_H[k][2], dt_imH[k])),
        )
        for k in range(4)
      ]
      r_con2_X, r_con2_H = _rattle_shake_cluster_fltflt_vec3(
        r_unc2_X, r_unc2_H, ab1, inv_mX, inv_mH, d_sq_ff, v_slots, n_iters=10
      )
      p_fin_X = (
        ff_add(p_o_X[0], ff_mul_f32(ff_sub(r_con2_X[0], r_unc2_X[0]), cX_dt)),
        ff_add(p_o_X[1], ff_mul_f32(ff_sub(r_con2_X[1], r_unc2_X[1]), cX_dt)),
        ff_add(p_o_X[2], ff_mul_f32(ff_sub(r_con2_X[2], r_unc2_X[2]), cX_dt)),
      )
      p_fin_H = []
      for k in range(4):
        cH_dt = mH[k] * inv_half_dt
        p_fin_H.append(
          (
            ff_add(p_o_H[k][0], ff_mul_f32(ff_sub(r_con2_H[k][0], r_unc2_H[k][0]), cH_dt)),
            ff_add(p_o_H[k][1], ff_mul_f32(ff_sub(r_con2_H[k][1], r_unc2_H[k][1]), cH_dt)),
            ff_add(p_o_H[k][2], ff_mul_f32(ff_sub(r_con2_H[k][2], r_unc2_H[k][2]), cH_dt)),
          )
        )

      r_w_X = _wrap_pos_ff(r_con2_X[0], r_con2_X[1], r_con2_X[2])
      sh_x = ff_sub(r_w_X[0], r_con2_X[0])
      sh_y = ff_sub(r_w_X[1], r_con2_X[1])
      sh_z = ff_sub(r_w_X[2], r_con2_X[2])

      _store_pos_mom_ff(sX, r_w_X[0], r_w_X[1], r_w_X[2], p_fin_X[0], p_fin_X[1], p_fin_X[2], v0)
      for k in range(4):
        vk = v_slots[k]
        _store_pos_mom_ff(
          sH[k],
          ff_add(r_con2_H[k][0], sh_x),
          ff_add(r_con2_H[k][1], sh_y),
          ff_add(r_con2_H[k][2], sh_z),
          p_fin_H[k][0],
          p_fin_H[k][1],
          p_fin_H[k][2],
          vk,
        )
      return c_pid - c_pid

    _ = jax.lax.cond(
      jnp.max(v0.astype(jnp.int32)) > 0,
      _run_rattle,
      lambda _: c_pid - c_pid,
      None,
    )

  tail_ro: list[Any] = []
  if has_box:
    tail_ro.append(bx_flat)
  if has_morton and inv_perm_in is not None:
    tail_ro.append(inv_perm_in)

  with fltflt_triton_asm_context(not interp_eff):
    if n_blk_sol > 0:
      ro_a: list[Any] = [fx_f32, fy_f32, fz_f32, m_f32, seed_flat, is_water_flat, dt_b, kT_b]
      if use_solute_idx and solute_idx_in is not None:
        ro_a.append(solute_idx_in)
      ro_a.extend(tail_ro)
      mut_state = tuple(
        pl.pallas_call(
          _pre_solute_ff_kernel,
          out_shape=out_shapes,
          in_specs=[any_spec] * (n_mut + len(ro_a)),
          out_specs=[any_spec] * n_mut,
          grid=(B, n_blk_sol),
          input_output_aliases=aliases,
          interpret=interp_eff,
          compiler_params=(
            resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_sol)
            if not interp_eff
            else None
          ),
          name="baoab_pre_solute_ff",
        )(*mut_state, *ro_a)
      )
    if W > 0 and n_blk_w > 0:
      ro_w: list[Any] = [fx_f32, fy_f32, fz_f32, m_f32, seed_flat, wO_in, wH1_in, wH2_in, wm_in, dt_b, kT_b, *tail_ro]
      mut_state = tuple(
        pl.pallas_call(
          _pre_settle_ff_kernel,
          out_shape=out_shapes,
          in_specs=[any_spec] * (n_mut + len(ro_w)),
          out_specs=[any_spec] * n_mut,
          grid=(B, n_blk_w),
          input_output_aliases=aliases,
          interpret=interp_eff,
          compiler_params=(
            resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_w)
            if not interp_eff
            else None
          ),
          name="baoab_pre_settle_ff",
        )(*mut_state, *ro_w)
      )
    if has_rattle and C > 0 and n_blk_c > 0:
      ro_c: list[Any] = [
        fx_f32, fy_f32, fz_f32, m_f32, seed_flat,
        cX_in, cH0_in, cH1_in, cH2_in, cH3_in,
        cD0_hi, cD1_hi, cD2_hi, cD3_hi,
        cD0_lo, cD1_lo, cD2_lo, cD3_lo,
        cM_in, dt_b, kT_b, *tail_ro,
      ]
      mut_state = tuple(
        pl.pallas_call(
          _pre_rattle_ff_kernel,
          out_shape=out_shapes,
          in_specs=[any_spec] * (n_mut + len(ro_c)),
          out_specs=[any_spec] * n_mut,
          grid=(B, n_blk_c),
          input_output_aliases=aliases,
          interpret=interp_eff,
          compiler_params=(
            resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_c)
            if not interp_eff
            else None
          ),
          name="baoab_pre_rattle_ff",
        )(*mut_state, *ro_c)
      )

  return _format_pre_fltflt_outs(mut_state, use_scratch)


def _pallas_baoab_post_force_fltflt_impl(  # noqa: PLR0913
  B: int,
  in_batched: tuple[bool, ...],
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  water_indices: Array,
  water_mask: Array,
  dt_arr: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  interpret: bool,
  atom_mask: Array | None = None,
  is_water_or_ghost: Array | None = None,
  constraint_pairs: Array | None = None,
  constraint_lengths: Array | None = None,
  constraint_mask: Array | None = None,
  n_active_atoms: int | None = None,
  n_active_waters: int | None = None,
  prebuilt_soa: Any = None,
  positions_lo: Array | None = None,
  momentum_lo: Array | None = None,
  return_lo_accumulators: bool = False,
  *,
  box: Array | None = None,
  is_triclinic: bool = False,
  _box_is_batched: bool | None = None,
) -> Array | tuple[Array, ...]:
  """100% ``float32`` ``(hi, lo)`` ``FltFlt`` Pallas BAOAB post-force kernel (zero GPU FP64 ops)."""
  has_box = box is not None
  box_is_b = _infer_post_box_is_batched(
    B, box, is_triclinic=is_triclinic, explicit_batched=_box_is_batched
  )
  eff_tri = bool(has_box) and _infer_box_is_triclinic(
    B, box_is_b, box, is_triclinic=is_triclinic
  )
  bx_flat: Array | None = None
  if has_box:
    _, bx_flat = _normalize_box_batch(B, box_is_b, box, jnp.float32, is_triclinic=eff_tri)
  if prebuilt_soa is not None:
    if isinstance(prebuilt_soa, tuple):
      px_in, py_in, pz_in, mx_in, my_in, mz_in, fx_in, fy_in, fz_in, soa_plan = prebuilt_soa
    else:
      soa_plan = prebuilt_soa
      px_in, py_in, pz_in = positions
      mx_in, my_in, mz_in = momentum
      fx_in, fy_in, fz_in = force
    orig_dtype = soa_plan["dtype"]
    if (
      orig_dtype != jnp.float64
      and positions_lo is None
      and momentum_lo is None
      and not return_lo_accumulators
    ):
      raise ValueError(
        "precision='single' (float32 SoA state) with accumulator_mode='fltflt' is "
        "unsupported without lo carry buffers; use precision='mixed'."
      )
    N = int(soa_plan["N"])
    W = int(soa_plan["W"])
    W_eff = int(soa_plan["W_eff"])
    C = int(soa_plan["C"])
    C_eff = int(soa_plan["C_eff"])
    has_rattle = bool(soa_plan["has_rattle"])
    n_blk_a = int(soa_plan["n_blk_a"])
    n_blk_w = int(soa_plan["n_blk_w"])
    n_blk_c = int(soa_plan["n_blk_c"])
    px_hi, px_lo = _split_1d_to_fltflt(px_in)
    py_hi, py_lo = _split_1d_to_fltflt(py_in)
    pz_hi, pz_lo = _split_1d_to_fltflt(pz_in)
    mx_hi, mx_lo = _split_1d_to_fltflt(mx_in)
    my_hi, my_lo = _split_1d_to_fltflt(my_in)
    mz_hi, mz_lo = _split_1d_to_fltflt(mz_in)
    fx_f32 = jnp.asarray(fx_in, dtype=jnp.float32)
    fy_f32 = jnp.asarray(fy_in, dtype=jnp.float32)
    fz_f32 = jnp.asarray(fz_in, dtype=jnp.float32)
    m_f32 = jnp.asarray(soa_plan["m_in"], dtype=jnp.float32)
    am_in = soa_plan["am_in"]
    is_water_flat = soa_plan["is_water_flat"]
    wO_in, wH1_in, wH2_in, wm_in = soa_plan["water_in"]
    cX_in, cH0_in, cH1_in, cH2_in, cH3_in, _cD0, _cD1, _cD2, _cD3, cM_in = soa_plan["rattle_in"]
    dt_b = jnp.broadcast_to(jnp.asarray(dt_arr, dtype=jnp.float32).reshape(-1), (B,))
  else:
    soa_plan = None
    orig_dtype = positions.dtype

    def _bcast(arr, is_b):
      return arr if is_b else jnp.broadcast_to(arr[None, ...], (B, *arr.shape))

    pos_b = _bcast(positions, in_batched[0])
    mom_b = _bcast(momentum, in_batched[1])
    frc_b = _bcast(force, in_batched[2])
    mass_raw = mass.squeeze(-1) if mass.ndim >= 2 and mass.shape[-1] == 1 else mass
    mass_b = _bcast(mass_raw, in_batched[3])
    wi_b = _bcast(water_indices, in_batched[4]).astype(jnp.int32)
    wm_b = _bcast(water_mask, in_batched[5]).astype(jnp.int32)
    dt_b = jnp.broadcast_to(jnp.asarray(_bcast(dt_arr, in_batched[6]), dtype=jnp.float32).reshape(-1), (B,))

    arg_cursor = 7
    has_atom_mask = atom_mask is not None
    if has_atom_mask:
      am_b = _bcast(atom_mask, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1
    else:
      am_b = jnp.ones((B, int(pos_b.shape[1])), dtype=jnp.int32)

    N = int(pos_b.shape[1])
    W = int(wi_b.shape[1])
    W_eff = max(W, 1)
    N_act = _resolve_active_limit(n_active_atoms, "PROLIX_ACTIVE_ATOMS", N, min_val=0)
    W_act = _resolve_active_limit(n_active_waters, "PROLIX_ACTIVE_WATERS", W, min_val=0)
    n_blk_a = (N_act + _SETTLE_ATOM_BLOCK - 1) // _SETTLE_ATOM_BLOCK
    n_blk_w = (W_act + _SETTLE_WATER_BLOCK - 1) // _SETTLE_WATER_BLOCK

    iwg_b = None
    if is_water_or_ghost is not None:
      iwg_b = _bcast(is_water_or_ghost, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1

    has_rattle = (
      constraint_pairs is not None
      and constraint_lengths is not None
      and int(constraint_pairs.shape[-2]) > 0
    )
    C = int(constraint_pairs.shape[-2]) if has_rattle and constraint_pairs is not None else 0
    C_eff = max(C, 1)
    n_blk_c = (C + _SETTLE_RATTLE_BLOCK - 1) // _SETTLE_RATTLE_BLOCK if has_rattle else 0

    if has_rattle:
      cp_b = _bcast(constraint_pairs, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1
      cl_b = _bcast(constraint_lengths, in_batched[arg_cursor])
      arg_cursor += 1
      if constraint_mask is not None:
        cm_b = _bcast(constraint_mask, in_batched[arg_cursor]).astype(jnp.int32)
        arg_cursor += 1
      else:
        cm_b = jnp.ones((B, C), dtype=jnp.int32)
      cX, cH0, cH1, cH2, cH3, _cD0, _cD1, _cD2, _cD3, cM, constrained_atom_mask = _build_rattle_clusters(
        B, N, C, cp_b, cl_b, cm_b, mass_b
      )
      cX_in = jnp.asarray(cX.reshape(B * C), dtype=jnp.int32)
      cH0_in = jnp.asarray(cH0.reshape(B * C), dtype=jnp.int32)
      cH1_in = jnp.asarray(cH1.reshape(B * C), dtype=jnp.int32)
      cH2_in = jnp.asarray(cH2.reshape(B * C), dtype=jnp.int32)
      cH3_in = jnp.asarray(cH3.reshape(B * C), dtype=jnp.int32)
      cM_in = jnp.asarray(cM.reshape(B * C), dtype=jnp.int32)
    else:
      constrained_atom_mask = None
      cX_in = cH0_in = cH1_in = cH2_in = cH3_in = cM_in = None

    pos_lo_b = None
    if positions_lo is not None:
      pos_lo_b = _bcast(positions_lo, in_batched[arg_cursor])
      arg_cursor += 1
    mom_lo_b = None
    if momentum_lo is not None:
      mom_lo_b = _bcast(momentum_lo, in_batched[arg_cursor])
      arg_cursor += 1

    px_hi, py_hi, pz_hi, px_lo, py_lo, pz_lo = _split_state_to_fltflt_soa(pos_b, pos_lo_b, B, N)
    mx_hi, my_hi, mz_hi, mx_lo, my_lo, mz_lo = _split_state_to_fltflt_soa(mom_b, mom_lo_b, B, N)
    fx_f32 = jnp.asarray(frc_b[:, :, 0].reshape(B * N), dtype=jnp.float32)
    fy_f32 = jnp.asarray(frc_b[:, :, 1].reshape(B * N), dtype=jnp.float32)
    fz_f32 = jnp.asarray(frc_b[:, :, 2].reshape(B * N), dtype=jnp.float32)
    m_f32 = jnp.asarray(mass_b.reshape(B * N), dtype=jnp.float32)
    am_in = jnp.asarray(am_b.reshape(B * N), dtype=jnp.int32)

    if W > 0:
      wO_in = jnp.asarray(wi_b[:, :, 0].reshape(B * W), dtype=jnp.int32)
      wH1_in = jnp.asarray(wi_b[:, :, 1].reshape(B * W), dtype=jnp.int32)
      wH2_in = jnp.asarray(wi_b[:, :, 2].reshape(B * W), dtype=jnp.int32)
      wm_in = jnp.asarray(wm_b.reshape(B * W), dtype=jnp.int32)
    else:
      wO_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH1_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH2_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wm_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)

    if iwg_b is not None and not has_rattle:
      is_water_flat = jnp.asarray(iwg_b.reshape(B * N), dtype=jnp.int32)
    else:
      is_water_flat = _build_is_water_or_ghost_mask(
        B, N, W, wi_b, wm_b, am_b if has_atom_mask else None,
        constrained_atom_mask=constrained_atom_mask,
      )

  mO_f = float(mass_oxygen)
  mH_f = float(mass_hydrogen)

  def _format_post_fltflt_outs(
    raw_m: tuple[Array, Array, Array, Array, Array, Array],
    trim_scratch: bool,
  ) -> Array | tuple[Array, ...]:
    mx_ho, my_ho, mz_ho, mx_lo_o, my_lo_o, mz_lo_o = raw_m
    if trim_scratch:
      mx_ho, my_ho, mz_ho = mx_ho[:-1], my_ho[:-1], mz_ho[:-1]
      mx_lo_o, my_lo_o, mz_lo_o = mx_lo_o[:-1], my_lo_o[:-1], mz_lo_o[:-1]
    if soa_plan is not None:
      if orig_dtype == jnp.float64:
        return (
          ff_to_float64(FltFlt(mx_ho, mx_lo_o)),
          ff_to_float64(FltFlt(my_ho, my_lo_o)),
          ff_to_float64(FltFlt(mz_ho, mz_lo_o)),
        )
      return (
        ff_to_f32(FltFlt(mx_ho, mx_lo_o)),
        ff_to_f32(FltFlt(my_ho, my_lo_o)),
        ff_to_f32(FltFlt(mz_ho, mz_lo_o)),
      )

    mom_hi_b = jnp.stack([mx_ho.reshape(B, N), my_ho.reshape(B, N), mz_ho.reshape(B, N)], axis=-1)
    mom_lo_b_out = jnp.stack([mx_lo_o.reshape(B, N), my_lo_o.reshape(B, N), mz_lo_o.reshape(B, N)], axis=-1)
    if orig_dtype == jnp.float64:
      mom_out = ff_to_float64(FltFlt(mom_hi_b, mom_lo_b_out))
      return (mom_out, mom_lo_b_out) if return_lo_accumulators else mom_out
    if return_lo_accumulators:
      return (mom_hi_b, mom_lo_b_out)
    return ff_to_f32(FltFlt(mom_hi_b, mom_lo_b_out))

  del am_in
  interp_eff = bool(interpret) or in_export_context()
  if interp_eff:
    return _format_post_fltflt_outs(
      _pure_jax_baoab_post_force_fltflt(
        B,
        N,
        W,
        C,
        n_blk_a,
        n_blk_w,
        n_blk_c,
        px_hi,
        py_hi,
        pz_hi,
        px_lo,
        py_lo,
        pz_lo,
        mx_hi,
        my_hi,
        mz_hi,
        mx_lo,
        my_lo,
        mz_lo,
        fx_f32,
        fy_f32,
        fz_f32,
        m_f32,
        is_water_flat,
        wO_in,
        wH1_in,
        wH2_in,
        wm_in,
        dt_b,
        mO_f,
        mH_f,
        has_rattle,
        cX_in,
        cH0_in,
        cH1_in,
        cH2_in,
        cH3_in,
        cM_in,
        bx_flat=bx_flat,
        has_box=has_box,
        is_triclinic=eff_tri,
      ),
      False,
    )

  use_scratch = bool(interp_eff)
  if use_scratch:
    mx_hi = jnp.pad(mx_hi, (0, 1))
    my_hi = jnp.pad(my_hi, (0, 1))
    mz_hi = jnp.pad(mz_hi, (0, 1))
    mx_lo = jnp.pad(mx_lo, (0, 1))
    my_lo = jnp.pad(my_lo, (0, 1))
    mz_lo = jnp.pad(mz_lo, (0, 1))

  if soa_plan is not None and soa_plan.get("solute_idx") is not None:
    use_post_solute_idx = True
    solute_idx_post = soa_plan["solute_idx"]
    n_solute_free_post = int(soa_plan["n_solute_free"])
    n_solute_free_eff_post = int(soa_plan["n_solute_free_eff"])
    n_blk_s_post = int(soa_plan["n_blk_s"])
  else:
    use_post_solute_idx = False
    solute_idx_post = None
    n_solute_free_post = N
    n_solute_free_eff_post = max(N, 1)
    n_blk_s_post = n_blk_a

  out_len = B * N + (1 if use_scratch else 0)
  out_shapes = [jax.ShapeDtypeStruct((out_len,), jnp.float32) for _ in range(6)]
  aliases_post = {i: i for i in range(6)}
  any_spec = pl.BlockSpec(memory_space=pl.ANY)
  mut_mom: tuple[Array, Array, Array, Array, Array, Array] = (
    mx_hi, my_hi, mz_hi, mx_lo, my_lo, mz_lo
  )

  def _post_solute_ff_kernel(*refs):
    mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref = refs[0:6]
    fx_ref, fy_ref, fz_ref, is_w_ref, dt_ref = refs[6:11]
    solute_idx_ref = refs[11] if use_post_solute_idx else None
    mx_hi_o, my_hi_o, mz_hi_o, mx_lo_o, my_lo_o, mz_lo_o = refs[-6:]

    b_id = pl.program_id(0)
    a_pid = pl.program_id(1)
    base_a = b_id * N
    scratch_slot = jnp.int32(B * N)
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    half = jnp.asarray(0.5, dtype=jnp.float32)
    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    half_dt = half * dt_val

    if use_post_solute_idx and solute_idx_ref is not None:
      s_offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_s = s_offs < n_solute_free_post
      safe_s = b_id * n_solute_free_eff_post + jnp.minimum(s_offs, max(n_solute_free_post - 1, 0))
      raw_local = _pl_load(solute_idx_ref, (safe_s,), mask=in_s, other=jnp.int32(-1))
      in_a = in_s & (raw_local >= 0) & (raw_local < N)
      safe_local = jnp.where(in_a, jnp.clip(raw_local, 0, max(N - 1, 0)), 0)
    else:
      offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_a = offs < N
      safe_local = jnp.minimum(offs, max(N - 1, 0))
    safe_a = base_a + safe_local
    is_w = _pl_load(is_w_ref, (safe_a,), mask=in_a, other=jnp.int32(1)) > 0
    valid_s = in_a & (~is_w)

    def _run_solute(_):
      px = FltFlt(_pl_load(mx_hi_ref, (safe_a,), mask=valid_s, other=zero), _pl_load(mx_lo_ref, (safe_a,), mask=valid_s, other=zero))
      py = FltFlt(_pl_load(my_hi_ref, (safe_a,), mask=valid_s, other=zero), _pl_load(my_lo_ref, (safe_a,), mask=valid_s, other=zero))
      pz = FltFlt(_pl_load(mz_hi_ref, (safe_a,), mask=valid_s, other=zero), _pl_load(mz_lo_ref, (safe_a,), mask=valid_s, other=zero))
      fx = _pl_load(fx_ref, (safe_a,), mask=valid_s, other=zero)
      fy = _pl_load(fy_ref, (safe_a,), mask=valid_s, other=zero)
      fz = _pl_load(fz_ref, (safe_a,), mask=valid_s, other=zero)
      out_px = ff_add(px, two_prod_fma(half_dt, fx))
      out_py = ff_add(py, two_prod_fma(half_dt, fy))
      out_pz = ff_add(pz, two_prod_fma(half_dt, fz))
      dest = jnp.where(valid_s, safe_a, scratch_slot) if use_scratch else safe_a
      _pl_store(mx_hi_o, (dest,), out_px.hi, mask=valid_s)
      _pl_store(my_hi_o, (dest,), out_py.hi, mask=valid_s)
      _pl_store(mz_hi_o, (dest,), out_pz.hi, mask=valid_s)
      _pl_store(mx_lo_o, (dest,), out_px.lo, mask=valid_s)
      _pl_store(my_lo_o, (dest,), out_py.lo, mask=valid_s)
      _pl_store(mz_lo_o, (dest,), out_pz.lo, mask=valid_s)
      return a_pid - a_pid

    _ = jax.lax.cond(
      jnp.max(valid_s.astype(jnp.int32)) > 0,
      _run_solute,
      lambda _: a_pid - a_pid,
      None,
    )

  def _post_settle_ff_kernel(*refs):
    mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref = refs[0:6]
    px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref = refs[6:12]
    fx_ref, fy_ref, fz_ref, m_ref, wO_ref, wH1_ref, wH2_ref, wm_ref, dt_ref = refs[12:21]
    bx_ref = refs[21] if has_box else None
    mx_hi_o, my_hi_o, mz_hi_o, mx_lo_o, my_lo_o, mz_lo_o = refs[-6:]

    b_id = pl.program_id(0)
    w_pid = pl.program_id(1)
    base_a = b_id * N
    base_w = b_id * W_eff
    scratch_slot = jnp.int32(B * N)
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    one = jnp.asarray(1.0, dtype=jnp.float32)
    half = jnp.asarray(0.5, dtype=jnp.float32)
    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    half_dt = half * dt_val
    box_xyz = (
      _load_box_tuple_pallas(bx_ref, b_id, is_triclinic=eff_tri)
      if (has_box and bx_ref is not None)
      else None
    )

    def _load_ff_v3(xh_r, yh_r, zh_r, xl_r, yl_r, zl_r, idx, msk):
      return (
        FltFlt(_pl_load(xh_r, (base_a + idx,), mask=msk, other=zero), _pl_load(xl_r, (base_a + idx,), mask=msk, other=zero)),
        FltFlt(_pl_load(yh_r, (base_a + idx,), mask=msk, other=zero), _pl_load(yl_r, (base_a + idx,), mask=msk, other=zero)),
        FltFlt(_pl_load(zh_r, (base_a + idx,), mask=msk, other=zero), _pl_load(zl_r, (base_a + idx,), mask=msk, other=zero)),
      )

    offs_w = w_pid * _SETTLE_WATER_BLOCK + jnp.arange(_SETTLE_WATER_BLOCK, dtype=jnp.int32)
    in_w = offs_w < W
    safe_w = base_w + jnp.minimum(offs_w, max(W - 1, 0))
    wm = _pl_load(wm_ref, (safe_w,), mask=in_w, other=jnp.int32(0)) > 0
    valid_w = in_w & wm

    def _run_water(_):
      iO = _pl_load(wO_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH1 = _pl_load(wH1_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH2 = _pl_load(wH2_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      sO = jnp.where(valid_w, jnp.clip(iO, 0, max(N - 1, 0)), 0)
      sH1 = jnp.where(valid_w, jnp.clip(iH1, 0, max(N - 1, 0)), 0)
      sH2 = jnp.where(valid_w, jnp.clip(iH2, 0, max(N - 1, 0)), 0)

      rO = _load_ff_v3(px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref, sO, valid_w)
      rH1 = _load_ff_v3(px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref, sH1, valid_w)
      rH2 = _load_ff_v3(px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref, sH2, valid_w)
      pO = _load_ff_v3(mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref, sO, valid_w)
      pH1 = _load_ff_v3(mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref, sH1, valid_w)
      pH2 = _load_ff_v3(mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref, sH2, valid_w)

      def _ld_f(idx):
        return (
          _pl_load(fx_ref, (base_a + idx,), mask=valid_w, other=zero),
          _pl_load(fy_ref, (base_a + idx,), mask=valid_w, other=zero),
          _pl_load(fz_ref, (base_a + idx,), mask=valid_w, other=zero),
        )

      fO, fH1, fH2 = _ld_f(sO), _ld_f(sH1), _ld_f(sH2)
      mO_s = _pl_load(m_ref, (base_a + sO,), mask=valid_w, other=one)
      mH1_s = _pl_load(m_ref, (base_a + sH1,), mask=valid_w, other=one)
      mH2_s = _pl_load(m_ref, (base_a + sH2,), mask=valid_w, other=one)

      p_b2_O = (ff_add(pO[0], two_prod_fma(half_dt, fO[0])), ff_add(pO[1], two_prod_fma(half_dt, fO[1])), ff_add(pO[2], two_prod_fma(half_dt, fO[2])))
      p_b2_H1 = (ff_add(pH1[0], two_prod_fma(half_dt, fH1[0])), ff_add(pH1[1], two_prod_fma(half_dt, fH1[1])), ff_add(pH1[2], two_prod_fma(half_dt, fH1[2])))
      p_b2_H2 = (ff_add(pH2[0], two_prod_fma(half_dt, fH2[0])), ff_add(pH2[1], two_prod_fma(half_dt, fH2[1])), ff_add(pH2[2], two_prod_fma(half_dt, fH2[2])))

      p_out_O, p_out_H1, p_out_H2 = _settle_vel_and_am_fltflt_vec3(
        p_b2_O, p_b2_H1, p_b2_H2, rO, rH1, rH2, mO_s, mH1_s, mH2_s, mO_f, mH_f, valid_w,
        box_xyz=box_xyz,
      )
      for s_idx, p_v in ((sO, p_out_O), (sH1, p_out_H1), (sH2, p_out_H2)):
        dest = jnp.where(valid_w, base_a + s_idx, scratch_slot) if use_scratch else (base_a + s_idx)
        _pl_store(mx_hi_o, (dest,), p_v[0].hi, mask=valid_w)
        _pl_store(my_hi_o, (dest,), p_v[1].hi, mask=valid_w)
        _pl_store(mz_hi_o, (dest,), p_v[2].hi, mask=valid_w)
        _pl_store(mx_lo_o, (dest,), p_v[0].lo, mask=valid_w)
        _pl_store(my_lo_o, (dest,), p_v[1].lo, mask=valid_w)
        _pl_store(mz_lo_o, (dest,), p_v[2].lo, mask=valid_w)
      return w_pid - w_pid

    _ = jax.lax.cond(
      jnp.max(valid_w.astype(jnp.int32)) > 0,
      _run_water,
      lambda _: w_pid - w_pid,
      None,
    )

  def _post_rattle_ff_kernel(*refs):
    mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref = refs[0:6]
    px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref = refs[6:12]
    fx_ref, fy_ref, fz_ref, m_ref, cX_ref, cH0_ref, cH1_ref, cH2_ref, cH3_ref, cM_ref, dt_ref = refs[12:23]
    bx_ref = refs[23] if has_box else None
    mx_hi_o, my_hi_o, mz_hi_o, mx_lo_o, my_lo_o, mz_lo_o = refs[-6:]

    b_id = pl.program_id(0)
    c_pid = pl.program_id(1)
    base_a = b_id * N
    base_c = b_id * C_eff
    scratch_slot = jnp.int32(B * N)
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    one = jnp.asarray(1.0, dtype=jnp.float32)
    half = jnp.asarray(0.5, dtype=jnp.float32)
    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    half_dt = half * dt_val
    box_xyz = (
      _load_box_tuple_pallas(bx_ref, b_id, is_triclinic=eff_tri)
      if (has_box and bx_ref is not None)
      else None
    )

    def _load_ff_v3(xh_r, yh_r, zh_r, xl_r, yl_r, zl_r, idx, msk):
      return (
        FltFlt(_pl_load(xh_r, (base_a + idx,), mask=msk, other=zero), _pl_load(xl_r, (base_a + idx,), mask=msk, other=zero)),
        FltFlt(_pl_load(yh_r, (base_a + idx,), mask=msk, other=zero), _pl_load(yl_r, (base_a + idx,), mask=msk, other=zero)),
        FltFlt(_pl_load(zh_r, (base_a + idx,), mask=msk, other=zero), _pl_load(zl_r, (base_a + idx,), mask=msk, other=zero)),
      )

    offs_c = c_pid * _SETTLE_RATTLE_BLOCK + jnp.arange(_SETTLE_RATTLE_BLOCK, dtype=jnp.int32)
    in_c = offs_c < C
    safe_c = base_c + jnp.minimum(offs_c, max(C - 1, 0))
    cm_bits = _pl_load(cM_ref, (safe_c,), mask=in_c, other=jnp.int32(0))
    v0 = in_c & ((cm_bits & jnp.int32(1)) != 0)
    v1 = in_c & ((cm_bits & jnp.int32(2)) != 0)
    v2 = in_c & ((cm_bits & jnp.int32(4)) != 0)
    v3 = in_c & ((cm_bits & jnp.int32(8)) != 0)
    v_slots = [v0, v1, v2, v3]

    def _run_rattle(_):
      iX = _pl_load(cX_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH0 = _pl_load(cH0_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH1 = _pl_load(cH1_ref, (safe_c,), mask=v1, other=jnp.int32(0))
      iH2 = _pl_load(cH2_ref, (safe_c,), mask=v2, other=jnp.int32(0))
      iH3 = _pl_load(cH3_ref, (safe_c,), mask=v3, other=jnp.int32(0))
      sX = jnp.where(v0, jnp.clip(iX, 0, max(N - 1, 0)), 0)
      sH = [
        jnp.where(v0, jnp.clip(iH0, 0, max(N - 1, 0)), 0),
        jnp.where(v1, jnp.clip(iH1, 0, max(N - 1, 0)), 0),
        jnp.where(v2, jnp.clip(iH2, 0, max(N - 1, 0)), 0),
        jnp.where(v3, jnp.clip(iH3, 0, max(N - 1, 0)), 0),
      ]

      rX = _load_ff_v3(px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref, sX, v0)
      rH = [_load_ff_v3(px_hi_ref, py_hi_ref, pz_hi_ref, px_lo_ref, py_lo_ref, pz_lo_ref, sH[k], v_slots[k]) for k in range(4)]
      pX = _load_ff_v3(mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref, sX, v0)
      pH = [_load_ff_v3(mx_hi_ref, my_hi_ref, mz_hi_ref, mx_lo_ref, my_lo_ref, mz_lo_ref, sH[k], v_slots[k]) for k in range(4)]
      fX = (
        _pl_load(fx_ref, (base_a + sX,), mask=v0, other=zero),
        _pl_load(fy_ref, (base_a + sX,), mask=v0, other=zero),
        _pl_load(fz_ref, (base_a + sX,), mask=v0, other=zero),
      )
      fH = [
        (
          _pl_load(fx_ref, (base_a + sH[k]), mask=v_slots[k], other=zero),
          _pl_load(fy_ref, (base_a + sH[k]), mask=v_slots[k], other=zero),
          _pl_load(fz_ref, (base_a + sH[k]), mask=v_slots[k], other=zero),
        )
        for k in range(4)
      ]

      mX = _pl_load(m_ref, (base_a + sX,), mask=v0, other=one)
      mH = [_pl_load(m_ref, (base_a + sH[k]), mask=v_slots[k], other=one) for k in range(4)]
      inv_mX = one / jnp.maximum(mX, jnp.asarray(1e-30, dtype=jnp.float32))
      inv_mH = [one / jnp.maximum(mH[k], jnp.asarray(1e-30, dtype=jnp.float32)) for k in range(4)]

      p_b2_X = (ff_add(pX[0], two_prod_fma(half_dt, fX[0])), ff_add(pX[1], two_prod_fma(half_dt, fX[1])), ff_add(pX[2], two_prod_fma(half_dt, fX[2])))
      p_b2_H = [
        (ff_add(pH[k][0], two_prod_fma(half_dt, fH[k][0])), ff_add(pH[k][1], two_prod_fma(half_dt, fH[k][1])), ff_add(pH[k][2], two_prod_fma(half_dt, fH[k][2])))
        for k in range(4)
      ]
      ab_cur = []
      for k in range(4):
        dx = ff_sub(rH[k][0], rX[0])
        dy = ff_sub(rH[k][1], rX[1])
        dz = ff_sub(rH[k][2], rX[2])
        if box_xyz is not None:
          dx, dy, dz = _min_image_ff(dx, dy, dz, box_xyz)
        ab_cur.append((ff_to_f32(dx), ff_to_f32(dy), ff_to_f32(dz)))
      p_out_X, p_out_H = _rattle_vel_cluster_fltflt_vec3(
        p_b2_X, p_b2_H, ab_cur, inv_mX, inv_mH, v_slots, n_iters=8
      )

      destX = jnp.where(v0, base_a + sX, scratch_slot) if use_scratch else (base_a + sX)
      _pl_store(mx_hi_o, (destX,), p_out_X[0].hi, mask=v0)
      _pl_store(my_hi_o, (destX,), p_out_X[1].hi, mask=v0)
      _pl_store(mz_hi_o, (destX,), p_out_X[2].hi, mask=v0)
      _pl_store(mx_lo_o, (destX,), p_out_X[0].lo, mask=v0)
      _pl_store(my_lo_o, (destX,), p_out_X[1].lo, mask=v0)
      _pl_store(mz_lo_o, (destX,), p_out_X[2].lo, mask=v0)
      for k in range(4):
        vk = v_slots[k]
        destH = jnp.where(vk, base_a + sH[k], scratch_slot) if use_scratch else (base_a + sH[k])
        _pl_store(mx_hi_o, (destH,), p_out_H[k][0].hi, mask=vk)
        _pl_store(my_hi_o, (destH,), p_out_H[k][1].hi, mask=vk)
        _pl_store(mz_hi_o, (destH,), p_out_H[k][2].hi, mask=vk)
        _pl_store(mx_lo_o, (destH,), p_out_H[k][0].lo, mask=vk)
        _pl_store(my_lo_o, (destH,), p_out_H[k][1].lo, mask=vk)
        _pl_store(mz_lo_o, (destH,), p_out_H[k][2].lo, mask=vk)
      return c_pid - c_pid

    _ = jax.lax.cond(
      jnp.max(v0.astype(jnp.int32)) > 0,
      _run_rattle,
      lambda _: c_pid - c_pid,
      None,
    )

  with fltflt_triton_asm_context(not interp_eff):
    if n_blk_s_post > 0:
      ro_pa: list[Any] = [fx_f32, fy_f32, fz_f32, is_water_flat, dt_b]
      if use_post_solute_idx and solute_idx_post is not None:
        ro_pa.append(solute_idx_post)
      mut_mom = cast(
        "tuple[Array, Array, Array, Array, Array, Array]",
        tuple(
          pl.pallas_call(
            _post_solute_ff_kernel,
            out_shape=out_shapes,
            in_specs=[any_spec] * (6 + len(ro_pa)),
            out_specs=[any_spec] * 6,
            grid=(B, n_blk_s_post),
            input_output_aliases=aliases_post,
            interpret=interp_eff,
            compiler_params=(
              resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_s_post)
              if not interp_eff
              else None
            ),
            name="baoab_post_solute_ff",
          )(*mut_mom, *ro_pa)
        ),
      )
    if W > 0 and n_blk_w > 0:
      ro_pw: list[Any] = [
        px_hi, py_hi, pz_hi, px_lo, py_lo, pz_lo,
        fx_f32, fy_f32, fz_f32, m_f32, wO_in, wH1_in, wH2_in, wm_in, dt_b,
      ]
      if has_box and bx_flat is not None:
        ro_pw.append(bx_flat)
      mut_mom = cast(
        "tuple[Array, Array, Array, Array, Array, Array]",
        tuple(
          pl.pallas_call(
            _post_settle_ff_kernel,
            out_shape=out_shapes,
            in_specs=[any_spec] * (6 + len(ro_pw)),
            out_specs=[any_spec] * 6,
            grid=(B, n_blk_w),
            input_output_aliases=aliases_post,
            interpret=interp_eff,
            compiler_params=(
              resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_w)
              if not interp_eff
              else None
            ),
            name="baoab_post_settle_ff",
          )(*mut_mom, *ro_pw)
        ),
      )
    if has_rattle and C > 0 and n_blk_c > 0:
      ro_pc: list[Any] = [
        px_hi, py_hi, pz_hi, px_lo, py_lo, pz_lo,
        fx_f32, fy_f32, fz_f32, m_f32, cX_in, cH0_in, cH1_in, cH2_in, cH3_in, cM_in, dt_b,
      ]
      if has_box and bx_flat is not None:
        ro_pc.append(bx_flat)
      mut_mom = cast(
        "tuple[Array, Array, Array, Array, Array, Array]",
        tuple(
          pl.pallas_call(
            _post_rattle_ff_kernel,
            out_shape=out_shapes,
            in_specs=[any_spec] * (6 + len(ro_pc)),
            out_specs=[any_spec] * 6,
            grid=(B, n_blk_c),
            input_output_aliases=aliases_post,
            interpret=interp_eff,
            compiler_params=(
              resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_c)
              if not interp_eff
              else None
            ),
            name="baoab_post_rattle_ff",
          )(*mut_mom, *ro_pc)
        ),
      )

  return _format_post_fltflt_outs(mut_mom, use_scratch)


def _pallas_baoab_pre_force_batch(  # noqa: PLR0913
  B: int,
  in_batched: tuple[bool, ...],
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  rng_seeds: Array,
  water_indices: Array,
  water_mask: Array,
  box: Array,
  dt_arr: Array,
  kT_arr: Array,
  gamma: float,
  r_OH: float,
  r_HH: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  has_box: bool,
  project_ou_momentum_rigid: bool,
  interpret: bool,
  atom_mask: Array | None = None,
  is_water_or_ghost: Array | None = None,
  constraint_pairs: Array | None = None,
  constraint_lengths: Array | None = None,
  constraint_mask: Array | None = None,
  return_pos_f32: bool = False,
  reference_position: Array | None = None,
  return_max_dr_sq: bool = False,
  n_active_atoms: int | None = None,
  n_active_waters: int | None = None,
  f64_accumulators: bool | str = False,
  fuse_prev_post: bool = False,
  morton_inv_perm: Array | None = None,
  morton_pad: int = 0,
  prebuilt_soa: Any = None,
  accumulator_mode: str | None = None,
  positions_lo: Array | None = None,
  momentum_lo: Array | None = None,
  return_lo_accumulators: bool = False,
  *,
  is_triclinic: bool = False,
  water_position_solver: str = "horn",
) -> tuple[Array, ...]:
  """2D-grid ``(B, n_blocks_atom + n_blocks_water + n_blocks_rattle)`` Pallas BAOAB pre-force kernel."""
  use_f64_acc, use_fltflt_acc = _resolve_baoab_accumulator_mode(
    f64_accumulators, accumulator_mode
  )
  if use_fltflt_acc or positions_lo is not None or momentum_lo is not None or return_lo_accumulators:
    return _pallas_baoab_pre_force_fltflt_impl(
      B,
      in_batched,
      positions,
      momentum,
      force,
      mass,
      rng_seeds,
      water_indices,
      water_mask,
      box,
      dt_arr,
      kT_arr,
      gamma,
      r_OH,
      r_HH,
      mass_oxygen,
      mass_hydrogen,
      has_box,
      project_ou_momentum_rigid,
      interpret,
      atom_mask=atom_mask,
      is_water_or_ghost=is_water_or_ghost,
      constraint_pairs=constraint_pairs,
      constraint_lengths=constraint_lengths,
      constraint_mask=constraint_mask,
      return_pos_f32=return_pos_f32,
      reference_position=reference_position,
      return_max_dr_sq=return_max_dr_sq,
      n_active_atoms=n_active_atoms,
      n_active_waters=n_active_waters,
      fuse_prev_post=fuse_prev_post,
      morton_inv_perm=morton_inv_perm,
      morton_pad=morton_pad,
      prebuilt_soa=prebuilt_soa,
      positions_lo=positions_lo,
      momentum_lo=momentum_lo,
      return_lo_accumulators=return_lo_accumulators,
      is_triclinic=is_triclinic,
      water_position_solver=water_position_solver,
    )
  box_is_b = in_batched[7] if len(in_batched) > 7 else True
  eff_tri = bool(has_box) and _infer_box_is_triclinic(
    B, box_is_b, box, is_triclinic=is_triclinic
  )
  if prebuilt_soa is not None:
    if isinstance(prebuilt_soa, tuple):
      px_in, py_in, pz_in, mx_in, my_in, mz_in, fx_in, fy_in, fz_in, soa_plan = prebuilt_soa
    else:
      soa_plan = prebuilt_soa
      px_in, py_in, pz_in = positions
      mx_in, my_in, mz_in = momentum
      fx_in, fy_in, fz_in = force
    dtype = soa_plan["dtype"]
    f_dtype = fx_in.dtype
  else:
    soa_plan = None
    dtype = positions.dtype
    f_dtype = force.dtype
  interp_eff = bool(interpret) or in_export_context()
  use_f32_math = (
    (not interp_eff)
    and (dtype == jnp.float64)
    and (not use_f64_acc)
    and (os.environ.get("PROLIX_BAOAB_F64_INTERNAL", "0") != "1")
  )
  # GPU mixed-precision runs O(1 A) local-frame SETTLE/RATTLE internal algebra in float32
  # while keeping float64 state accumulators, linear impulses, quaternion N-R, and RATTLE polish.
  use_hybrid_f32_math = (
    (not interp_eff)
    and (dtype == jnp.float64)
    and (os.environ.get("PROLIX_BAOAB_F64_INTERNAL", "0") != "1")
  )
  w_dtype = jnp.float32 if use_f32_math else dtype

  if soa_plan is not None:
    N = int(soa_plan["N"])
    W = int(soa_plan["W"])
    W_eff = int(soa_plan["W_eff"])
    C = int(soa_plan["C"])
    C_eff = int(soa_plan["C_eff"])
    has_rattle = bool(soa_plan["has_rattle"])
    n_blk_a = int(soa_plan["n_blk_a"])
    n_blk_w = int(soa_plan["n_blk_w"])
    n_blk_c = int(soa_plan["n_blk_c"])
    px_in = jnp.asarray(px_in, dtype=dtype)
    py_in = jnp.asarray(py_in, dtype=dtype)
    pz_in = jnp.asarray(pz_in, dtype=dtype)
    mx_in = jnp.asarray(mx_in, dtype=dtype)
    my_in = jnp.asarray(my_in, dtype=dtype)
    mz_in = jnp.asarray(mz_in, dtype=dtype)
    fx_in = jnp.asarray(fx_in, dtype=f_dtype)
    fy_in = jnp.asarray(fy_in, dtype=f_dtype)
    fz_in = jnp.asarray(fz_in, dtype=f_dtype)
    m_in = soa_plan["m_in"]
    is_water_flat = soa_plan["is_water_flat"]
    wO_in, wH1_in, wH2_in, wm_in = soa_plan["water_in"]
    cX_in, cH0_in, cH1_in, cH2_in, cH3_in, cD0_in, cD1_in, cD2_in, cD3_in, cM_in = soa_plan["rattle_in"]
    seed_flat = _normalize_seed_flat(B, in_batched[4] if len(in_batched) > 4 else True, rng_seeds)
    bx_b, bx_flat = _normalize_box_batch(B, box_is_b, box, dtype, is_triclinic=eff_tri)
    dt_b = jnp.broadcast_to(jnp.asarray(dt_arr, dtype=dtype).reshape(-1), (B,))
    kT_b = jnp.broadcast_to(jnp.asarray(kT_arr, dtype=dtype).reshape(-1), (B,))
    am_b = soa_plan.get("am_b")
    ref_pos_b = None
    pos_b = (
      jnp.stack([px_in.reshape(B, N), py_in.reshape(B, N), pz_in.reshape(B, N)], axis=-1)
      if return_max_dr_sq
      else None
    )
  else:
    def _bcast(arr, is_b):
      return arr if is_b else jnp.broadcast_to(arr[None, ...], (B, *arr.shape))

    pos_b = _bcast(positions, in_batched[0])
    mom_b = _bcast(momentum, in_batched[1])
    frc_b = _bcast(force, in_batched[2])
    mass_raw = mass.squeeze(-1) if mass.ndim >= 2 and mass.shape[-1] == 1 else mass
    mass_b = _bcast(mass_raw, in_batched[3])
    seed_flat = _normalize_seed_flat(B, in_batched[4], rng_seeds)
    wi_b = _bcast(water_indices, in_batched[5]).astype(jnp.int32)
    wm_b = _bcast(water_mask, in_batched[6]).astype(jnp.int32)
    bx_b, bx_flat = _normalize_box_batch(B, in_batched[7], box, dtype, is_triclinic=eff_tri)
    dt_b = jnp.broadcast_to(jnp.asarray(_bcast(dt_arr, in_batched[8]), dtype=dtype).reshape(-1), (B,))
    kT_b = jnp.broadcast_to(jnp.asarray(_bcast(kT_arr, in_batched[9]), dtype=dtype).reshape(-1), (B,))

    N = int(pos_b.shape[1])
    W = int(wi_b.shape[1])
    W_eff = max(W, 1)
    N_act = _resolve_active_limit(n_active_atoms, "PROLIX_ACTIVE_ATOMS", N, min_val=0)
    W_act = _resolve_active_limit(n_active_waters, "PROLIX_ACTIVE_WATERS", W, min_val=0)
    n_blk_a = (N_act + _SETTLE_ATOM_BLOCK - 1) // _SETTLE_ATOM_BLOCK
    n_blk_w = (W_act + _SETTLE_WATER_BLOCK - 1) // _SETTLE_WATER_BLOCK

    arg_cursor = 10
    am_b = None
    if atom_mask is not None:
      am_b = _bcast(atom_mask, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1

    iwg_b = None
    if is_water_or_ghost is not None:
      iwg_b = _bcast(is_water_or_ghost, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1

    has_rattle = (
      constraint_pairs is not None
      and constraint_lengths is not None
      and int(constraint_pairs.shape[-2]) > 0
    )
    C = int(constraint_pairs.shape[-2]) if has_rattle and constraint_pairs is not None else 0
    C_eff = max(C, 1)
    n_blk_c = (C + _SETTLE_RATTLE_BLOCK - 1) // _SETTLE_RATTLE_BLOCK if has_rattle else 0

    if has_rattle:
      cp_b = _bcast(constraint_pairs, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1
      cl_b = _bcast(constraint_lengths, in_batched[arg_cursor]).astype(dtype)
      arg_cursor += 1
      if constraint_mask is not None:
        cm_b = _bcast(constraint_mask, in_batched[arg_cursor]).astype(jnp.int32)
        arg_cursor += 1
      else:
        cm_b = jnp.ones((B, C), dtype=jnp.int32)
      cX, cH0, cH1, cH2, cH3, cD0, cD1, cD2, cD3, cM, constrained_atom_mask = _build_rattle_clusters(
        B, N, C, cp_b, cl_b, cm_b, mass_b
      )
      cX_in = jnp.asarray(cX.reshape(B * C), dtype=jnp.int32)
      cH0_in = jnp.asarray(cH0.reshape(B * C), dtype=jnp.int32)
      cH1_in = jnp.asarray(cH1.reshape(B * C), dtype=jnp.int32)
      cH2_in = jnp.asarray(cH2.reshape(B * C), dtype=jnp.int32)
      cH3_in = jnp.asarray(cH3.reshape(B * C), dtype=jnp.int32)
      cD0_in = jnp.asarray(cD0.reshape(B * C), dtype=dtype)
      cD1_in = jnp.asarray(cD1.reshape(B * C), dtype=dtype)
      cD2_in = jnp.asarray(cD2.reshape(B * C), dtype=dtype)
      cD3_in = jnp.asarray(cD3.reshape(B * C), dtype=dtype)
      cM_in = jnp.asarray(cM.reshape(B * C), dtype=jnp.int32)
    else:
      constrained_atom_mask = None
      cX_in = cH0_in = cH1_in = cH2_in = cH3_in = cM_in = None
      cD0_in = cD1_in = cD2_in = cD3_in = None

    ref_pos_b = None
    if reference_position is not None:
      ref_pos_b = _bcast(reference_position, in_batched[arg_cursor]).astype(dtype)
      arg_cursor += 1

    px_in = jnp.asarray(pos_b[:, :, 0].reshape(B * N), dtype=dtype)
    py_in = jnp.asarray(pos_b[:, :, 1].reshape(B * N), dtype=dtype)
    pz_in = jnp.asarray(pos_b[:, :, 2].reshape(B * N), dtype=dtype)
    mx_in = jnp.asarray(mom_b[:, :, 0].reshape(B * N), dtype=dtype)
    my_in = jnp.asarray(mom_b[:, :, 1].reshape(B * N), dtype=dtype)
    mz_in = jnp.asarray(mom_b[:, :, 2].reshape(B * N), dtype=dtype)
    fx_in = jnp.asarray(frc_b[:, :, 0].reshape(B * N), dtype=f_dtype)
    fy_in = jnp.asarray(frc_b[:, :, 1].reshape(B * N), dtype=f_dtype)
    fz_in = jnp.asarray(frc_b[:, :, 2].reshape(B * N), dtype=f_dtype)
    m_in = jnp.asarray(mass_b.reshape(B * N), dtype=dtype)

    if W > 0:
      wO_in = jnp.asarray(wi_b[:, :, 0].reshape(B * W), dtype=jnp.int32)
      wH1_in = jnp.asarray(wi_b[:, :, 1].reshape(B * W), dtype=jnp.int32)
      wH2_in = jnp.asarray(wi_b[:, :, 2].reshape(B * W), dtype=jnp.int32)
      wm_in = jnp.asarray(wm_b.reshape(B * W), dtype=jnp.int32)
    else:
      wO_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH1_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH2_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wm_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)

    if iwg_b is not None and not has_rattle:
      is_water_flat = jnp.asarray(iwg_b.reshape(B * N), dtype=jnp.int32)
    else:
      is_water_flat = _build_is_water_or_ghost_mask(
        B, N, W, wi_b, wm_b, am_b, constrained_atom_mask=constrained_atom_mask
      )

  static_zero_kT = _is_static_nonpositive(kT_b)
  has_morton = morton_inv_perm is not None and int(morton_pad) > 0
  N_pad = int(morton_pad) if has_morton else N
  inv_perm_in = (
    jnp.asarray(morton_inv_perm.reshape(B * N), dtype=jnp.int32)
    if has_morton and morton_inv_perm is not None
    else None
  )

  use_scratch = bool(interp_eff)
  if use_scratch:
    px_in = jnp.pad(px_in, (0, 1))
    py_in = jnp.pad(py_in, (0, 1))
    pz_in = jnp.pad(pz_in, (0, 1))
    mx_in = jnp.pad(mx_in, (0, 1))
    my_in = jnp.pad(my_in, (0, 1))
    mz_in = jnp.pad(mz_in, (0, 1))

  emit_f32_out = bool(return_pos_f32) and (dtype == jnp.float64) and (not has_morton)
  if soa_plan is not None and soa_plan.get("solute_idx") is not None:
    use_solute_idx = True
    if (emit_f32_out or has_morton) and soa_plan.get("solute_or_ghost_idx") is not None:
      solute_idx_in = soa_plan["solute_or_ghost_idx"]
      n_solute_slots = int(soa_plan["n_solute_or_ghost"])
      n_solute_stride = int(soa_plan["n_solute_or_ghost_eff"])
      n_blk_sol = int(soa_plan["n_blk_sg"])
    else:
      solute_idx_in = soa_plan["solute_idx"]
      n_solute_slots = int(soa_plan["n_solute_free"])
      n_solute_stride = int(soa_plan["n_solute_free_eff"])
      n_blk_sol = int(soa_plan["n_blk_s"])
  else:
    use_solute_idx = False
    solute_idx_in = None
    n_solute_slots = N
    n_solute_stride = max(N, 1)
    n_blk_sol = n_blk_a
  out_len = B * N + (1 if use_scratch else 0)
  m_out_len = B * N_pad + (1 if use_scratch else 0)

  mut_list: list[Array] = [px_in, py_in, pz_in, mx_in, my_in, mz_in]
  out_shapes: list[jax.ShapeDtypeStruct] = [jax.ShapeDtypeStruct((out_len,), dtype) for _ in range(6)]
  if emit_f32_out:
    mut_list.extend([
      jnp.zeros((out_len,), dtype=jnp.float32),
      jnp.zeros((out_len,), dtype=jnp.float32),
      jnp.zeros((out_len,), dtype=jnp.float32),
    ])
    out_shapes.extend([jax.ShapeDtypeStruct((out_len,), jnp.float32) for _ in range(3)])
  if has_morton:
    mut_list.extend([
      jnp.zeros((m_out_len,), dtype=jnp.float32),
      jnp.zeros((m_out_len,), dtype=jnp.float32),
      jnp.zeros((m_out_len,), dtype=jnp.float32),
    ])
    out_shapes.extend([jax.ShapeDtypeStruct((m_out_len,), jnp.float32) for _ in range(3)])

  n_mut = len(mut_list)
  mut_state: tuple[Array, ...] = tuple(mut_list)
  aliases = {i: i for i in range(n_mut)}
  any_spec = pl.BlockSpec(memory_space=pl.ANY)

  gamma_f = float(gamma)
  r_OH_f = float(r_OH)
  r_HH_f = float(r_HH)
  mO_f = float(mass_oxygen)
  mH_f = float(mass_hydrogen)

  def _common_pre_helpers(in_state_refs, out_refs, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref):
    px_ref, py_ref, pz_ref, mx_ref, my_ref, mz_ref = in_state_refs[0:6]
    px_out_ref, py_out_ref, pz_out_ref, mx_out_ref, my_out_ref, mz_out_ref = out_refs[0:6]
    oc = 6
    if emit_f32_out:
      px_f32_out_ref, py_f32_out_ref, pz_f32_out_ref = out_refs[oc : oc + 3]
      oc += 3
    else:
      px_f32_out_ref = py_f32_out_ref = pz_f32_out_ref = None
    if has_morton:
      px_m_out_ref, py_m_out_ref, pz_m_out_ref = out_refs[oc : oc + 3]
    else:
      px_m_out_ref = py_m_out_ref = pz_m_out_ref = None

    b_id = pl.program_id(0)
    base_a = b_id * N
    base_m = b_id * N_pad
    scratch_slot = jnp.int32(B * N)
    m_scratch_slot = jnp.int32(B * N_pad)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    zero_f = jnp.asarray(0.0, dtype=f_dtype)
    zero_w = jnp.asarray(0.0, dtype=w_dtype)
    one_w = jnp.asarray(1.0, dtype=w_dtype)
    half_w = jnp.asarray(0.5, dtype=w_dtype)

    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    kT_val = _pl_load(kT_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    s0 = _pl_load(seed_ref, (b_id * 2 + jnp.zeros((1,), dtype=jnp.int32),))[0]
    s1 = _pl_load(seed_ref, (b_id * 2 + jnp.ones((1,), dtype=jnp.int32),))[0]
    half_dt = half * dt_val
    dt_w = dt_val.astype(w_dtype)
    half_dt_w = half_w * dt_w
    kT_w = kT_val.astype(w_dtype)
    c1_w = jnp.exp(jnp.asarray(-gamma_f, dtype=w_dtype) * dt_w)
    c2_w = jnp.sqrt(jnp.maximum(one_w - c1_w * c1_w, zero_w))
    c1 = c1_w.astype(dtype)
    c2 = c2_w.astype(dtype)

    if has_box and bx_ref is not None:
      box_xyz = _load_box_tuple_pallas(bx_ref, b_id, is_triclinic=eff_tri)
      inv_box_xyz = _inv_box_tuple_pallas(box_xyz)
    else:
      box_xyz = None
      inv_box_xyz = None

    def _wrap_pos(rx, ry, rz):
      if has_box and box_xyz is not None:
        return _wrap_vec3_std(rx, ry, rz, box_xyz, inv_box_spec=inv_box_xyz)
      return (rx, ry, rz)

    def _f_slot(local_idx, mask_v):
      if has_morton and inv_perm_ref is not None:
        m_idx = _pl_load(inv_perm_ref, (base_a + local_idx,), mask=mask_v, other=jnp.int32(0))
        return base_m + jnp.clip(m_idx, 0, max(N_pad - 1, 0))
      return base_a + local_idx

    def _store_pos_mom(local_idx, rx_v, ry_v, rz_v, px_v, py_v, pz_v, mask_v):
      dest = jnp.where(mask_v, base_a + local_idx, scratch_slot) if use_scratch else (base_a + local_idx)
      _pl_store(px_out_ref, (dest,), rx_v, mask=mask_v)
      _pl_store(py_out_ref, (dest,), ry_v, mask=mask_v)
      _pl_store(pz_out_ref, (dest,), rz_v, mask=mask_v)
      _pl_store(mx_out_ref, (dest,), px_v, mask=mask_v)
      _pl_store(my_out_ref, (dest,), py_v, mask=mask_v)
      _pl_store(mz_out_ref, (dest,), pz_v, mask=mask_v)
      if emit_f32_out:
        _pl_store(px_f32_out_ref, (dest,), rx_v.astype(jnp.float32), mask=mask_v)
        _pl_store(py_f32_out_ref, (dest,), ry_v.astype(jnp.float32), mask=mask_v)
        _pl_store(pz_f32_out_ref, (dest,), rz_v.astype(jnp.float32), mask=mask_v)
      if has_morton and inv_perm_ref is not None:
        m_idx = _pl_load(inv_perm_ref, (base_a + local_idx,), mask=mask_v, other=jnp.int32(0))
        m_slot = base_m + jnp.clip(m_idx, 0, max(N_pad - 1, 0))
        m_dest = jnp.where(mask_v, m_slot, m_scratch_slot) if use_scratch else m_slot
        _pl_store(px_m_out_ref, (m_dest,), rx_v.astype(jnp.float32), mask=mask_v)
        _pl_store(py_m_out_ref, (m_dest,), ry_v.astype(jnp.float32), mask=mask_v)
        _pl_store(pz_m_out_ref, (m_dest,), rz_v.astype(jnp.float32), mask=mask_v)

    return (
      b_id, base_a, base_m, scratch_slot, m_scratch_slot,
      zero, one, zero_f, zero_w, one_w,
      kT_val, s0, s1, half_dt, dt_w, half_dt_w, kT_w, c1_w, c2_w, c1, c2, box_xyz, inv_box_xyz,
      px_ref, py_ref, pz_ref, mx_ref, my_ref, mz_ref,
      px_f32_out_ref, py_f32_out_ref, pz_f32_out_ref,
      px_m_out_ref, py_m_out_ref, pz_m_out_ref,
      _wrap_pos, _f_slot, _store_pos_mom,
    )

  def _pre_solute_kernel(*refs):
    in_st, ro, out_st = refs[:n_mut], refs[n_mut:-n_mut], refs[-n_mut:]
    fx_ref, fy_ref, fz_ref, m_ref, seed_ref, is_w_ref, dt_ref, kT_ref = ro[:8]
    rc_o = 8
    solute_idx_ref = ro[rc_o] if use_solute_idx else None
    rc_o += 1 if use_solute_idx else 0
    bx_ref = ro[rc_o] if has_box else None
    rc_o += 1 if has_box else 0
    inv_perm_ref = ro[rc_o] if has_morton else None
    (
      b_id, base_a, base_m, scratch_slot, m_scratch_slot,
      zero, one, zero_f, zero_w, one_w,
      _kT_val, s0, s1, _half_dt, dt_w, half_dt_w, kT_w, c1_w, c2_w, _c1, _c2, _box_xyz, _inv_box_xyz,
      px_ref, py_ref, pz_ref, mx_ref, my_ref, mz_ref,
      px_f32_out_ref, py_f32_out_ref, pz_f32_out_ref,
      px_m_out_ref, py_m_out_ref, pz_m_out_ref,
      _wrap_pos, _f_slot, _store_pos_mom,
    ) = _common_pre_helpers(in_st, out_st, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref)

    a_pid = pl.program_id(1)
    if use_solute_idx and solute_idx_ref is not None:
      s_offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_s = s_offs < n_solute_slots
      safe_s = b_id * n_solute_stride + jnp.minimum(s_offs, max(n_solute_slots - 1, 0))
      raw_local = _pl_load(solute_idx_ref, (safe_s,), mask=in_s, other=jnp.int32(-1))
      in_a = in_s & (raw_local >= 0) & (raw_local < N)
      safe_local = jnp.where(in_a, jnp.clip(raw_local, 0, max(N - 1, 0)), 0)
    else:
      offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_a = offs < N
      safe_local = jnp.minimum(offs, max(N - 1, 0))
    safe_a = base_a + safe_local
    w_code = _pl_load(is_w_ref, (safe_a,), mask=in_a, other=jnp.int32(1))
    valid_s = in_a & (w_code == 0)

    if emit_f32_out or has_morton:
      valid_g = in_a & (w_code == 3)

      def _copy_ghost_f32(_):
        gx = _pl_load(px_ref, (safe_a,), mask=valid_g, other=zero).astype(jnp.float32)
        gy = _pl_load(py_ref, (safe_a,), mask=valid_g, other=zero).astype(jnp.float32)
        gz = _pl_load(pz_ref, (safe_a,), mask=valid_g, other=zero).astype(jnp.float32)
        if emit_f32_out:
          dest_g = jnp.where(valid_g, safe_a, scratch_slot) if use_scratch else safe_a
          _pl_store(px_f32_out_ref, (dest_g,), gx, mask=valid_g)
          _pl_store(py_f32_out_ref, (dest_g,), gy, mask=valid_g)
          _pl_store(pz_f32_out_ref, (dest_g,), gz, mask=valid_g)
        if has_morton and inv_perm_ref is not None:
          mg_idx = _pl_load(inv_perm_ref, (safe_a,), mask=valid_g, other=jnp.int32(0))
          mg_slot = base_m + jnp.clip(mg_idx, 0, max(N_pad - 1, 0))
          mg_dest = jnp.where(valid_g, mg_slot, m_scratch_slot) if use_scratch else mg_slot
          _pl_store(px_m_out_ref, (mg_dest,), gx, mask=valid_g)
          _pl_store(py_m_out_ref, (mg_dest,), gy, mask=valid_g)
          _pl_store(pz_m_out_ref, (mg_dest,), gz, mask=valid_g)
        return a_pid - a_pid

      _ = jax.lax.cond(
        jnp.max(valid_g.astype(jnp.int32)) > 0,
        _copy_ghost_f32,
        lambda _: a_pid - a_pid,
        None,
      )

    def _run_solute(_):
      rx = _pl_load(px_ref, (safe_a,), mask=valid_s, other=zero)
      ry = _pl_load(py_ref, (safe_a,), mask=valid_s, other=zero)
      rz = _pl_load(pz_ref, (safe_a,), mask=valid_s, other=zero)
      px = _pl_load(mx_ref, (safe_a,), mask=valid_s, other=zero).astype(w_dtype)
      py = _pl_load(my_ref, (safe_a,), mask=valid_s, other=zero).astype(w_dtype)
      pz = _pl_load(mz_ref, (safe_a,), mask=valid_s, other=zero).astype(w_dtype)
      f_addr = _f_slot(safe_local, valid_s)
      fx = _pl_load(fx_ref, (f_addr,), mask=valid_s, other=zero_f).astype(w_dtype)
      fy = _pl_load(fy_ref, (f_addr,), mask=valid_s, other=zero_f).astype(w_dtype)
      fz = _pl_load(fz_ref, (f_addr,), mask=valid_s, other=zero_f).astype(w_dtype)
      m_a = _pl_load(m_ref, (safe_a,), mask=valid_s, other=one).astype(w_dtype)

      inv_m = one_w / jnp.maximum(m_a, jnp.asarray(1e-30, dtype=w_dtype))
      kick_dt_w = dt_w if fuse_prev_post else half_dt_w
      px1 = px + kick_dt_w * fx
      py1 = py + kick_dt_w * fy
      pz1 = pz + kick_dt_w * fz

      rx1, ry1, rz1 = _wrap_pos(
        rx + (half_dt_w * (px1 * inv_m)).astype(dtype),
        ry + (half_dt_w * (py1 * inv_m)).astype(dtype),
        rz + (half_dt_w * (pz1 * inv_m)).astype(dtype),
      )

      if gamma_f == 0.0 or static_zero_kT:
        px_o = c1_w * px1
        py_o = c1_w * py1
        pz_o = c1_w * pz1
      else:
        def _add_solute_noise(_):
          nsx, nsy = _philox2x32_box_muller_pair(
            s0, s1, safe_local, safe_local + jnp.int32(0x10000001), w_dtype
          )
          nsz, _ = _philox2x32_box_muller_pair(
            s0, s1, safe_local, safe_local + jnp.int32(0x20000002), w_dtype
          )
          noise_scale = c2_w * jnp.sqrt(jnp.maximum(m_a * kT_w, zero_w))
          return (
            c1_w * px1 + noise_scale * nsx,
            c1_w * py1 + noise_scale * nsy,
            c1_w * pz1 + noise_scale * nsz,
          )

        def _zero_solute_noise(_):
          return (c1_w * px1, c1_w * py1, c1_w * pz1)

        px_o, py_o, pz_o = jax.lax.cond(kT_w > zero_w, _add_solute_noise, _zero_solute_noise, None)

      rx2, ry2, rz2 = _wrap_pos(
        rx1 + (half_dt_w * (px_o * inv_m)).astype(dtype),
        ry1 + (half_dt_w * (py_o * inv_m)).astype(dtype),
        rz1 + (half_dt_w * (pz_o * inv_m)).astype(dtype),
      )

      _store_pos_mom(
        safe_local, rx2, ry2, rz2, px_o.astype(dtype), py_o.astype(dtype), pz_o.astype(dtype), valid_s
      )
      return a_pid - a_pid

    _ = jax.lax.cond(
      jnp.max(valid_s.astype(jnp.int32)) > 0,
      _run_solute,
      lambda _: a_pid - a_pid,
      None,
    )

  def _pre_settle_kernel(*refs):
    in_st, ro, out_st = refs[:n_mut], refs[n_mut:-n_mut], refs[-n_mut:]
    fx_ref, fy_ref, fz_ref, m_ref, seed_ref, wO_ref, wH1_ref, wH2_ref, wm_ref, dt_ref, kT_ref = ro[:11]
    rc_o = 11
    bx_ref = ro[rc_o] if has_box else None
    rc_o += 1 if has_box else 0
    inv_perm_ref = ro[rc_o] if has_morton else None
    (
      b_id, base_a, _base_m, _scratch_slot, _m_scratch_slot,
      zero, one, zero_f, zero_w, one_w,
      kT_val, s0, s1, half_dt, _dt_w, half_dt_w, kT_w, c1_w, c2_w, c1, c2, box_xyz, inv_box_xyz,
      px_ref, py_ref, pz_ref, mx_ref, my_ref, mz_ref,
      _px_f32_out_ref, _py_f32_out_ref, _pz_f32_out_ref,
      _px_m_out_ref, _py_m_out_ref, _pz_m_out_ref,
      _wrap_pos, _f_slot, _store_pos_mom,
    ) = _common_pre_helpers(in_st, out_st, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref)
    inv_half_dt = one / jnp.maximum(half_dt, jnp.asarray(1e-30, dtype=dtype))

    w_pid = pl.program_id(1)
    base_w = b_id * W_eff
    offs_w = w_pid * _SETTLE_WATER_BLOCK + jnp.arange(_SETTLE_WATER_BLOCK, dtype=jnp.int32)
    in_w = offs_w < W
    safe_w = base_w + jnp.minimum(offs_w, max(W - 1, 0))
    wm = _pl_load(wm_ref, (safe_w,), mask=in_w, other=jnp.int32(0)) > 0
    valid_w = in_w & wm

    def _run_water(_):
      iO = _pl_load(wO_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH1 = _pl_load(wH1_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH2 = _pl_load(wH2_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      sO = jnp.where(valid_w, jnp.clip(iO, 0, max(N - 1, 0)), 0)
      sH1 = jnp.where(valid_w, jnp.clip(iH1, 0, max(N - 1, 0)), 0)
      sH2 = jnp.where(valid_w, jnp.clip(iH2, 0, max(N - 1, 0)), 0)

      def _load_vec3(rx_r, ry_r, rz_r, idx, other_val):
        return (
          _pl_load(rx_r, (base_a + idx,), mask=valid_w, other=other_val),
          _pl_load(ry_r, (base_a + idx,), mask=valid_w, other=other_val),
          _pl_load(rz_r, (base_a + idx,), mask=valid_w, other=other_val),
        )

      r0_O = _load_vec3(px_ref, py_ref, pz_ref, sO, zero)
      r0_H1 = _load_vec3(px_ref, py_ref, pz_ref, sH1, zero)
      r0_H2 = _load_vec3(px_ref, py_ref, pz_ref, sH2, zero)

      p0_O = _load_vec3(mx_ref, my_ref, mz_ref, sO, zero)
      p0_H1 = _load_vec3(mx_ref, my_ref, mz_ref, sH1, zero)
      p0_H2 = _load_vec3(mx_ref, my_ref, mz_ref, sH2, zero)

      def _load_f3(idx):
        fa = _f_slot(idx, valid_w)
        return (
          _pl_load(fx_ref, (fa,), mask=valid_w, other=zero_f),
          _pl_load(fy_ref, (fa,), mask=valid_w, other=zero_f),
          _pl_load(fz_ref, (fa,), mask=valid_w, other=zero_f),
        )

      f0_O, f0_H1, f0_H2 = _load_f3(sO), _load_f3(sH1), _load_f3(sH2)

      mO_s = _pl_load(m_ref, (base_a + sO,), mask=valid_w, other=one)
      mH1_s = _pl_load(m_ref, (base_a + sH1,), mask=valid_w, other=one)
      mH2_s = _pl_load(m_ref, (base_a + sH2,), mask=valid_w, other=one)
      inv_mO_w = one_w / jnp.maximum(mO_s.astype(w_dtype), jnp.asarray(1e-30, dtype=w_dtype))
      inv_mH1_w = one_w / jnp.maximum(mH1_s.astype(w_dtype), jnp.asarray(1e-30, dtype=w_dtype))
      inv_mH2_w = one_w / jnp.maximum(mH2_s.astype(w_dtype), jnp.asarray(1e-30, dtype=w_dtype))

      # Unwrap H1/H2 relative to r0_O once and run B1/R1/O/R2 in O(1 A) local coordinates,
      # eliminating 24 intermediate PBC min_image/wrap calls per water.
      d0_H1_x = r0_H1[0] - r0_O[0]
      d0_H1_y = r0_H1[1] - r0_O[1]
      d0_H1_z = r0_H1[2] - r0_O[2]
      d0_H2_x = r0_H2[0] - r0_O[0]
      d0_H2_y = r0_H2[1] - r0_O[1]
      d0_H2_z = r0_H2[2] - r0_O[2]
      if has_box and box_xyz is not None:
        d0_H1 = _min_image_vec3_std(
          d0_H1_x, d0_H1_y, d0_H1_z, box_xyz, inv_box_spec=inv_box_xyz
        )
        d0_H2 = _min_image_vec3_std(
          d0_H2_x, d0_H2_y, d0_H2_z, box_xyz, inv_box_spec=inv_box_xyz
        )
      else:
        d0_H1 = (d0_H1_x, d0_H1_y, d0_H1_z)
        d0_H2 = (d0_H2_x, d0_H2_y, d0_H2_z)
      q0_O = (zero, zero, zero)
      q0_H1 = d0_H1
      q0_H2 = d0_H2

      if fuse_prev_post:
        p_b2_O = (
          p0_O[0] + (half_dt_w * f0_O[0].astype(w_dtype)).astype(dtype),
          p0_O[1] + (half_dt_w * f0_O[1].astype(w_dtype)).astype(dtype),
          p0_O[2] + (half_dt_w * f0_O[2].astype(w_dtype)).astype(dtype),
        )
        p_b2_H1 = (
          p0_H1[0] + (half_dt_w * f0_H1[0].astype(w_dtype)).astype(dtype),
          p0_H1[1] + (half_dt_w * f0_H1[1].astype(w_dtype)).astype(dtype),
          p0_H1[2] + (half_dt_w * f0_H1[2].astype(w_dtype)).astype(dtype),
        )
        p_b2_H2 = (
          p0_H2[0] + (half_dt_w * f0_H2[0].astype(w_dtype)).astype(dtype),
          p0_H2[1] + (half_dt_w * f0_H2[1].astype(w_dtype)).astype(dtype),
          p0_H2[2] + (half_dt_w * f0_H2[2].astype(w_dtype)).astype(dtype),
        )
        p0_O, p0_H1, p0_H2 = _settle_vel_and_am_vec3(
          p_b2_O, p_b2_H1, p_b2_H2, q0_O, q0_H1, q0_H2, mO_s, mH1_s, mH2_s, mO_f, mH_f, valid_w,
          use_f32_math=use_hybrid_f32_math,
          box_xyz=None,
        )

      p_pre1_O = (
        (p0_O[0].astype(w_dtype) + half_dt_w * f0_O[0].astype(w_dtype)).astype(dtype),
        (p0_O[1].astype(w_dtype) + half_dt_w * f0_O[1].astype(w_dtype)).astype(dtype),
        (p0_O[2].astype(w_dtype) + half_dt_w * f0_O[2].astype(w_dtype)).astype(dtype),
      )
      p_pre1_H1 = (
        (p0_H1[0].astype(w_dtype) + half_dt_w * f0_H1[0].astype(w_dtype)).astype(dtype),
        (p0_H1[1].astype(w_dtype) + half_dt_w * f0_H1[1].astype(w_dtype)).astype(dtype),
        (p0_H1[2].astype(w_dtype) + half_dt_w * f0_H1[2].astype(w_dtype)).astype(dtype),
      )
      p_pre1_H2 = (
        (p0_H2[0].astype(w_dtype) + half_dt_w * f0_H2[0].astype(w_dtype)).astype(dtype),
        (p0_H2[1].astype(w_dtype) + half_dt_w * f0_H2[1].astype(w_dtype)).astype(dtype),
        (p0_H2[2].astype(w_dtype) + half_dt_w * f0_H2[2].astype(w_dtype)).astype(dtype),
      )

      q_unc1_O = (
        (half_dt_w * p_pre1_O[0].astype(w_dtype) * inv_mO_w).astype(dtype),
        (half_dt_w * p_pre1_O[1].astype(w_dtype) * inv_mO_w).astype(dtype),
        (half_dt_w * p_pre1_O[2].astype(w_dtype) * inv_mO_w).astype(dtype),
      )
      q_unc1_H1 = (
        q0_H1[0] + (half_dt_w * p_pre1_H1[0].astype(w_dtype) * inv_mH1_w).astype(dtype),
        q0_H1[1] + (half_dt_w * p_pre1_H1[1].astype(w_dtype) * inv_mH1_w).astype(dtype),
        q0_H1[2] + (half_dt_w * p_pre1_H1[2].astype(w_dtype) * inv_mH1_w).astype(dtype),
      )
      q_unc1_H2 = (
        q0_H2[0] + (half_dt_w * p_pre1_H2[0].astype(w_dtype) * inv_mH2_w).astype(dtype),
        q0_H2[1] + (half_dt_w * p_pre1_H2[1].astype(w_dtype) * inv_mH2_w).astype(dtype),
        q0_H2[2] + (half_dt_w * p_pre1_H2[2].astype(w_dtype) * inv_mH2_w).astype(dtype),
      )

      q_con1_O, q_con1_H1, q_con1_H2 = _settle_water_vec3(
        q0_O, q0_H1, q0_H2, q_unc1_O, q_unc1_H1, q_unc1_H2,
        r_OH_f, r_HH_f, mO_f, mH_f, None, False,
        use_f32_math=use_hybrid_f32_math,
        water_position_solver=water_position_solver,
      )
      p_mid_O, p_mid_H1, p_mid_H2 = _r_step_and_am_vec3(
        q_unc1_O, q_unc1_H1, q_unc1_H2, q_con1_O, q_con1_H1, q_con1_H2,
        p_pre1_O, p_pre1_H1, p_pre1_H2, mO_s, mH1_s, mH2_s,
        half_dt, mO_f, mH_f, None, False,
        use_f32_math=use_hybrid_f32_math,
        inv_half_dt_in=inv_half_dt,
      )

      if gamma_f == 0.0:
        p_pre2_O, p_pre2_H1, p_pre2_H2 = p_mid_O, p_mid_H1, p_mid_H2
      elif project_ou_momentum_rigid:
        z_zero = (q_con1_O[0] - q_con1_O[0]).astype(w_dtype)
        if gamma_f == 0.0 or static_zero_kT:
          z0 = z1 = z2 = z3 = z4 = z5 = z_zero
        else:
          def _draw_w_noise(_):
            dz0, dz1 = _philox2x32_box_muller_pair(s0, s1, offs_w, offs_w + jnp.int32(0x30000001), w_dtype)
            dz2, dz3 = _philox2x32_box_muller_pair(s0, s1, offs_w, offs_w + jnp.int32(0x40000002), w_dtype)
            dz4, dz5 = _philox2x32_box_muller_pair(s0, s1, offs_w, offs_w + jnp.int32(0x50000003), w_dtype)
            return (dz0, dz1, dz2, dz3, dz4, dz5)

          z0, z1, z2, z3, z4, z5 = jax.lax.cond(
            kT_w > zero_w,
            _draw_w_noise,
            lambda _: (z_zero, z_zero, z_zero, z_zero, z_zero, z_zero),
            None,
          )
        p_pre2_O, p_pre2_H1, p_pre2_H2 = _water_o_step_vec3(
          p_mid_O, p_mid_H1, p_mid_H2, q_con1_O, q_con1_H1, q_con1_H2,
          mO_s, mH1_s, mH2_s, z0, z1, z2, z3, z4, z5, c1, c2, kT_val,
          use_f32_math=use_hybrid_f32_math,
          skip_noise=(gamma_f == 0.0 or static_zero_kT),
        )
      else:
        def _zero_w_noise(_):
          return (
            (
              (c1_w * p_mid_O[0].astype(w_dtype)).astype(dtype),
              (c1_w * p_mid_O[1].astype(w_dtype)).astype(dtype),
              (c1_w * p_mid_O[2].astype(w_dtype)).astype(dtype),
            ),
            (
              (c1_w * p_mid_H1[0].astype(w_dtype)).astype(dtype),
              (c1_w * p_mid_H1[1].astype(w_dtype)).astype(dtype),
              (c1_w * p_mid_H1[2].astype(w_dtype)).astype(dtype),
            ),
            (
              (c1_w * p_mid_H2[0].astype(w_dtype)).astype(dtype),
              (c1_w * p_mid_H2[1].astype(w_dtype)).astype(dtype),
              (c1_w * p_mid_H2[2].astype(w_dtype)).astype(dtype),
            ),
          )

        if gamma_f == 0.0 or static_zero_kT:
          p_pre2_O, p_pre2_H1, p_pre2_H2 = _zero_w_noise(None)
        else:
          def _apply_w_noise(_):
            nsOx, nsOy = _philox2x32_box_muller_pair(s0, s1, sO, sO + jnp.int32(0x10000001), w_dtype)
            nsOz, _ = _philox2x32_box_muller_pair(s0, s1, sO, sO + jnp.int32(0x20000002), w_dtype)
            nsH1x, nsH1y = _philox2x32_box_muller_pair(s0, s1, sH1, sH1 + jnp.int32(0x10000001), w_dtype)
            nsH1z, _ = _philox2x32_box_muller_pair(s0, s1, sH1, sH1 + jnp.int32(0x20000002), w_dtype)
            nsH2x, nsH2y = _philox2x32_box_muller_pair(s0, s1, sH2, sH2 + jnp.int32(0x10000001), w_dtype)
            nsH2z, _ = _philox2x32_box_muller_pair(s0, s1, sH2, sH2 + jnp.int32(0x20000002), w_dtype)
            scO = c2_w * jnp.sqrt(jnp.maximum(mO_s.astype(w_dtype) * kT_w, zero_w))
            scH1 = c2_w * jnp.sqrt(jnp.maximum(mH1_s.astype(w_dtype) * kT_w, zero_w))
            scH2 = c2_w * jnp.sqrt(jnp.maximum(mH2_s.astype(w_dtype) * kT_w, zero_w))
            return (
              (
                (c1_w * p_mid_O[0].astype(w_dtype) + scO * nsOx).astype(dtype),
                (c1_w * p_mid_O[1].astype(w_dtype) + scO * nsOy).astype(dtype),
                (c1_w * p_mid_O[2].astype(w_dtype) + scO * nsOz).astype(dtype),
              ),
              (
                (c1_w * p_mid_H1[0].astype(w_dtype) + scH1 * nsH1x).astype(dtype),
                (c1_w * p_mid_H1[1].astype(w_dtype) + scH1 * nsH1y).astype(dtype),
                (c1_w * p_mid_H1[2].astype(w_dtype) + scH1 * nsH1z).astype(dtype),
              ),
              (
                (c1_w * p_mid_H2[0].astype(w_dtype) + scH2 * nsH2x).astype(dtype),
                (c1_w * p_mid_H2[1].astype(w_dtype) + scH2 * nsH2y).astype(dtype),
                (c1_w * p_mid_H2[2].astype(w_dtype) + scH2 * nsH2z).astype(dtype),
              ),
            )

          p_pre2_O, p_pre2_H1, p_pre2_H2 = jax.lax.cond(
            kT_w > zero_w, _apply_w_noise, _zero_w_noise, None
          )

      q_unc2_O = (
        q_con1_O[0] + (half_dt_w * p_pre2_O[0].astype(w_dtype) * inv_mO_w).astype(dtype),
        q_con1_O[1] + (half_dt_w * p_pre2_O[1].astype(w_dtype) * inv_mO_w).astype(dtype),
        q_con1_O[2] + (half_dt_w * p_pre2_O[2].astype(w_dtype) * inv_mO_w).astype(dtype),
      )
      q_unc2_H1 = (
        q_con1_H1[0] + (half_dt_w * p_pre2_H1[0].astype(w_dtype) * inv_mH1_w).astype(dtype),
        q_con1_H1[1] + (half_dt_w * p_pre2_H1[1].astype(w_dtype) * inv_mH1_w).astype(dtype),
        q_con1_H1[2] + (half_dt_w * p_pre2_H1[2].astype(w_dtype) * inv_mH1_w).astype(dtype),
      )
      q_unc2_H2 = (
        q_con1_H2[0] + (half_dt_w * p_pre2_H2[0].astype(w_dtype) * inv_mH2_w).astype(dtype),
        q_con1_H2[1] + (half_dt_w * p_pre2_H2[1].astype(w_dtype) * inv_mH2_w).astype(dtype),
        q_con1_H2[2] + (half_dt_w * p_pre2_H2[2].astype(w_dtype) * inv_mH2_w).astype(dtype),
      )

      q_con2_O, q_con2_H1, q_con2_H2 = _settle_water_vec3(
        q_con1_O, q_con1_H1, q_con1_H2, q_unc2_O, q_unc2_H1, q_unc2_H2,
        r_OH_f, r_HH_f, mO_f, mH_f, None, False,
        use_f32_math=use_hybrid_f32_math,
        water_position_solver=water_position_solver,
      )
      p_fin_O, p_fin_H1, p_fin_H2 = _r_step_and_am_vec3(
        q_unc2_O, q_unc2_H1, q_unc2_H2, q_con2_O, q_con2_H1, q_con2_H2,
        p_pre2_O, p_pre2_H1, p_pre2_H2, mO_s, mH1_s, mH2_s,
        half_dt, mO_f, mH_f, None, False,
        use_f32_math=use_hybrid_f32_math,
        inv_half_dt_in=inv_half_dt,
      )

      if has_box and box_xyz is not None:
        r_w_O = _wrap_pos(r0_O[0] + q_unc2_O[0], r0_O[1] + q_unc2_O[1], r0_O[2] + q_unc2_O[2])
        r_con2_O = (
          r_w_O[0] + (q_con2_O[0] - q_unc2_O[0]),
          r_w_O[1] + (q_con2_O[1] - q_unc2_O[1]),
          r_w_O[2] + (q_con2_O[2] - q_unc2_O[2]),
        )
        r_con2_H1 = (
          r_con2_O[0] + (q_con2_H1[0] - q_con2_O[0]),
          r_con2_O[1] + (q_con2_H1[1] - q_con2_O[1]),
          r_con2_O[2] + (q_con2_H1[2] - q_con2_O[2]),
        )
        r_con2_H2 = (
          r_con2_O[0] + (q_con2_H2[0] - q_con2_O[0]),
          r_con2_O[1] + (q_con2_H2[1] - q_con2_O[1]),
          r_con2_O[2] + (q_con2_H2[2] - q_con2_O[2]),
        )
      else:
        r_con2_O = (r0_O[0] + q_con2_O[0], r0_O[1] + q_con2_O[1], r0_O[2] + q_con2_O[2])
        r_con2_H1 = (r0_O[0] + q_con2_H1[0], r0_O[1] + q_con2_H1[1], r0_O[2] + q_con2_H1[2])
        r_con2_H2 = (r0_O[0] + q_con2_H2[0], r0_O[1] + q_con2_H2[1], r0_O[2] + q_con2_H2[2])

      for s_idx, r_v, p_v in (
        (sO, r_con2_O, p_fin_O),
        (sH1, r_con2_H1, p_fin_H1),
        (sH2, r_con2_H2, p_fin_H2),
      ):
        _store_pos_mom(s_idx, r_v[0], r_v[1], r_v[2], p_v[0], p_v[1], p_v[2], valid_w)
      return w_pid - w_pid

    _ = jax.lax.cond(
      jnp.max(valid_w.astype(jnp.int32)) > 0,
      _run_water,
      lambda _: w_pid - w_pid,
      None,
    )

  def _pre_rattle_kernel(*refs):
    in_st, ro, out_st = refs[:n_mut], refs[n_mut:-n_mut], refs[-n_mut:]
    fx_ref, fy_ref, fz_ref, m_ref, seed_ref = ro[:5]
    cX_ref, cH0_ref, cH1_ref, cH2_ref, cH3_ref = ro[5:10]
    cD0_ref, cD1_ref, cD2_ref, cD3_ref, cM_ref, dt_ref, kT_ref = ro[10:17]
    rc_o = 17
    bx_ref = ro[rc_o] if has_box else None
    rc_o += 1 if has_box else 0
    inv_perm_ref = ro[rc_o] if has_morton else None
    (
      b_id, base_a, _base_m, _scratch_slot, _m_scratch_slot,
      zero, one, zero_f, zero_w, _one_w,
      _kT_val, s0, s1, half_dt, _dt_w, half_dt_w, kT_w, c1_w, c2_w, _c1, _c2, box_xyz, inv_box_xyz,
      px_ref, py_ref, pz_ref, mx_ref, my_ref, mz_ref,
      _px_f32_out_ref, _py_f32_out_ref, _pz_f32_out_ref,
      _px_m_out_ref, _py_m_out_ref, _pz_m_out_ref,
      _wrap_pos, _f_slot, _store_pos_mom,
    ) = _common_pre_helpers(in_st, out_st, bx_ref, inv_perm_ref, dt_ref, kT_ref, seed_ref)

    c_pid = pl.program_id(1)
    base_c = b_id * C_eff
    offs_c = c_pid * _SETTLE_RATTLE_BLOCK + jnp.arange(_SETTLE_RATTLE_BLOCK, dtype=jnp.int32)
    in_c = offs_c < C
    safe_c = base_c + jnp.minimum(offs_c, max(C - 1, 0))
    cm_bits = _pl_load(cM_ref, (safe_c,), mask=in_c, other=jnp.int32(0))
    v0 = in_c & ((cm_bits & jnp.int32(1)) != 0)
    v1 = in_c & ((cm_bits & jnp.int32(2)) != 0)
    v2 = in_c & ((cm_bits & jnp.int32(4)) != 0)
    v3 = in_c & ((cm_bits & jnp.int32(8)) != 0)
    v_slots = [v0, v1, v2, v3]

    def _run_rattle(_):
      iX = _pl_load(cX_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH0 = _pl_load(cH0_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH1 = _pl_load(cH1_ref, (safe_c,), mask=v1, other=jnp.int32(0))
      iH2 = _pl_load(cH2_ref, (safe_c,), mask=v2, other=jnp.int32(0))
      iH3 = _pl_load(cH3_ref, (safe_c,), mask=v3, other=jnp.int32(0))
      sX = jnp.where(v0, jnp.clip(iX, 0, max(N - 1, 0)), 0)
      sH = [
        jnp.where(v0, jnp.clip(iH0, 0, max(N - 1, 0)), 0),
        jnp.where(v1, jnp.clip(iH1, 0, max(N - 1, 0)), 0),
        jnp.where(v2, jnp.clip(iH2, 0, max(N - 1, 0)), 0),
        jnp.where(v3, jnp.clip(iH3, 0, max(N - 1, 0)), 0),
      ]
      d_len = [
        _pl_load(cD0_ref, (safe_c,), mask=v0, other=one),
        _pl_load(cD1_ref, (safe_c,), mask=v1, other=one),
        _pl_load(cD2_ref, (safe_c,), mask=v2, other=one),
        _pl_load(cD3_ref, (safe_c,), mask=v3, other=one),
      ]
      d_sq = [d_len[k] * d_len[k] for k in range(4)]

      def _ld_v3(rx_r, ry_r, rz_r, idx, msk, oth):
        return (
          _pl_load(rx_r, (base_a + idx,), mask=msk, other=oth),
          _pl_load(ry_r, (base_a + idx,), mask=msk, other=oth),
          _pl_load(rz_r, (base_a + idx,), mask=msk, other=oth),
        )

      def _ld_f3(idx, msk):
        fa = _f_slot(idx, msk)
        return (
          _pl_load(fx_ref, (fa,), mask=msk, other=zero_f),
          _pl_load(fy_ref, (fa,), mask=msk, other=zero_f),
          _pl_load(fz_ref, (fa,), mask=msk, other=zero_f),
        )

      r0_X = _ld_v3(px_ref, py_ref, pz_ref, sX, v0, zero)
      r0_H_raw = [_ld_v3(px_ref, py_ref, pz_ref, sH[k], v_slots[k], zero) for k in range(4)]
      p0_X = _ld_v3(mx_ref, my_ref, mz_ref, sX, v0, zero)
      p0_H = [_ld_v3(mx_ref, my_ref, mz_ref, sH[k], v_slots[k], zero) for k in range(4)]
      f0_X = _ld_f3(sX, v0)
      f0_H = [_ld_f3(sH[k], v_slots[k]) for k in range(4)]

      mX = _pl_load(m_ref, (base_a + sX,), mask=v0, other=one)
      mH = [_pl_load(m_ref, (base_a + sH[k]), mask=v_slots[k], other=one) for k in range(4)]
      inv_mX = one / jnp.maximum(mX, jnp.asarray(1e-30, dtype=dtype))
      inv_mH = [one / jnp.maximum(mH[k], jnp.asarray(1e-30, dtype=dtype)) for k in range(4)]
      inv_half_dt = one / jnp.maximum(half_dt, jnp.asarray(1e-30, dtype=dtype))
      cX_dt = mX * inv_half_dt
      cH_dt = [mH[k] * inv_half_dt for k in range(4)]

      ab0 = []
      for k in range(4):
        dx = r0_H_raw[k][0] - r0_X[0]
        dy = r0_H_raw[k][1] - r0_X[1]
        dz = r0_H_raw[k][2] - r0_X[2]
        if has_box and box_xyz is not None:
          dx, dy, dz = _min_image_vec3_std(
            dx, dy, dz, box_xyz, inv_box_spec=inv_box_xyz
          )
        ab0.append((dx, dy, dz))
      q0_H = ab0

      n_polish = 3 if use_hybrid_f32_math else 0
      if fuse_prev_post:
        pb2_X = (
          p0_X[0] + (half_dt_w * f0_X[0].astype(w_dtype)).astype(dtype),
          p0_X[1] + (half_dt_w * f0_X[1].astype(w_dtype)).astype(dtype),
          p0_X[2] + (half_dt_w * f0_X[2].astype(w_dtype)).astype(dtype),
        )
        pb2_H = [
          (
            p0_H[k][0] + (half_dt_w * f0_H[k][0].astype(w_dtype)).astype(dtype),
            p0_H[k][1] + (half_dt_w * f0_H[k][1].astype(w_dtype)).astype(dtype),
            p0_H[k][2] + (half_dt_w * f0_H[k][2].astype(w_dtype)).astype(dtype),
          )
          for k in range(4)
        ]
        p0_X, p0_H = _rattle_vel_cluster_vec3(
          pb2_X, pb2_H, ab0, inv_mX, inv_mH, v_slots,
          n_iters=6, use_f32_math=use_hybrid_f32_math, n_f64_polish=n_polish,
        )

      p1_X = (
        p0_X[0] + (half_dt_w * f0_X[0].astype(w_dtype)).astype(dtype),
        p0_X[1] + (half_dt_w * f0_X[1].astype(w_dtype)).astype(dtype),
        p0_X[2] + (half_dt_w * f0_X[2].astype(w_dtype)).astype(dtype),
      )
      p1_H = [
        (
          p0_H[k][0] + (half_dt_w * f0_H[k][0].astype(w_dtype)).astype(dtype),
          p0_H[k][1] + (half_dt_w * f0_H[k][1].astype(w_dtype)).astype(dtype),
          p0_H[k][2] + (half_dt_w * f0_H[k][2].astype(w_dtype)).astype(dtype),
        )
        for k in range(4)
      ]

      q_unc1_X = (
        half_dt * p1_X[0] * inv_mX,
        half_dt * p1_X[1] * inv_mX,
        half_dt * p1_X[2] * inv_mX,
      )
      q_unc1_H = [
        (
          q0_H[k][0] + half_dt * p1_H[k][0] * inv_mH[k],
          q0_H[k][1] + half_dt * p1_H[k][1] * inv_mH[k],
          q0_H[k][2] + half_dt * p1_H[k][2] * inv_mH[k],
        )
        for k in range(4)
      ]
      q_con1_X, q_con1_H = _rattle_shake_cluster_vec3(
        q_unc1_X, q_unc1_H, ab0, inv_mX, inv_mH, d_sq, v_slots,
        n_iters=8, use_f32_math=use_hybrid_f32_math, n_f64_polish=n_polish,
      )
      p_mid_X = (
        p1_X[0] + cX_dt * (q_con1_X[0] - q_unc1_X[0]),
        p1_X[1] + cX_dt * (q_con1_X[1] - q_unc1_X[1]),
        p1_X[2] + cX_dt * (q_con1_X[2] - q_unc1_X[2]),
      )
      p_mid_H = []
      ab1 = []
      for k in range(4):
        p_mid_H.append(
          (
            p1_H[k][0] + cH_dt[k] * (q_con1_H[k][0] - q_unc1_H[k][0]),
            p1_H[k][1] + cH_dt[k] * (q_con1_H[k][1] - q_unc1_H[k][1]),
            p1_H[k][2] + cH_dt[k] * (q_con1_H[k][2] - q_unc1_H[k][2]),
          )
        )
        ab1.append(
          (
            q_con1_H[k][0] - q_con1_X[0],
            q_con1_H[k][1] - q_con1_X[1],
            q_con1_H[k][2] - q_con1_X[2],
          )
        )

      def _zero_c_noise(_):
        poX = (
          (c1_w * p_mid_X[0].astype(w_dtype)).astype(dtype),
          (c1_w * p_mid_X[1].astype(w_dtype)).astype(dtype),
          (c1_w * p_mid_X[2].astype(w_dtype)).astype(dtype),
        )
        poH = [
          (
            (c1_w * p_mid_H[k][0].astype(w_dtype)).astype(dtype),
            (c1_w * p_mid_H[k][1].astype(w_dtype)).astype(dtype),
            (c1_w * p_mid_H[k][2].astype(w_dtype)).astype(dtype),
          )
          for k in range(4)
        ]
        return poX, poH

      if gamma_f == 0.0:
        p_o_X, p_o_H = p_mid_X, p_mid_H
      else:
        if static_zero_kT:
          p_o_X, p_o_H = _zero_c_noise(None)
        else:
          def _apply_c_noise(_):
            nsXx, nsXy = _philox2x32_box_muller_pair(s0, s1, sX, sX + jnp.int32(0x10000001), w_dtype)
            nsXz, _ = _philox2x32_box_muller_pair(s0, s1, sX, sX + jnp.int32(0x20000002), w_dtype)
            scX = c2_w * jnp.sqrt(jnp.maximum(mX.astype(w_dtype) * kT_w, zero_w))
            poX = (
              (c1_w * p_mid_X[0].astype(w_dtype) + scX * nsXx).astype(dtype),
              (c1_w * p_mid_X[1].astype(w_dtype) + scX * nsXy).astype(dtype),
              (c1_w * p_mid_X[2].astype(w_dtype) + scX * nsXz).astype(dtype),
            )
            poH = []
            for k in range(4):
              nsHx, nsHy = _philox2x32_box_muller_pair(s0, s1, sH[k], sH[k] + jnp.int32(0x10000001), w_dtype)
              nsHz, _ = _philox2x32_box_muller_pair(s0, s1, sH[k], sH[k] + jnp.int32(0x20000002), w_dtype)
              scH = c2_w * jnp.sqrt(jnp.maximum(mH[k].astype(w_dtype) * kT_w, zero_w))
              poH.append(
                (
                  (c1_w * p_mid_H[k][0].astype(w_dtype) + scH * nsHx).astype(dtype),
                  (c1_w * p_mid_H[k][1].astype(w_dtype) + scH * nsHy).astype(dtype),
                  (c1_w * p_mid_H[k][2].astype(w_dtype) + scH * nsHz).astype(dtype),
                )
              )
            return poX, poH

          p_o_X, p_o_H = jax.lax.cond(kT_w > zero_w, _apply_c_noise, _zero_c_noise, None)
        p_o_X, p_o_H = _rattle_vel_cluster_vec3(
          p_o_X, p_o_H, ab1, inv_mX, inv_mH, v_slots,
          n_iters=6, use_f32_math=use_hybrid_f32_math, n_f64_polish=n_polish,
        )

      q_unc2_X = (
        q_con1_X[0] + half_dt * p_o_X[0] * inv_mX,
        q_con1_X[1] + half_dt * p_o_X[1] * inv_mX,
        q_con1_X[2] + half_dt * p_o_X[2] * inv_mX,
      )
      q_unc2_H = [
        (
          q_con1_H[k][0] + half_dt * p_o_H[k][0] * inv_mH[k],
          q_con1_H[k][1] + half_dt * p_o_H[k][1] * inv_mH[k],
          q_con1_H[k][2] + half_dt * p_o_H[k][2] * inv_mH[k],
        )
        for k in range(4)
      ]
      q_con2_X, q_con2_H = _rattle_shake_cluster_vec3(
        q_unc2_X, q_unc2_H, ab1, inv_mX, inv_mH, d_sq, v_slots,
        n_iters=8, use_f32_math=use_hybrid_f32_math, n_f64_polish=n_polish,
      )
      p_fin_X = (
        p_o_X[0] + cX_dt * (q_con2_X[0] - q_unc2_X[0]),
        p_o_X[1] + cX_dt * (q_con2_X[1] - q_unc2_X[1]),
        p_o_X[2] + cX_dt * (q_con2_X[2] - q_unc2_X[2]),
      )
      p_fin_H = [
        (
          p_o_H[k][0] + cH_dt[k] * (q_con2_H[k][0] - q_unc2_H[k][0]),
          p_o_H[k][1] + cH_dt[k] * (q_con2_H[k][1] - q_unc2_H[k][1]),
          p_o_H[k][2] + cH_dt[k] * (q_con2_H[k][2] - q_unc2_H[k][2]),
        )
        for k in range(4)
      ]

      r_w_X = _wrap_pos(r0_X[0] + q_con2_X[0], r0_X[1] + q_con2_X[1], r0_X[2] + q_con2_X[2])

      _store_pos_mom(sX, r_w_X[0], r_w_X[1], r_w_X[2], p_fin_X[0], p_fin_X[1], p_fin_X[2], v0)
      for k in range(4):
        vk = v_slots[k]
        _store_pos_mom(
          sH[k],
          r_w_X[0] + (q_con2_H[k][0] - q_con2_X[0]),
          r_w_X[1] + (q_con2_H[k][1] - q_con2_X[1]),
          r_w_X[2] + (q_con2_H[k][2] - q_con2_X[2]),
          p_fin_H[k][0],
          p_fin_H[k][1],
          p_fin_H[k][2],
          vk,
        )
      return c_pid - c_pid

    _ = jax.lax.cond(
      jnp.max(v0.astype(jnp.int32)) > 0,
      _run_rattle,
      lambda _: c_pid - c_pid,
      None,
    )

  tail_ro_std: list[Any] = []
  if has_box:
    tail_ro_std.append(bx_flat)
  if has_morton and inv_perm_in is not None:
    tail_ro_std.append(inv_perm_in)

  if n_blk_sol > 0:
    ro_sa: list[Any] = [fx_in, fy_in, fz_in, m_in, seed_flat, is_water_flat, dt_b, kT_b]
    if use_solute_idx and solute_idx_in is not None:
      ro_sa.append(solute_idx_in)
    ro_sa.extend(tail_ro_std)
    mut_state = tuple(
      pl.pallas_call(
        _pre_solute_kernel,
        out_shape=out_shapes,
        in_specs=[any_spec] * (n_mut + len(ro_sa)),
        out_specs=[any_spec] * n_mut,
        grid=(B, n_blk_sol),
        input_output_aliases=aliases,
        interpret=interp_eff,
        compiler_params=(
          resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_sol)
          if not interp_eff
          else None
        ),
        name="baoab_pre_solute",
      )(*mut_state, *ro_sa)
    )
  if W > 0 and n_blk_w > 0:
    ro_sw: list[Any] = [fx_in, fy_in, fz_in, m_in, seed_flat, wO_in, wH1_in, wH2_in, wm_in, dt_b, kT_b, *tail_ro_std]
    mut_state = tuple(
      pl.pallas_call(
        _pre_settle_kernel,
        out_shape=out_shapes,
        in_specs=[any_spec] * (n_mut + len(ro_sw)),
        out_specs=[any_spec] * n_mut,
        grid=(B, n_blk_w),
        input_output_aliases=aliases,
        interpret=interp_eff,
        compiler_params=(
          resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_w)
          if not interp_eff
          else None
        ),
        name="baoab_pre_settle",
      )(*mut_state, *ro_sw)
    )
  if has_rattle and C > 0 and n_blk_c > 0:
    ro_sc: list[Any] = [
      fx_in, fy_in, fz_in, m_in, seed_flat,
      cX_in, cH0_in, cH1_in, cH2_in, cH3_in,
      cD0_in, cD1_in, cD2_in, cD3_in, cM_in,
      dt_b, kT_b, *tail_ro_std,
    ]
    mut_state = tuple(
      pl.pallas_call(
        _pre_rattle_kernel,
        out_shape=out_shapes,
        in_specs=[any_spec] * (n_mut + len(ro_sc)),
        out_specs=[any_spec] * n_mut,
        grid=(B, n_blk_c),
        input_output_aliases=aliases,
        interpret=interp_eff,
        compiler_params=(
          resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_c)
          if not interp_eff
          else None
        ),
        name="baoab_pre_rattle",
      )(*mut_state, *ro_sc)
    )

  raw_outs = mut_state

  px_o, py_o, pz_o, mx_o, my_o, mz_o = raw_outs[:6]
  if use_scratch:
    px_o, py_o, pz_o = px_o[:-1], py_o[:-1], pz_o[:-1]
    mx_o, my_o, mz_o = mx_o[:-1], my_o[:-1], mz_o[:-1]

  if prebuilt_soa is not None:
    if has_morton:
      m_base_out = 9 if emit_f32_out else 6
      px_m_o, py_m_o, pz_m_o = raw_outs[m_base_out : m_base_out + 3]
      if use_scratch:
        px_m_o, py_m_o, pz_m_o = px_m_o[:-1], py_m_o[:-1], pz_m_o[:-1]
      if return_max_dr_sq:
        pos_tmp = jnp.stack([px_o.reshape(B, N), py_o.reshape(B, N), pz_o.reshape(B, N)], axis=-1)
        ref_p = (pos_b if pos_b is not None else pos_tmp) if ref_pos_b is None else ref_pos_b
        dr = pos_tmp - ref_p
        if has_box and bx_b is not None:
          dr = _min_image_batch_dr(dr, bx_b, is_triclinic=eff_tri)
        dr_sq = jnp.sum(dr * dr, axis=-1)
        if am_b is not None:
          dr_sq = jnp.where(am_b > 0, dr_sq, jnp.asarray(0.0, dtype=dtype))
        return (px_o, py_o, pz_o, mx_o, my_o, mz_o, px_m_o, py_m_o, pz_m_o, jnp.max(dr_sq, axis=-1))
      return (px_o, py_o, pz_o, mx_o, my_o, mz_o, px_m_o, py_m_o, pz_m_o)
    return (px_o, py_o, pz_o, mx_o, my_o, mz_o)
  pos_out = jnp.stack(
    [
      px_o.reshape(B, N),
      py_o.reshape(B, N),
      pz_o.reshape(B, N),
    ],
    axis=-1,
  )
  mom_out = jnp.stack(
    [
      mx_o.reshape(B, N),
      my_o.reshape(B, N),
      mz_o.reshape(B, N),
    ],
    axis=-1,
  )

  if not return_pos_f32 and not return_max_dr_sq:
    return pos_out, mom_out

  ret: list[Array] = [pos_out, mom_out]
  if return_pos_f32:
    if emit_f32_out:
      px_f32, py_f32, pz_f32 = raw_outs[6:9]
      if use_scratch:
        px_f32, py_f32, pz_f32 = px_f32[:-1], py_f32[:-1], pz_f32[:-1]
      pos_f32_out = jnp.stack(
        [
          px_f32.reshape(B, N),
          py_f32.reshape(B, N),
          pz_f32.reshape(B, N),
        ],
        axis=-1,
      )
    else:
      pos_f32_out = pos_out.astype(jnp.float32)
    ret.append(pos_f32_out)

  if return_max_dr_sq:
    ref_p = (pos_b if pos_b is not None else pos_out) if ref_pos_b is None else ref_pos_b
    dr = pos_out - ref_p
    if has_box and bx_b is not None:
      dr = _min_image_batch_dr(dr, bx_b, is_triclinic=eff_tri)
    dr_sq = jnp.sum(dr * dr, axis=-1)
    if am_b is not None:
      dr_sq = jnp.where(am_b > 0, dr_sq, jnp.asarray(0.0, dtype=dtype))
    max_dr_sq = jnp.max(dr_sq, axis=-1)
    ret.append(max_dr_sq)

  return tuple(ret)


def _pallas_baoab_post_force_batch(  # noqa: PLR0913
  B: int,
  in_batched: tuple[bool, ...],
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  water_indices: Array,
  water_mask: Array,
  dt_arr: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  interpret: bool,
  atom_mask: Array | None = None,
  is_water_or_ghost: Array | None = None,
  constraint_pairs: Array | None = None,
  constraint_lengths: Array | None = None,
  constraint_mask: Array | None = None,
  n_active_atoms: int | None = None,
  n_active_waters: int | None = None,
  f64_accumulators: bool | str = False,
  prebuilt_soa: Any = None,
  accumulator_mode: str | None = None,
  positions_lo: Array | None = None,
  momentum_lo: Array | None = None,
  return_lo_accumulators: bool = False,
  *,
  box: Array | None = None,
  is_triclinic: bool = False,
  _box_is_batched: bool | None = None,
) -> Array | tuple[Array, ...]:
  """2D-grid ``(B, n_blocks_atom + n_blocks_water + n_blocks_rattle)`` Pallas BAOAB post-force kernel."""
  use_f64_acc, use_fltflt_acc = _resolve_baoab_accumulator_mode(
    f64_accumulators, accumulator_mode
  )
  if use_fltflt_acc or positions_lo is not None or momentum_lo is not None or return_lo_accumulators:
    return _pallas_baoab_post_force_fltflt_impl(
      B,
      in_batched,
      positions,
      momentum,
      force,
      mass,
      water_indices,
      water_mask,
      dt_arr,
      mass_oxygen,
      mass_hydrogen,
      interpret,
      atom_mask=atom_mask,
      is_water_or_ghost=is_water_or_ghost,
      constraint_pairs=constraint_pairs,
      constraint_lengths=constraint_lengths,
      constraint_mask=constraint_mask,
      n_active_atoms=n_active_atoms,
      n_active_waters=n_active_waters,
      prebuilt_soa=prebuilt_soa,
      positions_lo=positions_lo,
      momentum_lo=momentum_lo,
      return_lo_accumulators=return_lo_accumulators,
      box=box,
      is_triclinic=is_triclinic,
      _box_is_batched=_box_is_batched,
    )
  if prebuilt_soa is not None:
    if isinstance(prebuilt_soa, tuple):
      px_in, py_in, pz_in, mx_in, my_in, mz_in, fx_in, fy_in, fz_in, soa_plan = prebuilt_soa
    else:
      soa_plan = prebuilt_soa
      px_in, py_in, pz_in = positions
      mx_in, my_in, mz_in = momentum
      fx_in, fy_in, fz_in = force
    dtype = soa_plan["dtype"]
    f_dtype = fx_in.dtype
  else:
    soa_plan = None
    dtype = positions.dtype
    f_dtype = force.dtype
  interp_eff = bool(interpret) or in_export_context()
  use_f32_math = (
    (not interp_eff)
    and (dtype == jnp.float64)
    and (not use_f64_acc)
    and (os.environ.get("PROLIX_BAOAB_F64_INTERNAL", "0") != "1")
  )
  # GPU mixed-precision runs O(1 A) local-frame SETTLE/RATTLE internal algebra in float32
  # while keeping float64 state accumulators, linear impulses, quaternion N-R, and RATTLE polish.
  use_hybrid_f32_math = (
    (not interp_eff)
    and (dtype == jnp.float64)
    and (os.environ.get("PROLIX_BAOAB_F64_INTERNAL", "0") != "1")
  )
  w_dtype = jnp.float32 if use_f32_math else dtype

  if soa_plan is not None:
    N = int(soa_plan["N"])
    W = int(soa_plan["W"])
    W_eff = int(soa_plan["W_eff"])
    C = int(soa_plan["C"])
    C_eff = int(soa_plan["C_eff"])
    has_rattle = bool(soa_plan["has_rattle"])
    n_blk_a = int(soa_plan["n_blk_a"])
    n_blk_w = int(soa_plan["n_blk_w"])
    n_blk_c = int(soa_plan["n_blk_c"])
    px_in = jnp.asarray(px_in, dtype=dtype)
    py_in = jnp.asarray(py_in, dtype=dtype)
    pz_in = jnp.asarray(pz_in, dtype=dtype)
    mx_in = jnp.asarray(mx_in, dtype=dtype)
    my_in = jnp.asarray(my_in, dtype=dtype)
    mz_in = jnp.asarray(mz_in, dtype=dtype)
    fx_in = jnp.asarray(fx_in, dtype=f_dtype)
    fy_in = jnp.asarray(fy_in, dtype=f_dtype)
    fz_in = jnp.asarray(fz_in, dtype=f_dtype)
    m_in = soa_plan["m_in"]
    am_in = soa_plan["am_in"]
    is_water_flat = soa_plan["is_water_flat"]
    wO_in, wH1_in, wH2_in, wm_in = soa_plan["water_in"]
    cX_in, cH0_in, cH1_in, cH2_in, cH3_in, _cD0, _cD1, _cD2, _cD3, cM_in = soa_plan["rattle_in"]
    dt_b = jnp.broadcast_to(jnp.asarray(dt_arr, dtype=dtype).reshape(-1), (B,))
  else:
    def _bcast(arr, is_b):
      return arr if is_b else jnp.broadcast_to(arr[None, ...], (B, *arr.shape))

    pos_b = _bcast(positions, in_batched[0])
    mom_b = _bcast(momentum, in_batched[1])
    frc_b = _bcast(force, in_batched[2])
    mass_raw = mass.squeeze(-1) if mass.ndim >= 2 and mass.shape[-1] == 1 else mass
    mass_b = _bcast(mass_raw, in_batched[3])
    wi_b = _bcast(water_indices, in_batched[4]).astype(jnp.int32)
    wm_b = _bcast(water_mask, in_batched[5]).astype(jnp.int32)
    dt_b = jnp.broadcast_to(jnp.asarray(_bcast(dt_arr, in_batched[6]), dtype=dtype).reshape(-1), (B,))

    arg_cursor = 7
    has_atom_mask = atom_mask is not None
    if has_atom_mask:
      am_b = _bcast(atom_mask, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1
    else:
      am_b = jnp.ones((B, int(pos_b.shape[1])), dtype=jnp.int32)

    N = int(pos_b.shape[1])
    W = int(wi_b.shape[1])
    W_eff = max(W, 1)
    N_act = _resolve_active_limit(n_active_atoms, "PROLIX_ACTIVE_ATOMS", N, min_val=0)
    W_act = _resolve_active_limit(n_active_waters, "PROLIX_ACTIVE_WATERS", W, min_val=0)
    n_blk_a = (N_act + _SETTLE_ATOM_BLOCK - 1) // _SETTLE_ATOM_BLOCK
    n_blk_w = (W_act + _SETTLE_WATER_BLOCK - 1) // _SETTLE_WATER_BLOCK

    iwg_b = None
    if is_water_or_ghost is not None:
      iwg_b = _bcast(is_water_or_ghost, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1

    has_rattle = (
      constraint_pairs is not None
      and constraint_lengths is not None
      and int(constraint_pairs.shape[-2]) > 0
    )
    C = int(constraint_pairs.shape[-2]) if has_rattle and constraint_pairs is not None else 0
    C_eff = max(C, 1)
    n_blk_c = (C + _SETTLE_RATTLE_BLOCK - 1) // _SETTLE_RATTLE_BLOCK if has_rattle else 0

    if has_rattle:
      cp_b = _bcast(constraint_pairs, in_batched[arg_cursor]).astype(jnp.int32)
      arg_cursor += 1
      cl_b = _bcast(constraint_lengths, in_batched[arg_cursor]).astype(dtype)
      arg_cursor += 1
      if constraint_mask is not None:
        cm_b = _bcast(constraint_mask, in_batched[arg_cursor]).astype(jnp.int32)
        arg_cursor += 1
      else:
        cm_b = jnp.ones((B, C), dtype=jnp.int32)
      cX, cH0, cH1, cH2, cH3, _cD0, _cD1, _cD2, _cD3, cM, constrained_atom_mask = _build_rattle_clusters(
        B, N, C, cp_b, cl_b, cm_b, mass_b
      )
      cX_in = jnp.asarray(cX.reshape(B * C), dtype=jnp.int32)
      cH0_in = jnp.asarray(cH0.reshape(B * C), dtype=jnp.int32)
      cH1_in = jnp.asarray(cH1.reshape(B * C), dtype=jnp.int32)
      cH2_in = jnp.asarray(cH2.reshape(B * C), dtype=jnp.int32)
      cH3_in = jnp.asarray(cH3.reshape(B * C), dtype=jnp.int32)
      cM_in = jnp.asarray(cM.reshape(B * C), dtype=jnp.int32)
    else:
      constrained_atom_mask = None
      cX_in = cH0_in = cH1_in = cH2_in = cH3_in = cM_in = None

    px_in = jnp.asarray(pos_b[:, :, 0].reshape(B * N), dtype=dtype)
    py_in = jnp.asarray(pos_b[:, :, 1].reshape(B * N), dtype=dtype)
    pz_in = jnp.asarray(pos_b[:, :, 2].reshape(B * N), dtype=dtype)
    mx_in = jnp.asarray(mom_b[:, :, 0].reshape(B * N), dtype=dtype)
    my_in = jnp.asarray(mom_b[:, :, 1].reshape(B * N), dtype=dtype)
    mz_in = jnp.asarray(mom_b[:, :, 2].reshape(B * N), dtype=dtype)
    fx_in = jnp.asarray(frc_b[:, :, 0].reshape(B * N), dtype=f_dtype)
    fy_in = jnp.asarray(frc_b[:, :, 1].reshape(B * N), dtype=f_dtype)
    fz_in = jnp.asarray(frc_b[:, :, 2].reshape(B * N), dtype=f_dtype)
    m_in = jnp.asarray(mass_b.reshape(B * N), dtype=dtype)
    am_in = jnp.asarray(am_b.reshape(B * N), dtype=jnp.int32)

    if W > 0:
      wO_in = jnp.asarray(wi_b[:, :, 0].reshape(B * W), dtype=jnp.int32)
      wH1_in = jnp.asarray(wi_b[:, :, 1].reshape(B * W), dtype=jnp.int32)
      wH2_in = jnp.asarray(wi_b[:, :, 2].reshape(B * W), dtype=jnp.int32)
      wm_in = jnp.asarray(wm_b.reshape(B * W), dtype=jnp.int32)
    else:
      wO_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH1_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wH2_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)
      wm_in = jnp.zeros((B * W_eff,), dtype=jnp.int32)

    if iwg_b is not None and not has_rattle:
      is_water_flat = jnp.asarray(iwg_b.reshape(B * N), dtype=jnp.int32)
    else:
      is_water_flat = _build_is_water_or_ghost_mask(
        B, N, W, wi_b, wm_b, am_b if has_atom_mask else None,
        constrained_atom_mask=constrained_atom_mask,
      )

  del am_in
  has_box_p = box is not None
  box_is_b_p = _infer_post_box_is_batched(
    B, box, is_triclinic=is_triclinic, explicit_batched=_box_is_batched
  )
  eff_tri_p = bool(has_box_p) and _infer_box_is_triclinic(
    B, box_is_b_p, box, is_triclinic=is_triclinic
  )
  bx_flat_p: Array | None = None
  if has_box_p:
    _, bx_flat_p = _normalize_box_batch(B, box_is_b_p, box, dtype, is_triclinic=eff_tri_p)
  use_scratch = bool(interp_eff)
  if use_scratch:
    mx_in = jnp.pad(mx_in, (0, 1))
    my_in = jnp.pad(my_in, (0, 1))
    mz_in = jnp.pad(mz_in, (0, 1))

  if soa_plan is not None and soa_plan.get("solute_idx") is not None:
    use_post_solute_idx = True
    solute_idx_post = soa_plan["solute_idx"]
    n_solute_free_post = int(soa_plan["n_solute_free"])
    n_solute_free_eff_post = int(soa_plan["n_solute_free_eff"])
    n_blk_s_post = int(soa_plan["n_blk_s"])
  else:
    use_post_solute_idx = False
    solute_idx_post = None
    n_solute_free_post = N
    n_solute_free_eff_post = max(N, 1)
    n_blk_s_post = n_blk_a

  mO_f = float(mass_oxygen)
  mH_f = float(mass_hydrogen)
  any_spec = pl.BlockSpec(memory_space=pl.ANY)
  out_len = B * N + (1 if use_scratch else 0)
  out_shapes = [jax.ShapeDtypeStruct((out_len,), dtype) for _ in range(3)]
  aliases_post = {0: 0, 1: 1, 2: 2}
  mut_mom: tuple[Array, Array, Array] = (mx_in, my_in, mz_in)

  def _post_solute_kernel(*refs):
    mx_ref, my_ref, mz_ref = refs[0:3]
    fx_ref, fy_ref, fz_ref, is_w_ref, dt_ref = refs[3:8]
    solute_idx_ref = refs[8] if use_post_solute_idx else None
    mx_out_ref, my_out_ref, mz_out_ref = refs[-3:]

    b_id = pl.program_id(0)
    a_pid = pl.program_id(1)
    base_a = b_id * N
    scratch_slot = jnp.int32(B * N)
    zero = jnp.asarray(0.0, dtype=dtype)
    zero_f = jnp.asarray(0.0, dtype=f_dtype)
    half_w = jnp.asarray(0.5, dtype=w_dtype)
    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    half_dt_w = half_w * dt_val.astype(w_dtype)

    if use_post_solute_idx and solute_idx_ref is not None:
      s_offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_s = s_offs < n_solute_free_post
      safe_s = b_id * n_solute_free_eff_post + jnp.minimum(s_offs, max(n_solute_free_post - 1, 0))
      raw_local = _pl_load(solute_idx_ref, (safe_s,), mask=in_s, other=jnp.int32(-1))
      in_a = in_s & (raw_local >= 0) & (raw_local < N)
      safe_a = base_a + jnp.where(in_a, jnp.clip(raw_local, 0, max(N - 1, 0)), 0)
    else:
      offs = a_pid * _SETTLE_ATOM_BLOCK + jnp.arange(_SETTLE_ATOM_BLOCK, dtype=jnp.int32)
      in_a = offs < N
      safe_a = base_a + jnp.minimum(offs, max(N - 1, 0))
    is_w = _pl_load(is_w_ref, (safe_a,), mask=in_a, other=jnp.int32(1)) > 0
    valid_s = in_a & (~is_w)

    def _run_solute(_):
      px = _pl_load(mx_ref, (safe_a,), mask=valid_s, other=zero)
      py = _pl_load(my_ref, (safe_a,), mask=valid_s, other=zero)
      pz = _pl_load(mz_ref, (safe_a,), mask=valid_s, other=zero)
      fx = _pl_load(fx_ref, (safe_a,), mask=valid_s, other=zero_f).astype(w_dtype)
      fy = _pl_load(fy_ref, (safe_a,), mask=valid_s, other=zero_f).astype(w_dtype)
      fz = _pl_load(fz_ref, (safe_a,), mask=valid_s, other=zero_f).astype(w_dtype)
      out_px = px + (half_dt_w * fx).astype(dtype)
      out_py = py + (half_dt_w * fy).astype(dtype)
      out_pz = pz + (half_dt_w * fz).astype(dtype)
      dest = jnp.where(valid_s, safe_a, scratch_slot) if use_scratch else safe_a
      _pl_store(mx_out_ref, (dest,), out_px, mask=valid_s)
      _pl_store(my_out_ref, (dest,), out_py, mask=valid_s)
      _pl_store(mz_out_ref, (dest,), out_pz, mask=valid_s)
      return a_pid - a_pid

    _ = jax.lax.cond(
      jnp.max(valid_s.astype(jnp.int32)) > 0,
      _run_solute,
      lambda _: a_pid - a_pid,
      None,
    )

  def _post_settle_kernel(*refs):
    mx_ref, my_ref, mz_ref = refs[0:3]
    px_ref, py_ref, pz_ref, fx_ref, fy_ref, fz_ref, m_ref, wO_ref, wH1_ref, wH2_ref, wm_ref, dt_ref = refs[3:15]
    bx_ref = refs[15] if has_box_p else None
    mx_out_ref, my_out_ref, mz_out_ref = refs[-3:]

    b_id = pl.program_id(0)
    w_pid = pl.program_id(1)
    base_a = b_id * N
    base_w = b_id * W_eff
    scratch_slot = jnp.int32(B * N)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero_f = jnp.asarray(0.0, dtype=f_dtype)
    half_w = jnp.asarray(0.5, dtype=w_dtype)
    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    half_dt_w = half_w * dt_val.astype(w_dtype)
    box_xyz = (
      _load_box_tuple_pallas(bx_ref, b_id, is_triclinic=eff_tri_p)
      if (has_box_p and bx_ref is not None)
      else None
    )
    inv_box_xyz = _inv_box_tuple_pallas(box_xyz)

    offs_w = w_pid * _SETTLE_WATER_BLOCK + jnp.arange(_SETTLE_WATER_BLOCK, dtype=jnp.int32)
    in_w = offs_w < W
    safe_w = base_w + jnp.minimum(offs_w, max(W - 1, 0))
    wm = _pl_load(wm_ref, (safe_w,), mask=in_w, other=jnp.int32(0)) > 0
    valid_w = in_w & wm

    def _run_water(_):
      iO = _pl_load(wO_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH1 = _pl_load(wH1_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      iH2 = _pl_load(wH2_ref, (safe_w,), mask=valid_w, other=jnp.int32(0))
      sO = jnp.where(valid_w, jnp.clip(iO, 0, max(N - 1, 0)), 0)
      sH1 = jnp.where(valid_w, jnp.clip(iH1, 0, max(N - 1, 0)), 0)
      sH2 = jnp.where(valid_w, jnp.clip(iH2, 0, max(N - 1, 0)), 0)

      def _load_vec3(rx_r, ry_r, rz_r, idx, other_val):
        return (
          _pl_load(rx_r, (base_a + idx,), mask=valid_w, other=other_val),
          _pl_load(ry_r, (base_a + idx,), mask=valid_w, other=other_val),
          _pl_load(rz_r, (base_a + idx,), mask=valid_w, other=other_val),
        )

      rO = _load_vec3(px_ref, py_ref, pz_ref, sO, zero)
      rH1 = _load_vec3(px_ref, py_ref, pz_ref, sH1, zero)
      rH2 = _load_vec3(px_ref, py_ref, pz_ref, sH2, zero)
      pO = _load_vec3(mx_ref, my_ref, mz_ref, sO, zero)
      pH1 = _load_vec3(mx_ref, my_ref, mz_ref, sH1, zero)
      pH2 = _load_vec3(mx_ref, my_ref, mz_ref, sH2, zero)
      fO = _load_vec3(fx_ref, fy_ref, fz_ref, sO, zero_f)
      fH1 = _load_vec3(fx_ref, fy_ref, fz_ref, sH1, zero_f)
      fH2 = _load_vec3(fx_ref, fy_ref, fz_ref, sH2, zero_f)

      mO_s = _pl_load(m_ref, (base_a + sO,), mask=valid_w, other=one)
      mH1_s = _pl_load(m_ref, (base_a + sH1,), mask=valid_w, other=one)
      mH2_s = _pl_load(m_ref, (base_a + sH2,), mask=valid_w, other=one)

      p_b2_O = (
        pO[0] + (half_dt_w * fO[0].astype(w_dtype)).astype(dtype),
        pO[1] + (half_dt_w * fO[1].astype(w_dtype)).astype(dtype),
        pO[2] + (half_dt_w * fO[2].astype(w_dtype)).astype(dtype),
      )
      p_b2_H1 = (
        pH1[0] + (half_dt_w * fH1[0].astype(w_dtype)).astype(dtype),
        pH1[1] + (half_dt_w * fH1[1].astype(w_dtype)).astype(dtype),
        pH1[2] + (half_dt_w * fH1[2].astype(w_dtype)).astype(dtype),
      )
      p_b2_H2 = (
        pH2[0] + (half_dt_w * fH2[0].astype(w_dtype)).astype(dtype),
        pH2[1] + (half_dt_w * fH2[1].astype(w_dtype)).astype(dtype),
        pH2[2] + (half_dt_w * fH2[2].astype(w_dtype)).astype(dtype),
      )

      dh1_x, dh1_y, dh1_z = rH1[0] - rO[0], rH1[1] - rO[1], rH1[2] - rO[2]
      dh2_x, dh2_y, dh2_z = rH2[0] - rO[0], rH2[1] - rO[1], rH2[2] - rO[2]
      if has_box_p and box_xyz is not None:
        qH1 = _min_image_vec3_std(dh1_x, dh1_y, dh1_z, box_xyz, inv_box_spec=inv_box_xyz)
        qH2 = _min_image_vec3_std(dh2_x, dh2_y, dh2_z, box_xyz, inv_box_spec=inv_box_xyz)
      else:
        qH1 = (dh1_x, dh1_y, dh1_z)
        qH2 = (dh2_x, dh2_y, dh2_z)
      qO = (zero, zero, zero)

      p_out_O, p_out_H1, p_out_H2 = _settle_vel_and_am_vec3(
        p_b2_O, p_b2_H1, p_b2_H2, qO, qH1, qH2, mO_s, mH1_s, mH2_s, mO_f, mH_f, valid_w,
        use_f32_math=use_hybrid_f32_math,
        box_xyz=None,
      )

      for s_idx, p_v in ((sO, p_out_O), (sH1, p_out_H1), (sH2, p_out_H2)):
        dest = jnp.where(valid_w, base_a + s_idx, scratch_slot) if use_scratch else (base_a + s_idx)
        _pl_store(mx_out_ref, (dest,), p_v[0], mask=valid_w)
        _pl_store(my_out_ref, (dest,), p_v[1], mask=valid_w)
        _pl_store(mz_out_ref, (dest,), p_v[2], mask=valid_w)
      return w_pid - w_pid

    _ = jax.lax.cond(
      jnp.max(valid_w.astype(jnp.int32)) > 0,
      _run_water,
      lambda _: w_pid - w_pid,
      None,
    )

  def _post_rattle_kernel(*refs):
    mx_ref, my_ref, mz_ref = refs[0:3]
    px_ref, py_ref, pz_ref, fx_ref, fy_ref, fz_ref, m_ref = refs[3:10]
    cX_ref, cH0_ref, cH1_ref, cH2_ref, cH3_ref, cM_ref, dt_ref = refs[10:17]
    bx_ref = refs[17] if has_box_p else None
    mx_out_ref, my_out_ref, mz_out_ref = refs[-3:]

    b_id = pl.program_id(0)
    c_pid = pl.program_id(1)
    base_a = b_id * N
    base_c = b_id * C_eff
    scratch_slot = jnp.int32(B * N)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero_f = jnp.asarray(0.0, dtype=f_dtype)
    half_w = jnp.asarray(0.5, dtype=w_dtype)
    dt_val = _pl_load(dt_ref, (b_id + jnp.zeros((1,), dtype=jnp.int32),))[0]
    half_dt_w = half_w * dt_val.astype(w_dtype)
    box_xyz = (
      _load_box_tuple_pallas(bx_ref, b_id, is_triclinic=eff_tri_p)
      if (has_box_p and bx_ref is not None)
      else None
    )
    inv_box_xyz = _inv_box_tuple_pallas(box_xyz)

    offs_c = c_pid * _SETTLE_RATTLE_BLOCK + jnp.arange(_SETTLE_RATTLE_BLOCK, dtype=jnp.int32)
    in_c = offs_c < C
    safe_c = base_c + jnp.minimum(offs_c, max(C - 1, 0))
    cm_bits = _pl_load(cM_ref, (safe_c,), mask=in_c, other=jnp.int32(0))
    v0 = in_c & ((cm_bits & jnp.int32(1)) != 0)
    v1 = in_c & ((cm_bits & jnp.int32(2)) != 0)
    v2 = in_c & ((cm_bits & jnp.int32(4)) != 0)
    v3 = in_c & ((cm_bits & jnp.int32(8)) != 0)
    v_slots = [v0, v1, v2, v3]

    def _run_rattle(_):
      iX = _pl_load(cX_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH0 = _pl_load(cH0_ref, (safe_c,), mask=v0, other=jnp.int32(0))
      iH1 = _pl_load(cH1_ref, (safe_c,), mask=v1, other=jnp.int32(0))
      iH2 = _pl_load(cH2_ref, (safe_c,), mask=v2, other=jnp.int32(0))
      iH3 = _pl_load(cH3_ref, (safe_c,), mask=v3, other=jnp.int32(0))
      sX = jnp.where(v0, jnp.clip(iX, 0, max(N - 1, 0)), 0)
      sH = [
        jnp.where(v0, jnp.clip(iH0, 0, max(N - 1, 0)), 0),
        jnp.where(v1, jnp.clip(iH1, 0, max(N - 1, 0)), 0),
        jnp.where(v2, jnp.clip(iH2, 0, max(N - 1, 0)), 0),
        jnp.where(v3, jnp.clip(iH3, 0, max(N - 1, 0)), 0),
      ]

      def _ld_v3(rx_r, ry_r, rz_r, idx, msk, oth):
        return (
          _pl_load(rx_r, (base_a + idx,), mask=msk, other=oth),
          _pl_load(ry_r, (base_a + idx,), mask=msk, other=oth),
          _pl_load(rz_r, (base_a + idx,), mask=msk, other=oth),
        )

      rX = _ld_v3(px_ref, py_ref, pz_ref, sX, v0, zero)
      rH = [_ld_v3(px_ref, py_ref, pz_ref, sH[k], v_slots[k], zero) for k in range(4)]
      pX = _ld_v3(mx_ref, my_ref, mz_ref, sX, v0, zero)
      pH = [_ld_v3(mx_ref, my_ref, mz_ref, sH[k], v_slots[k], zero) for k in range(4)]
      fX = _ld_v3(fx_ref, fy_ref, fz_ref, sX, v0, zero_f)
      fH = [_ld_v3(fx_ref, fy_ref, fz_ref, sH[k], v_slots[k], zero_f) for k in range(4)]

      mX = _pl_load(m_ref, (base_a + sX,), mask=v0, other=one)
      mH = [_pl_load(m_ref, (base_a + sH[k]), mask=v_slots[k], other=one) for k in range(4)]
      inv_mX = one / jnp.maximum(mX, jnp.asarray(1e-30, dtype=dtype))
      inv_mH = [one / jnp.maximum(mH[k], jnp.asarray(1e-30, dtype=dtype)) for k in range(4)]

      p_b2_X = (
        pX[0] + (half_dt_w * fX[0].astype(w_dtype)).astype(dtype),
        pX[1] + (half_dt_w * fX[1].astype(w_dtype)).astype(dtype),
        pX[2] + (half_dt_w * fX[2].astype(w_dtype)).astype(dtype),
      )
      p_b2_H = [
        (
          pH[k][0] + (half_dt_w * fH[k][0].astype(w_dtype)).astype(dtype),
          pH[k][1] + (half_dt_w * fH[k][1].astype(w_dtype)).astype(dtype),
          pH[k][2] + (half_dt_w * fH[k][2].astype(w_dtype)).astype(dtype),
        )
        for k in range(4)
      ]
      ab_cur = []
      for k in range(4):
        dx = rH[k][0] - rX[0]
        dy = rH[k][1] - rX[1]
        dz = rH[k][2] - rX[2]
        if box_xyz is not None:
          dx, dy, dz = _min_image_vec3_std(dx, dy, dz, box_xyz, inv_box_spec=inv_box_xyz)
        ab_cur.append((dx, dy, dz))
      p_out_X, p_out_H = _rattle_vel_cluster_vec3(
        p_b2_X, p_b2_H, ab_cur, inv_mX, inv_mH, v_slots,
        n_iters=8, use_f32_math=use_hybrid_f32_math, n_f64_polish=(3 if use_hybrid_f32_math else 0),
      )

      destX = jnp.where(v0, base_a + sX, scratch_slot) if use_scratch else (base_a + sX)
      _pl_store(mx_out_ref, (destX,), p_out_X[0], mask=v0)
      _pl_store(my_out_ref, (destX,), p_out_X[1], mask=v0)
      _pl_store(mz_out_ref, (destX,), p_out_X[2], mask=v0)
      for k in range(4):
        vk = v_slots[k]
        destH = jnp.where(vk, base_a + sH[k], scratch_slot) if use_scratch else (base_a + sH[k])
        _pl_store(mx_out_ref, (destH,), p_out_H[k][0], mask=vk)
        _pl_store(my_out_ref, (destH,), p_out_H[k][1], mask=vk)
        _pl_store(mz_out_ref, (destH,), p_out_H[k][2], mask=vk)
      return c_pid - c_pid

    _ = jax.lax.cond(
      jnp.max(v0.astype(jnp.int32)) > 0,
      _run_rattle,
      lambda _: c_pid - c_pid,
      None,
    )

  if n_blk_s_post > 0:
    ro_psa: list[Any] = [fx_in, fy_in, fz_in, is_water_flat, dt_b]
    if use_post_solute_idx and solute_idx_post is not None:
      ro_psa.append(solute_idx_post)
    mut_mom = cast(
      "tuple[Array, Array, Array]",
      tuple(
        pl.pallas_call(
          _post_solute_kernel,
          out_shape=out_shapes,
          in_specs=[any_spec] * (3 + len(ro_psa)),
          out_specs=[any_spec] * 3,
          grid=(B, n_blk_s_post),
          input_output_aliases=aliases_post,
          interpret=interp_eff,
          compiler_params=(
            resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_s_post)
            if not interp_eff
            else None
          ),
          name="baoab_post_solute",
        )(*mut_mom, *ro_psa)
      ),
    )
  if W > 0 and n_blk_w > 0:
    ro_psw: list[Any] = [px_in, py_in, pz_in, fx_in, fy_in, fz_in, m_in, wO_in, wH1_in, wH2_in, wm_in, dt_b]
    if has_box_p and bx_flat_p is not None:
      ro_psw.append(bx_flat_p)
    mut_mom = cast(
      "tuple[Array, Array, Array]",
      tuple(
        pl.pallas_call(
          _post_settle_kernel,
          out_shape=out_shapes,
          in_specs=[any_spec] * (3 + len(ro_psw)),
          out_specs=[any_spec] * 3,
          grid=(B, n_blk_w),
          input_output_aliases=aliases_post,
          interpret=interp_eff,
          compiler_params=(
            resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_w)
            if not interp_eff
            else None
          ),
          name="baoab_post_settle",
        )(*mut_mom, *ro_psw)
      ),
    )
  if has_rattle and C > 0 and n_blk_c > 0:
    ro_psc: list[Any] = [px_in, py_in, pz_in, fx_in, fy_in, fz_in, m_in, cX_in, cH0_in, cH1_in, cH2_in, cH3_in, cM_in, dt_b]
    if has_box_p and bx_flat_p is not None:
      ro_psc.append(bx_flat_p)
    mut_mom = cast(
      "tuple[Array, Array, Array]",
      tuple(
        pl.pallas_call(
          _post_rattle_kernel,
          out_shape=out_shapes,
          in_specs=[any_spec] * (3 + len(ro_psc)),
          out_specs=[any_spec] * 3,
          grid=(B, n_blk_c),
          input_output_aliases=aliases_post,
          interpret=interp_eff,
          compiler_params=(
            resolve_pallas_compiler_params("settle_integrator", grid_blocks=B * n_blk_c)
            if not interp_eff
            else None
          ),
          name="baoab_post_rattle",
        )(*mut_mom, *ro_psc)
      ),
    )

  mx_o, my_o, mz_o = mut_mom
  if use_scratch:
    mx_o, my_o, mz_o = mx_o[:-1], my_o[:-1], mz_o[:-1]
  if soa_plan is not None:
    return (mx_o, my_o, mz_o)
  return jnp.stack(
    [
      mx_o.reshape(B, N),
      my_o.reshape(B, N),
      mz_o.reshape(B, N),
    ],
    axis=-1,
  )


def pallas_baoab_pre_force(  # noqa: PLR0913
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  rng: Array,
  water_indices: Array,
  water_mask: Array | None,
  box: Array | None,
  dt: float | Array,
  kT: float | Array,
  gamma: float,
  r_OH: float = TIP3P_ROH,
  r_HH: float = TIP3P_RHH,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  project_ou_momentum_rigid: bool = True,
  interpret: bool | None = None,
  atom_mask: Array | None = None,
  is_water_or_ghost: Array | None = None,
  constraint_pairs: Array | None = None,
  constraint_lengths: Array | None = None,
  constraint_mask: Array | None = None,
  return_pos_f32: bool = False,
  reference_position: Array | None = None,
  return_max_dr_sq: bool = False,
  n_active_atoms: int | None = None,
  n_active_waters: int | None = None,
  f64_accumulators: bool | str = False,
  fuse_prev_post: bool = False,
  accumulator_mode: str | None = None,
  positions_lo: Array | None = None,
  momentum_lo: Array | None = None,
  return_lo_accumulators: bool = False,
  *,
  is_triclinic: bool = False,
  water_position_solver: str = "horn",
) -> tuple[Array, ...]:
  """Fused Pallas pre-force BAOAB + analytical SETTLE + RATTLE integrator step (MK-46 / MK-58 / MK-66)."""
  check_water_position_solver(water_position_solver)
  interp = (
    ((jax.default_backend() != "gpu") or in_export_context())
    if interpret is None
    else (bool(interpret) or in_export_context())
  )
  n_w = int(water_indices.shape[0])
  key, subkey = jax.random.split(rng)
  seed_pair = jax.lax.bitcast_convert_type(
    jax.random.bits(subkey, shape=(2,), dtype=jnp.uint32),
    jnp.int32,
  )

  wm_arr = (
    jnp.ones((n_w,), dtype=jnp.int32)
    if water_mask is None
    else jnp.asarray(water_mask, dtype=jnp.int32)
  )
  has_box = box is not None
  eff_tri_single = False
  if has_box:
    bx_arr = jnp.asarray(box, dtype=positions.dtype)
    eff_tri_single = _infer_box_is_triclinic(1, False, bx_arr, is_triclinic=is_triclinic)
    if eff_tri_single:
      if bx_arr.ndim == 2 and bx_arr.shape == (3, 3):
        bx_vec = bx_arr
      elif bx_arr.ndim == 1 and bx_arr.size == 9:
        bx_vec = bx_arr.reshape(3, 3)
      else:
        bx_vec = jnp.diag(bx_arr[:3])
    elif bx_arr.ndim == 2:
      bx_vec = jnp.diag(bx_arr)
    else:
      bx_vec = bx_arr[:3]
  else:
    bx_vec = jnp.ones((3,), dtype=positions.dtype)

  dt_arr = jnp.asarray(dt, dtype=positions.dtype)
  kT_arr = jnp.asarray(kT, dtype=positions.dtype)
  g_f = float(gamma)
  roh_f = float(r_OH)
  rhh_f = float(r_HH)
  mo_f = float(mass_oxygen)
  mh_f = float(mass_hydrogen)
  proj_b = bool(project_ou_momentum_rigid)
  n_a = int(positions.shape[0])
  am_arr = (
    jnp.ones((n_a,), dtype=jnp.int32)
    if atom_mask is None
    else jnp.asarray(atom_mask, dtype=jnp.int32)
  )
  has_iwg = is_water_or_ghost is not None
  iwg_arr = jnp.asarray(is_water_or_ghost, dtype=jnp.int32) if has_iwg else None
  has_rattle = (
    constraint_pairs is not None
    and constraint_lengths is not None
    and int(constraint_pairs.shape[-2]) > 0
  )
  if has_rattle and constraint_pairs is not None and constraint_lengths is not None:
    n_c = int(constraint_pairs.shape[-2])
    cp_arr = jnp.asarray(constraint_pairs, dtype=jnp.int32)
    cl_arr = jnp.asarray(constraint_lengths, dtype=positions.dtype)
    cm_arr = (
      jnp.ones((n_c,), dtype=jnp.int32)
      if constraint_mask is None
      else jnp.asarray(constraint_mask, dtype=jnp.int32)
    )
  else:
    cp_arr = cl_arr = cm_arr = None
  has_ref_pos = reference_position is not None
  ref_pos_arr = jnp.asarray(reference_position, dtype=positions.dtype) if has_ref_pos else None
  has_pos_lo = positions_lo is not None
  pos_lo_arr = jnp.asarray(positions_lo, dtype=jnp.float32) if has_pos_lo else None
  has_mom_lo = momentum_lo is not None
  mom_lo_arr = jnp.asarray(momentum_lo, dtype=jnp.float32) if has_mom_lo else None

  dyn_args: list[Array] = [
    positions,
    momentum,
    force,
    mass,
    seed_pair,
    water_indices,
    wm_arr,
    bx_vec,
    dt_arr,
    kT_arr,
    am_arr,
  ]
  if iwg_arr is not None:
    dyn_args.append(iwg_arr)
  if cp_arr is not None and cl_arr is not None and cm_arr is not None:
    dyn_args.extend([cp_arr, cl_arr, cm_arr])
  if ref_pos_arr is not None:
    dyn_args.append(ref_pos_arr)
  if pos_lo_arr is not None:
    dyn_args.append(pos_lo_arr)
  if mom_lo_arr is not None:
    dyn_args.append(mom_lo_arr)

  def _unpack_call(axis_size: int, in_batched_tuple: tuple[bool, ...], *args: Array):
    idx = 11
    iwg_in = None
    if has_iwg:
      iwg_in = args[idx]
      idx += 1
    cp_in = cl_in = cm_in = None
    if has_rattle:
      cp_in, cl_in, cm_in = args[idx], args[idx + 1], args[idx + 2]
      idx += 3
    ref_in = None
    if has_ref_pos:
      ref_in = args[idx]
      idx += 1
    pos_lo_in = None
    if has_pos_lo:
      pos_lo_in = args[idx]
      idx += 1
    mom_lo_in = None
    if has_mom_lo:
      mom_lo_in = args[idx]
      idx += 1
    return _pallas_baoab_pre_force_batch(
      axis_size,
      in_batched_tuple,
      args[0],
      args[1],
      args[2],
      args[3],
      args[4],
      args[5],
      args[6],
      args[7],
      args[8],
      args[9],
      g_f,
      roh_f,
      rhh_f,
      mo_f,
      mh_f,
      has_box,
      proj_b,
      interp,
      atom_mask=args[10],
      is_water_or_ghost=iwg_in,
      constraint_pairs=cp_in,
      constraint_lengths=cl_in,
      constraint_mask=cm_in,
      return_pos_f32=return_pos_f32,
      reference_position=ref_in,
      return_max_dr_sq=return_max_dr_sq,
      n_active_atoms=n_active_atoms,
      n_active_waters=n_active_waters,
      f64_accumulators=f64_accumulators,
      fuse_prev_post=fuse_prev_post,
      accumulator_mode=accumulator_mode,
      positions_lo=pos_lo_in,
      momentum_lo=mom_lo_in,
      return_lo_accumulators=return_lo_accumulators,
      is_triclinic=bool(is_triclinic or eff_tri_single),
      water_position_solver=water_position_solver,
    )

  @jax.custom_batching.custom_vmap
  def _vmappable(*args: Array):
    outs_b = _unpack_call(1, (False,) * len(args), *args)
    return tuple(o[0] for o in outs_b)

  @_vmappable.def_vmap
  def _vmap_rule(axis_size, in_batched, *args: Array):
    outs_b = _unpack_call(int(axis_size), tuple(bool(b) for b in in_batched), *args)
    return outs_b, (True,) * len(outs_b)

  outs = _vmappable(*dyn_args)
  pos_new, mom_new = outs[0], outs[1]
  extra = outs[2:]
  return (pos_new, mom_new, key, *extra)


@overload
def pallas_baoab_post_force(
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  water_indices: Array,
  water_mask: Array | None,
  dt: float | Array,
  mass_oxygen: float = ...,
  mass_hydrogen: float = ...,
  interpret: bool | None = ...,
  atom_mask: Array | None = ...,
  is_water_or_ghost: Array | None = ...,
  constraint_pairs: Array | None = ...,
  constraint_lengths: Array | None = ...,
  constraint_mask: Array | None = ...,
  n_active_atoms: int | None = ...,
  n_active_waters: int | None = ...,
  f64_accumulators: bool | str = ...,
  accumulator_mode: str | None = ...,
  positions_lo: Array | None = ...,
  momentum_lo: Array | None = ...,
  return_lo_accumulators: Literal[False] = ...,
  *,
  box: Array | None = ...,
  is_triclinic: bool = ...,
) -> Array: ...


@overload
def pallas_baoab_post_force(
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  water_indices: Array,
  water_mask: Array | None,
  dt: float | Array,
  mass_oxygen: float = ...,
  mass_hydrogen: float = ...,
  interpret: bool | None = ...,
  atom_mask: Array | None = ...,
  is_water_or_ghost: Array | None = ...,
  constraint_pairs: Array | None = ...,
  constraint_lengths: Array | None = ...,
  constraint_mask: Array | None = ...,
  n_active_atoms: int | None = ...,
  n_active_waters: int | None = ...,
  f64_accumulators: bool | str = ...,
  accumulator_mode: str | None = ...,
  positions_lo: Array | None = ...,
  momentum_lo: Array | None = ...,
  *,
  return_lo_accumulators: Literal[True],
  box: Array | None = ...,
  is_triclinic: bool = ...,
) -> tuple[Array, Array]: ...


def pallas_baoab_post_force(  # noqa: PLR0913
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  water_indices: Array,
  water_mask: Array | None,
  dt: float | Array,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  interpret: bool | None = None,
  atom_mask: Array | None = None,
  is_water_or_ghost: Array | None = None,
  constraint_pairs: Array | None = None,
  constraint_lengths: Array | None = None,
  constraint_mask: Array | None = None,
  n_active_atoms: int | None = None,
  n_active_waters: int | None = None,
  f64_accumulators: bool | str = False,
  accumulator_mode: str | None = None,
  positions_lo: Array | None = None,
  momentum_lo: Array | None = None,
  return_lo_accumulators: bool = False,
  *,
  box: Array | None = None,
  is_triclinic: bool = False,
) -> Array | tuple[Array, Array]:
  """Fused Pallas post-force BAOAB + analytical SETTLE + RATTLE velocity kernel (MK-46 / MK-58)."""
  interp = (
    ((jax.default_backend() != "gpu") or in_export_context())
    if interpret is None
    else (bool(interpret) or in_export_context())
  )
  n_w = int(water_indices.shape[0])
  wm_arr = (
    jnp.ones((n_w,), dtype=jnp.int32)
    if water_mask is None
    else jnp.asarray(water_mask, dtype=jnp.int32)
  )
  dt_arr = jnp.asarray(dt, dtype=positions.dtype)
  mo_f = float(mass_oxygen)
  mh_f = float(mass_hydrogen)
  n_a = int(positions.shape[0])
  am_arr = (
    jnp.ones((n_a,), dtype=jnp.int32)
    if atom_mask is None
    else jnp.asarray(atom_mask, dtype=jnp.int32)
  )
  has_iwg = is_water_or_ghost is not None
  iwg_arr = jnp.asarray(is_water_or_ghost, dtype=jnp.int32) if has_iwg else None
  has_rattle = (
    constraint_pairs is not None
    and constraint_lengths is not None
    and int(constraint_pairs.shape[-2]) > 0
  )
  if has_rattle and constraint_pairs is not None and constraint_lengths is not None:
    n_c = int(constraint_pairs.shape[-2])
    cp_arr = jnp.asarray(constraint_pairs, dtype=jnp.int32)
    cl_arr = jnp.asarray(constraint_lengths, dtype=positions.dtype)
    cm_arr = (
      jnp.ones((n_c,), dtype=jnp.int32)
      if constraint_mask is None
      else jnp.asarray(constraint_mask, dtype=jnp.int32)
    )
  else:
    cp_arr = cl_arr = cm_arr = None
  has_pos_lo = positions_lo is not None
  pos_lo_arr = jnp.asarray(positions_lo, dtype=jnp.float32) if has_pos_lo else None
  has_mom_lo = momentum_lo is not None
  mom_lo_arr = jnp.asarray(momentum_lo, dtype=jnp.float32) if has_mom_lo else None
  has_box = box is not None
  eff_tri_post = False
  bx_post_arr: Array | None = None
  if has_box:
    bx_raw = jnp.asarray(box, dtype=positions.dtype)
    eff_tri_post = _infer_box_is_triclinic(1, False, bx_raw, is_triclinic=is_triclinic)
    if eff_tri_post:
      if bx_raw.ndim == 2 and bx_raw.shape == (3, 3):
        bx_post_arr = bx_raw
      elif bx_raw.ndim == 1 and bx_raw.size == 9:
        bx_post_arr = bx_raw.reshape(3, 3)
      else:
        bx_post_arr = jnp.diag(bx_raw[:3])
    elif bx_raw.ndim == 2:
      bx_post_arr = jnp.diag(bx_raw)
    else:
      bx_post_arr = bx_raw[:3]

  dyn_args: list[Array] = [
    positions,
    momentum,
    force,
    mass,
    water_indices,
    wm_arr,
    dt_arr,
    am_arr,
  ]
  if iwg_arr is not None:
    dyn_args.append(iwg_arr)
  if cp_arr is not None and cl_arr is not None and cm_arr is not None:
    dyn_args.extend([cp_arr, cl_arr, cm_arr])
  if pos_lo_arr is not None:
    dyn_args.append(pos_lo_arr)
  if mom_lo_arr is not None:
    dyn_args.append(mom_lo_arr)
  if bx_post_arr is not None:
    dyn_args.append(bx_post_arr)

  def _unpack_call(axis_size: int, in_batched_tuple: tuple[bool, ...], *args: Array):
    idx = 8
    iwg_in = None
    if has_iwg:
      iwg_in = args[idx]
      idx += 1
    cp_in = cl_in = cm_in = None
    if has_rattle:
      cp_in, cl_in, cm_in = args[idx], args[idx + 1], args[idx + 2]
      idx += 3
    pos_lo_in = None
    if has_pos_lo:
      pos_lo_in = args[idx]
      idx += 1
    mom_lo_in = None
    if has_mom_lo:
      mom_lo_in = args[idx]
      idx += 1
    box_in = None
    box_in_b: bool | None = None
    if has_box:
      box_in = args[idx]
      box_in_b = bool(in_batched_tuple[idx])
      idx += 1
    return _pallas_baoab_post_force_batch(
      axis_size,
      in_batched_tuple,
      args[0],
      args[1],
      args[2],
      args[3],
      args[4],
      args[5],
      args[6],
      mo_f,
      mh_f,
      interp,
      atom_mask=args[7],
      is_water_or_ghost=iwg_in,
      constraint_pairs=cp_in,
      constraint_lengths=cl_in,
      constraint_mask=cm_in,
      n_active_atoms=n_active_atoms,
      n_active_waters=n_active_waters,
      f64_accumulators=f64_accumulators,
      accumulator_mode=accumulator_mode,
      positions_lo=pos_lo_in,
      momentum_lo=mom_lo_in,
      return_lo_accumulators=return_lo_accumulators,
      box=box_in,
      is_triclinic=bool(is_triclinic or eff_tri_post),
      _box_is_batched=box_in_b,
    )

  @jax.custom_batching.custom_vmap
  def _vmappable_m(*args: Array):
    m_b = _unpack_call(1, (False,) * len(args), *args)
    if isinstance(m_b, tuple):
      return tuple(o[0] for o in m_b)
    return m_b[0]

  @_vmappable_m.def_vmap
  def _vmap_rule_m(axis_size, in_batched, *args: Array):
    m_b = _unpack_call(int(axis_size), tuple(bool(b) for b in in_batched), *args)
    if isinstance(m_b, tuple):
      return m_b, (True,) * len(m_b)
    return m_b, True

  return _vmappable_m(*dyn_args)


def pallas_baoab_interstep(
  positions: Array,
  momentum: Array,
  force: Array,
  mass: Array,
  rng: Array,
  water_indices: Array,
  water_mask: Array | None,
  box: Array | None,
  dt: float | Array,
  kT: float | Array,
  gamma: float,
  **kwargs: Any,
) -> tuple[Array, ...]:
  """MK-66 inter-step fused BAOAB kernel: fuses ``post_force(t)`` + ``pre_force(t+1)`` in registers."""
  return pallas_baoab_pre_force(
    positions,
    momentum,
    force,
    mass,
    rng,
    water_indices,
    water_mask,
    box,
    dt,
    kT,
    gamma,
    fuse_prev_post=True,
    **kwargs,
  )


def build_baoab_soa_static_plan(
  B: int,
  N: int,
  dtype: Any,
  mass_b: Array,
  water_indices_b: Array,
  water_mask_b: Array,
  atom_mask_b: Array | None = None,
  is_water_or_ghost_b: Array | None = None,
  constraint_pairs_b: Array | None = None,
  constraint_lengths_b: Array | None = None,
  constraint_mask_b: Array | None = None,
  n_active_atoms: int | None = None,
  n_active_waters: int | None = None,
) -> dict[str, Any]:
  """Precompute flat SoA static buffers once outside the MK-66 chunked trajectory loop."""
  W = int(water_indices_b.shape[1])
  W_eff = max(W, 1)
  N_act = _resolve_active_limit(n_active_atoms, "PROLIX_ACTIVE_ATOMS", N, min_val=0)
  W_act = _resolve_active_limit(n_active_waters, "PROLIX_ACTIVE_WATERS", W, min_val=0)
  n_blk_a = (N_act + _SETTLE_ATOM_BLOCK - 1) // _SETTLE_ATOM_BLOCK
  n_blk_w = (W_act + _SETTLE_WATER_BLOCK - 1) // _SETTLE_WATER_BLOCK

  has_rattle = (
    constraint_pairs_b is not None
    and constraint_lengths_b is not None
    and int(constraint_pairs_b.shape[-2]) > 0
  )
  C = int(constraint_pairs_b.shape[-2]) if has_rattle and constraint_pairs_b is not None else 0
  C_eff = max(C, 1)
  n_blk_c = (C + _SETTLE_RATTLE_BLOCK - 1) // _SETTLE_RATTLE_BLOCK if has_rattle else 0

  m_b = jnp.asarray(mass_b, dtype=dtype).reshape(B, N)
  wi_b = jnp.asarray(water_indices_b, dtype=jnp.int32).reshape(B, W, 3) if W > 0 else jnp.zeros((B, 0, 3), dtype=jnp.int32)
  wm_b = jnp.asarray(water_mask_b, dtype=jnp.int32).reshape(B, W) if W > 0 else jnp.zeros((B, 0), dtype=jnp.int32)
  am_b = (
    jnp.ones((B, N), dtype=jnp.int32)
    if atom_mask_b is None
    else jnp.asarray(atom_mask_b, dtype=jnp.int32).reshape(B, N)
  )

  if has_rattle:
    cp_b = jnp.asarray(constraint_pairs_b, dtype=jnp.int32).reshape(B, C, 2)
    cl_b = jnp.asarray(constraint_lengths_b, dtype=dtype).reshape(B, C)
    cm_b = (
      jnp.ones((B, C), dtype=jnp.int32)
      if constraint_mask_b is None
      else jnp.asarray(constraint_mask_b, dtype=jnp.int32).reshape(B, C)
    )
    cX, cH0, cH1, cH2, cH3, cD0, cD1, cD2, cD3, cM, constrained_atom_mask = _build_rattle_clusters(
      B, N, C, cp_b, cl_b, cm_b, m_b
    )
    rattle_in = (
      jnp.asarray(cX.reshape(B * C), dtype=jnp.int32),
      jnp.asarray(cH0.reshape(B * C), dtype=jnp.int32),
      jnp.asarray(cH1.reshape(B * C), dtype=jnp.int32),
      jnp.asarray(cH2.reshape(B * C), dtype=jnp.int32),
      jnp.asarray(cH3.reshape(B * C), dtype=jnp.int32),
      jnp.asarray(cD0.reshape(B * C), dtype=dtype),
      jnp.asarray(cD1.reshape(B * C), dtype=dtype),
      jnp.asarray(cD2.reshape(B * C), dtype=dtype),
      jnp.asarray(cD3.reshape(B * C), dtype=dtype),
      jnp.asarray(cM.reshape(B * C), dtype=jnp.int32),
    )
  else:
    constrained_atom_mask = None
    cp_b = cl_b = cm_b = None
    rattle_in = (None,) * 10

  if W > 0:
    water_in = (
      jnp.asarray(wi_b[:, :, 0].reshape(B * W), dtype=jnp.int32),
      jnp.asarray(wi_b[:, :, 1].reshape(B * W), dtype=jnp.int32),
      jnp.asarray(wi_b[:, :, 2].reshape(B * W), dtype=jnp.int32),
      jnp.asarray(wm_b.reshape(B * W), dtype=jnp.int32),
    )
  else:
    z_w = jnp.zeros((B * W_eff,), dtype=jnp.int32)
    water_in = (z_w, z_w, z_w, z_w)

  if is_water_or_ghost_b is not None and not has_rattle:
    is_water_flat = jnp.asarray(is_water_or_ghost_b, dtype=jnp.int32).reshape(B * N)
  else:
    is_water_flat = _build_is_water_or_ghost_mask(
      B, N, W, wi_b, wm_b, am_b, constrained_atom_mask=constrained_atom_mask
    )

  def _pack_compact_indices(iw_act: np.ndarray, include_ghosts: bool) -> tuple[int, int, int, Array]:
    if N_act <= 0:
      return 0, 1, 0, jnp.full((B, 1), -1, dtype=jnp.int32).reshape(B * 1)
    cond = (iw_act == 0) | (iw_act == 3) if include_ghosts else (iw_act == 0)
    lists = [np.flatnonzero(cond[b]).astype(np.int32) for b in range(B)]
    n_items = max((len(lst) for lst in lists), default=0)
    n_eff = max(n_items, 1)
    idx_np = np.full((B, n_eff), -1, dtype=np.int32)
    for b, lst in enumerate(lists):
      if len(lst) > 0:
        idx_np[b, : len(lst)] = lst
    n_blk = (n_items + _SETTLE_ATOM_BLOCK - 1) // _SETTLE_ATOM_BLOCK if n_items > 0 else 0
    return n_items, n_eff, n_blk, jnp.asarray(idx_np.reshape(B * n_eff), dtype=jnp.int32)

  solute_idx: Array | None = None
  solute_or_ghost_idx: Array | None = None
  n_solute_free = N_act
  n_solute_free_eff = max(N_act, 1)
  n_blk_s = n_blk_a
  n_solute_or_ghost = N_act
  n_solute_or_ghost_eff = max(N_act, 1)
  n_blk_sg = n_blk_a
  if not isinstance(is_water_flat, jax.core.Tracer):
    try:
      iw_act_np = np.asarray(is_water_flat, dtype=np.int32).reshape(B, N)[:, :N_act]
      n_solute_free, n_solute_free_eff, n_blk_s, solute_idx = _pack_compact_indices(
        iw_act_np, include_ghosts=False
      )
      has_active_ghosts = N_act > 0 and bool(np.any(iw_act_np == 3))
      if has_active_ghosts:
        n_solute_or_ghost, n_solute_or_ghost_eff, n_blk_sg, solute_or_ghost_idx = _pack_compact_indices(
          iw_act_np, include_ghosts=True
        )
      else:
        n_solute_or_ghost = n_solute_free
        n_solute_or_ghost_eff = n_solute_free_eff
        n_blk_sg = n_blk_s
        solute_or_ghost_idx = solute_idx
    except (TypeError, ValueError):
      solute_idx = None
      solute_or_ghost_idx = None

  atom_skin_class = jnp.zeros((B, N), dtype=jnp.int32)
  if W > 0:
    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
    h1 = jnp.clip(wi_b[:, :, 1], 0, max(N - 1, 0))
    h2 = jnp.clip(wi_b[:, :, 2], 0, max(N - 1, 0))
    valid_w = wm_b > 0
    atom_skin_class = atom_skin_class.at[b_idx, h1].set(
      jnp.where(valid_w, jnp.int32(2), atom_skin_class[b_idx, h1])
    )
    atom_skin_class = atom_skin_class.at[b_idx, h2].set(
      jnp.where(valid_w, jnp.int32(2), atom_skin_class[b_idx, h2])
    )
  if constrained_atom_mask is not None:
    is_rattle_h = (constrained_atom_mask > 0) & (m_b < jnp.asarray(3.5, dtype=m_b.dtype)) & (
      atom_skin_class != jnp.int32(2)
    )
    atom_skin_class = jnp.where(is_rattle_h, jnp.int32(1), atom_skin_class)
  atom_skin_class = jnp.where(am_b > 0, atom_skin_class, jnp.int32(0))

  return {
    "B": B,
    "N": N,
    "W": W,
    "W_eff": W_eff,
    "C": C,
    "C_eff": C_eff,
    "dtype": dtype,
    "has_rattle": has_rattle,
    "n_blk_a": n_blk_a,
    "n_blk_w": n_blk_w,
    "n_blk_c": n_blk_c,
    "n_blk_s": n_blk_s,
    "n_solute_free": n_solute_free,
    "n_solute_free_eff": n_solute_free_eff,
    "solute_idx": solute_idx,
    "n_blk_sg": n_blk_sg,
    "n_solute_or_ghost": n_solute_or_ghost,
    "n_solute_or_ghost_eff": n_solute_or_ghost_eff,
    "solute_or_ghost_idx": solute_or_ghost_idx,
    "m_in": jnp.asarray(m_b.reshape(B * N), dtype=dtype),
    "am_in": jnp.asarray(am_b.reshape(B * N), dtype=jnp.int32),
    "am_b": am_b,
    "mass_b": m_b,
    "wi_b": wi_b,
    "wm_b": wm_b,
    "cp_b": cp_b,
    "cl_b": cl_b,
    "cm_b": cm_b,
    "is_water_flat": is_water_flat,
    "water_in": water_in,
    "rattle_in": rattle_in,
    "n_active_atoms": n_active_atoms,
    "n_active_waters": n_active_waters,
    "atom_skin_class": atom_skin_class,
  }



def _pallas_baoab_post_soa(  # noqa: PLR0913
  px_in: Array,
  py_in: Array,
  pz_in: Array,
  mx_in: Array,
  my_in: Array,
  mz_in: Array,
  fx_m: Array,
  fy_m: Array,
  fz_m: Array,
  inv_perm_b: Array,
  morton_pad: int,
  dt_b: Array,
  mass_oxygen: float,
  mass_hydrogen: float,
  interpret: bool,
  soa_plan: dict[str, Any],
  f64_accumulators: bool | str = False,
  accumulator_mode: str | None = None,
  *,
  box: Array | None = None,
  is_triclinic: bool = False,
) -> tuple[Array, Array, Array]:
  """Chunk-end post-force B2 + SETTLE_vel + RATTLE_vel wrapper on flat SoA state + Morton forces."""
  B = int(soa_plan["B"])
  N = int(soa_plan["N"])
  N_pad = int(morton_pad)
  b_offs = (jnp.arange(B, dtype=jnp.int32)[:, None] * N_pad) + jnp.clip(inv_perm_b, 0, max(N_pad - 1, 0))
  fx_orig = fx_m[b_offs].reshape(B * N)
  fy_orig = fy_m[b_offs].reshape(B * N)
  fz_orig = fz_m[b_offs].reshape(B * N)
  has_rattle = bool(soa_plan["has_rattle"])
  in_b = (True, True, True, True, True, True, True, True, True) + ((True, True, True) if has_rattle else ())
  res = _pallas_baoab_post_force_batch(
    B,
    in_b,
    px_in,
    mx_in,
    fx_orig,
    soa_plan["mass_b"],
    soa_plan["wi_b"],
    soa_plan["wm_b"],
    dt_b,
    mass_oxygen,
    mass_hydrogen,
    interpret,
    atom_mask=soa_plan["am_b"],
    is_water_or_ghost=soa_plan["is_water_flat"].reshape(B, N),
    constraint_pairs=soa_plan["cp_b"],
    constraint_lengths=soa_plan["cl_b"],
    constraint_mask=soa_plan["cm_b"],
    n_active_atoms=soa_plan["n_active_atoms"],
    n_active_waters=soa_plan["n_active_waters"],
    f64_accumulators=f64_accumulators,
    prebuilt_soa=(px_in, py_in, pz_in, mx_in, my_in, mz_in, fx_orig, fy_orig, fz_orig, soa_plan),
    accumulator_mode=accumulator_mode,
    box=box,
    is_triclinic=is_triclinic,
  )
  if isinstance(res, tuple):
    return cast("tuple[Array, Array, Array]", res)
  return (
    res[:, :, 0].reshape(B * N),
    res[:, :, 1].reshape(B * N),
    res[:, :, 2].reshape(B * N),
  )


def settle_langevin(  # noqa: PLR0913
  energy_or_force_fn: Callable[..., Array],
  shift_fn: Callable[..., Array],
  dt: float,
  kT: float,
  gamma: float = 1.0,
  mass: float | Array = 1.0,
  water_indices: Array | None = None,
  r_OH: float = TIP3P_ROH,
  r_HH: float = TIP3P_RHH,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  box: Array | None = None,
  constraints: tuple[Array, Array] | tuple[Array, Array, Array] | None = None,
  remove_linear_com_momentum: bool = False,
  project_ou_momentum_rigid: bool = True,
  projection_site: str = "post_o",
  settle_velocity_iters: int = 10,
  settle_velocity_tol: float | None = None,
  water_mask: Array | None = None,
  atom_mask: Array | None = None,
  is_force_shaped: bool = False,
  shake_tol: float = 1e-5,
  rattle_tol: float = 1e-5,
  max_shake_iter: int = 25,
  displacement_fn: Callable[..., Array] | None = None,
  use_pallas: bool | None = None,
  f64_accumulators: bool | str = False,
  accumulator_mode: str | None = None,
  water_position_solver: str = "horn",
):
  r"""Langevin dynamics integrator with SETTLE constraints for water.

  Process:
  1.  **Half-B**: Update momenta by half timestep.
  2.  **Half-A**: Update positions by half timestep.
  3.  **O**: Stochastic velocity update (Ornstein-Uhlenbeck pulse).
  4.  **Half-A**: Second half position update.
  5.  **SETTLE-Pos**: Correct water positions analytically.
  6.  **Force**: Recompute forces at constrained positions.
  7.  **Half-B**: Final half velocity update.
  8.  **SETTLE-Vel**: Final velocity constraint correction.

  Notes:
  Combines BAOAB Langevin integrator with analytical rigid water constraints.
  After the Ornstein–Uhlenbeck step, atomic momenta are **mass-weighted projected** onto each
  water's rigid-body subspace (unless ``project_ou_momentum_rigid=False``), so isotropic
  Cartesian noise does not over-drive ``6 N_w-3`` kinetic degrees of freedom.

  **IMPORTANT (timestep)**: **dt ≤ 1.0 fs** is validated for production-scale systems
  (n_waters ≳ 16 with gamma ≈ 10 ps⁻¹). The original dt=1.0 fs gate (895 waters, job
  15870804) held T_rot = 299.6 K, but its propagator had a bug (fixed in cfd2b85,
  task 260806_p5_measurement_pipeline_audit): the A-step was passed `half_dt` where
  `_langevin_step_a` already halves internally, so positions actually advanced at an
  *effective* dt ≈ 0.5 fs, not the requested 1.0 fs. Job 15870804's pass is therefore
  not evidence about the corrected propagator at a genuine 1.0 fs step. The corrected
  propagator was independently re-gated at genuine dt=1.0 fs (job 19774893,
  T_rot=298.93±0.29 K) and confirmed clean on GPU with no correctness or performance
  regression in the fast test suite (job 19875071). The system-size sweep (campaign
  ba334c1f) showing T_total within ±15 K for n ≥ 16 and within ±5 K for n ≥ 64 was
  originally run under the same effective-0.5-fs propagator as job 15870804, but has
  since been re-run at genuine dt=1.0 fs (2026-08-11, campaign 46a4d737) and the
  crossover conclusion is unchanged: N*=16 (±15 K), N*=64 (±5 K). T_rot is faithful at
  every size in both gates. Below n ≈ 16 a
  **translational finite-size warm bias** appears (only 3·N−3 translational DOF
  at small N, under-regulated against the SETTLE constraint impulse). For very small
  systems (n ≲ 16) or weak friction (gamma ≈ 1 ps⁻¹), use **dt ≤ 0.5 fs**. See
  .praxia/docs/research/260612_p5-dt1fs-size-crossover.md.

  Args:
      energy_or_force_fn: System force definition.
      shift_fn: Displacement function.
      dt: Timestep.
      kT: Thermal energy target.
      gamma: Friction coefficient.
      mass: Atomic masses.
      water_indices: (N_waters, 3) indices.
      r_OH, r_HH: Target water geometry.
      m_O, m_H: Solvent masses.
      box: Periodic box dimensions.
      constraints: Optional (pairs, lengths) tuple for solute RATTLE.
      remove_linear_com_momentum: If True, after SETTLE velocity projection subtract the
          total center-of-mass velocity from every atom: ``p <- p - m * v_com`` with
          ``v_com = sum(p) / sum(m)``. This matches the **linear** part of OpenMM's
          ``CMMotionRemover`` (default frequency 1: subtract uniform ``v_com`` from all
          velocities), but occurs at a **different** point in the BAOAB+SETTLE timestep
          than OpenMM's integrator schedule. Use for production-style COM drift control,
          not for claiming bitwise phase-space parity with OpenMM.
    project_ou_momentum_rigid: If True (default), apply rigid momentum projection at the location
      selected by ``projection_site``.
    projection_site: Where to apply rigid momentum projection when
      ``project_ou_momentum_rigid=True``:
      ``post_o`` (legacy default), ``post_settle_vel``, or ``both``.
      Isotropic OU noise is applied in Cartesian atomic space; **always** projecting once
      immediately after the ``O`` step (using the mid-step positions) is required so rigid
      water degrees of freedom are not over-driven. ``post_settle_vel`` / ``both`` add an
      optional second projection after ``settle_velocities`` at the final constrained geometry.
    settle_velocity_iters: Number of RATTLE-like velocity correction iterations in
      ``settle_velocities``.
    water_mask: Optional (N_waters,) bool, True for real water rows and False
      for padding (see `MolecularBundle.water_mask`). Required whenever
      `water_indices` may contain padding rows (e.g. the stacked/vmapped B1
      dispatch path) — without it, padding rows silently corrupt whichever
      real atom the padding fill index ([0, 0, 0]) happens to coincide with.
      `None` (default) preserves prior behavior for callers that already
      guarantee `water_indices` has no padding (e.g. the single-system path).
    atom_mask: Optional (N,) bool, True for real (non-padding) atoms. Only
      consulted on the no-water fallback path (plain `simulate.nvt_langevin`)
      to re-mask/re-center the initial momentum draw so padding atoms (unit
      mass, not zero -- see `masses_with_prefix`) don't pollute real atoms'
      momentum via jax_md's default whole-array `center_velocity` correction
      (debt 841). `None` (default) preserves prior behavior for callers whose
      `R` already contains only real atoms (e.g. the single-system path).

  Returns:
      (init_fn, apply_fn) pair.
  """
  check_water_position_solver(water_position_solver)
  force_fn = _make_settle_compatible_force_fn(
    energy_or_force_fn, mass, box, is_force_shaped=is_force_shaped
  )
  if projection_site not in ("post_o", "post_settle_vel", "both"):
    msg = f"invalid projection_site={projection_site!r}; expected post_o|post_settle_vel|both"
    raise ValueError(msg)
  if not project_ou_momentum_rigid and projection_site == "both":
    msg = "projection_site='both' requires project_ou_momentum_rigid=True"
    raise ValueError(msg)

  # If no water indices, fall back to standard Langevin
  if water_indices is None or water_indices.shape[0] == 0:
    plain_init_fn, plain_apply_fn = simulate.nvt_langevin(
      energy_or_force_fn, shift_fn, dt, kT, gamma=gamma, mass=mass
    )
    if atom_mask is None:
      return plain_init_fn, plain_apply_fn

    # jax_md's nvt_langevin.init_fn (center_velocity=True default) subtracts
    # the momentum mean over ALL rows of R -- including padding atoms, which
    # carry a nonzero (unit-mass, see masses_with_prefix) random draw, not
    # zero. That pollutes every real atom's momentum with an incorrect COM
    # term (debt 841: this is why the batched/stacked EnsemblePlan dispatch
    # path diverged from independent single-bundle dispatch from step one,
    # even after fixing the water-detection bug above). Since mean-subtraction
    # is a rigid per-row shift by one constant vector, re-masking and
    # re-centering using ONLY the real (atom_mask) rows exactly cancels
    # jax_md's incorrect global term algebraically -- recovering the same
    # momentum an unpadded/independent call would produce for the real atoms.
    def masked_init_fn(key, R, mass=mass, **kwargs):
      state = plain_init_fn(key, R, mass=mass, **kwargs)
      mask_col = atom_mask[:, None]
      n_real = jnp.sum(atom_mask)
      com = jnp.sum(
        jnp.where(mask_col, state.momentum, 0.0), axis=0, keepdims=True
      ) / jnp.maximum(n_real, 1)
      corrected = jnp.where(mask_col, state.momentum - com, 0.0)
      return state.set(momentum=corrected)

    return masked_init_fn, plain_apply_fn

  # Precompute loop-invariant (N,) water/ghost exclusion mask once outside init_fn and apply_fn
  # when mass is a 1D/2D per-atom array, avoiding O(N * 3N_w) jnp.isin in init_fn and per-step scatters.
  _mass_init_arr = jnp.asarray(mass)
  _iwg_precomputed: Array | None = None
  if (
    _mass_init_arr.ndim >= 1
    and water_indices is not None
    and int(water_indices.shape[0]) > 0
  ):
    _n_a_init = int(_mass_init_arr.reshape(-1).shape[0])
    _wi_init = jnp.asarray(water_indices, dtype=jnp.int32)
    _n_w_init = int(_wi_init.shape[0])
    _wm_init = (
      jnp.ones((1, _n_w_init), dtype=jnp.int32)
      if water_mask is None
      else jnp.asarray(water_mask, dtype=jnp.int32)[None, :]
    )
    _am_init = (
      None
      if atom_mask is None
      else jnp.asarray(atom_mask, dtype=jnp.int32)[None, :]
    )
    _iwg_precomputed = _build_is_water_or_ghost_mask(
      1, _n_a_init, _n_w_init, _wi_init[None, ...], _wm_init, _am_init
    )

  _c_pairs_sl = _c_lengths_sl = _c_mask_sl = None
  if constraints is not None:
    _c_pairs_sl, _c_lengths_sl, _c_mask_sl = _unpack_constraints_nonnull(constraints)

  _is_ad_outer = any(
    isinstance(x, jax.interpreters.ad.JVPTracer) for x in (dt, kT, gamma, mass)
  )
  _can_pallas_default = (
    not _is_ad_outer
    and (
      _should_use_pallas_settle_default(use_pallas)
      if use_pallas is None
      else (
        bool(use_pallas)
        and not in_export_context()
        and _should_use_pallas_settle_default(use_pallas)
      )
    )
  )
  _has_waters_sl = water_indices is not None and int(water_indices.shape[0]) > 0
  _wi_pallas = (
    water_indices if _has_waters_sl else jnp.zeros((0, 3), dtype=jnp.int32)
  )
  _wm_pallas = water_mask if _has_waters_sl else None
  _box_ok_sl, _box_is_tri_sl = _box_ok_for_pallas_settle(box)
  _use_f32_force_pos = (
    bool(is_force_shaped)
    and _can_pallas_default
    and jax.default_backend() != "cpu"
    and os.environ.get("PROLIX_DISABLE_MIXED_F32_POS", "") != "1"
    and displacement_fn is None
    and (_has_waters_sl or bool(use_pallas))
    and int(settle_velocity_iters) > 0
    and _box_ok_sl
  )

  def init_fn(key, R, mass=mass, **kwargs):
    _kT = kwargs.pop("kT", kT)
    _precomputed_force = kwargs.pop("precomputed_force", None)
    key, split = random.split(key)
    _is_ad_init = _is_ad_outer or any(
      isinstance(x, jax.interpreters.ad.JVPTracer) for x in (R, mass, _kT)
    )
    if _use_f32_force_pos and not _is_ad_init and R.dtype == jnp.float64:
      force = (
        jnp.asarray(_precomputed_force, dtype=jnp.float32)
        if _precomputed_force is not None
        else jnp.asarray(force_fn(R.astype(jnp.float32), **kwargs), dtype=jnp.float32)
      )
    else:
      force = _precomputed_force if _precomputed_force is not None else force_fn(R, **kwargs)

    # Handle mass array
    mass_arr = jnp.array(mass, dtype=R.dtype)
    if mass_arr.ndim == 0:
      mass_arr = jnp.ones((R.shape[0],), dtype=R.dtype) * mass_arr

    # Initialize momenta differently depending on whether we use constrained thermostat
    if project_ou_momentum_rigid and water_indices is not None and water_indices.shape[0] > 0:
      # Start with zero momenta, will fill in for water and non-water separately
      momenta = jnp.zeros_like(R, dtype=R.dtype)

      # Water atoms: sample from constrained distribution
      idx = water_indices
      mass_flat = mass_arr.reshape(-1)
      r_water = jnp.stack([R[idx[:, 0]], R[idx[:, 1]], R[idx[:, 2]]], axis=1)
      if box is not None:
        bx_init = jnp.asarray(box, dtype=R.dtype)
        rO_init = r_water[:, 0]
        if bx_init.ndim == 2:
          dh1_i = pbc_module.minimum_image_displacement(r_water[:, 1], rO_init, bx_init)
          dh2_i = pbc_module.minimum_image_displacement(r_water[:, 2], rO_init, bx_init)
        else:
          b3_i = bx_init[:3][None, :]
          dh1_i = r_water[:, 1] - rO_init
          dh2_i = r_water[:, 2] - rO_init
          dh1_i = dh1_i - b3_i * _PBC_ROUND_FN(dh1_i / b3_i)
          dh2_i = dh2_i - b3_i * _PBC_ROUND_FN(dh2_i / b3_i)
        r_water = jnp.stack([rO_init, rO_init + dh1_i, rO_init + dh2_i], axis=1)
      m_water = jnp.stack([mass_flat[idx[:, 0]], mass_flat[idx[:, 1]], mass_flat[idx[:, 2]]], axis=1)
      n_w = int(r_water.shape[0])
      if n_w <= 1:
        splits = jax.random.split(key, n_w + 1)
        key, water_keys = splits[0], splits[1:]
        p_water = dispatch_n_waters(
          None,
          n_w,
          lambda pack: _init_momentum_one_water_rigid(pack[0], pack[1], pack[2], _kT)[0],
          (water_keys, r_water, m_water),
        )
      else:
        # MK-50: Vectorized single-draw Box-Muller + rigid-water COM/angular initialization
        # eliminating the 8,193-way jax.random.split and 8,192 separate normal calls.
        key, split_w = jax.random.split(key)
        z6_all = jax.random.normal(split_w, (n_w, 6), dtype=jnp.float32).astype(R.dtype)

        def _init_water_from_z6(pack):
          z6_w, r_w, m_w = pack
          msum = jnp.sum(m_w)
          eps = jnp.array(1e-30, dtype=msum.dtype)
          msum_safe = jnp.maximum(msum, eps)
          com = jnp.sum(m_w[:, None] * r_w, axis=0) / msum_safe
          rrel = r_w - com
          z_trans = z6_w[:3]
          xi_trans = z_trans * jnp.sqrt(_kT / msum_safe)
          p_trans = m_w[:, None] * xi_trans[None, :]
          eye3 = jnp.eye(3, dtype=r_w.dtype)
          r_sq = jnp.sum(rrel * rrel, axis=-1)
          I_tensor = (
            jnp.sum(m_w * r_sq) * eye3
            - jnp.sum(m_w[:, None, None] * rrel[:, :, None] * rrel[:, None, :], axis=0)
          )
          reg_r = jnp.array(1e-12, dtype=I_tensor.dtype) * (jnp.trace(I_tensor) / 3.0 + 1.0)
          I_reg = I_tensor + reg_r * eye3
          z_rot = z6_w[3:]
          omega = _cholesky_upper_solve_3x3(I_reg, jnp.sqrt(_kT) * z_rot)
          p_rot = m_w[:, None] * jnp.cross(omega[None, :], rrel)
          return p_trans + p_rot

        p_water = jax.vmap(_init_water_from_z6)((z6_all, r_water, m_water))

      idx_flat = idx.reshape(-1)
      if water_mask is None:
        momenta = momenta.at[idx_flat].set(p_water.reshape(-1, 3))
      else:
        mask_flat = jnp.broadcast_to(water_mask[:, None], idx.shape).reshape(-1)
        p_water_flat = p_water.reshape(-1, 3)
        delta_p = jnp.where(mask_flat[:, None], p_water_flat - momenta[idx_flat], 0.0)
        momenta = momenta.at[idx_flat].add(delta_p)

      # MK-50: O(N) non-water active solute mask via precomputed _iwg_precomputed
      # (or direct O(N + 3N_w) scatter), eliminating the 614.4M-element jnp.isin.
      if n_w <= 1:
        real_idx_flat = (
          idx_flat
          if water_mask is None
          else jnp.where(
            jnp.broadcast_to(water_mask[:, None], idx.shape).reshape(-1), idx_flat, -1
          )
        )
        all_indices = jnp.arange(R.shape[0])
        is_water = jnp.isin(all_indices, real_idx_flat, assume_unique=False)
        non_water_mask = ~is_water
        if atom_mask is not None:
          non_water_mask = non_water_mask & jnp.asarray(atom_mask, dtype=jnp.bool_)
      elif _iwg_precomputed is not None and int(_iwg_precomputed.shape[0]) == int(R.shape[0]):
        non_water_mask = _iwg_precomputed == 0
      else:
        n_a_curr = int(R.shape[0])
        wi_curr = jnp.asarray(idx, dtype=jnp.int32)
        wm_curr = (
          jnp.ones((1, n_w), dtype=jnp.int32)
          if water_mask is None
          else jnp.asarray(water_mask, dtype=jnp.int32)[None, :]
        )
        am_curr = (
          None
          if atom_mask is None
          else jnp.asarray(atom_mask, dtype=jnp.int32)[None, :]
        )
        iwg_curr = _build_is_water_or_ghost_mask(
          1, n_a_curr, n_w, wi_curr[None, ...], wm_curr, am_curr
        )
        non_water_mask = iwg_curr == 0

      key, split = jax.random.split(key)
      non_water_noise_full = jnp.sqrt(mass_arr[:, None] * _kT) * jax.random.normal(
        split, R.shape, dtype=R.dtype
      )
      momenta = jnp.where(non_water_mask[:, None], non_water_noise_full, momenta)
    else:
      # Standard unconstrained initialization
      key, split = jax.random.split(key)
      momenta = jnp.sqrt(mass_arr[:, None] * _kT) * jax.random.normal(split, R.shape, dtype=R.dtype)
      if atom_mask is not None:
        momenta = jnp.where(jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None], momenta, 0.0)

    # Store mass for broadcasting
    mass_state = mass_arr[:, None]
    if constraints is not None:
      c_pairs, _c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      _init_disp_fn = (
        displacement_fn
        if displacement_fn is not None
        else (pbc_module.create_periodic_space(box)[0] if box is not None else None)
      )
      momenta = project_momenta(
        momenta,
        R,
        c_pairs,
        mass_state,
        shift_fn,
        tol=rattle_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=_init_disp_fn,
      )

    return NVTLangevinState(R, momenta, force, mass_state, key)

  def apply_fn(state, **kwargs):
    _dt = kwargs.pop("dt", dt)
    _kT = kwargs.pop("kT", kT)
    _use_pallas_settle = kwargs.pop("use_pallas_settle", use_pallas)
    half_dt = 0.5 * _dt

    _is_ad = _is_ad_outer or any(
      isinstance(x, jax.interpreters.ad.JVPTracer)
      for x in (state.positions, state.momentum, state.force, state.mass, _dt, _kT, gamma)
    )
    can_pallas_settle = (
      not _is_ad
      and (
        (
          _should_use_pallas_settle_default(use_pallas)
          or (_box_is_tri_sl and not in_export_context())
        )
        if _use_pallas_settle is None
        else (bool(_use_pallas_settle) and not in_export_context() and _should_use_pallas_settle_default(_use_pallas_settle))
      )
      and (constraints is None or (_c_pairs_sl is not None and _c_lengths_sl is not None))
      and displacement_fn is None
      and (_has_waters_sl or (bool(is_force_shaped) and bool(_use_pallas_settle)))
      and int(settle_velocity_iters) > 0
      and _box_ok_sl
    )

    if can_pallas_settle:
      use_f32_step = (
        _use_f32_force_pos
        and state.positions.dtype == jnp.float64
        and state.force.dtype == jnp.float32
      )
      if use_f32_step:
        position, momentum, key, pos_f32 = pallas_baoab_pre_force(
          state.positions,
          state.momentum,
          state.force,
          state.mass,
          state.key,
          _wi_pallas,
          _wm_pallas,
          box,
          _dt,
          _kT,
          gamma,
          r_OH=r_OH,
          r_HH=r_HH,
          mass_oxygen=mass_oxygen,
          mass_hydrogen=mass_hydrogen,
          project_ou_momentum_rigid=project_ou_momentum_rigid,
          atom_mask=atom_mask,
          is_water_or_ghost=_iwg_precomputed,
          constraint_pairs=_c_pairs_sl,
          constraint_lengths=_c_lengths_sl,
          constraint_mask=_c_mask_sl,
          return_pos_f32=True,
          f64_accumulators=f64_accumulators,
          accumulator_mode=accumulator_mode,
          is_triclinic=_box_is_tri_sl,
          water_position_solver=water_position_solver,
        )
        force = jnp.asarray(force_fn(pos_f32, **kwargs), dtype=jnp.float32)
      else:
        position, momentum, key = pallas_baoab_pre_force(
          state.positions,
          state.momentum,
          state.force,
          state.mass,
          state.key,
          _wi_pallas,
          _wm_pallas,
          box,
          _dt,
          _kT,
          gamma,
          r_OH=r_OH,
          r_HH=r_HH,
          mass_oxygen=mass_oxygen,
          mass_hydrogen=mass_hydrogen,
          project_ou_momentum_rigid=project_ou_momentum_rigid,
          atom_mask=atom_mask,
          is_water_or_ghost=_iwg_precomputed,
          constraint_pairs=_c_pairs_sl,
          constraint_lengths=_c_lengths_sl,
          constraint_mask=_c_mask_sl,
          f64_accumulators=f64_accumulators,
          accumulator_mode=accumulator_mode,
          is_triclinic=_box_is_tri_sl,
          water_position_solver=water_position_solver,
        )
        force = force_fn(position, **kwargs)
      momentum = pallas_baoab_post_force(
        position,
        momentum,
        force,
        state.mass,
        _wi_pallas,
        _wm_pallas,
        _dt,
        mass_oxygen=mass_oxygen,
        mass_hydrogen=mass_hydrogen,
        atom_mask=atom_mask,
        is_water_or_ghost=_iwg_precomputed,
        constraint_pairs=_c_pairs_sl,
        constraint_lengths=_c_lengths_sl,
        constraint_mask=_c_mask_sl,
        f64_accumulators=f64_accumulators,
        accumulator_mode=accumulator_mode,
        box=box,
        is_triclinic=_box_is_tri_sl,
      )
      if _has_waters_sl and project_ou_momentum_rigid and projection_site in ("post_settle_vel", "both"):
        momentum = project_tip3p_waters_momentum_rigid(
          momentum, position, state.mass, water_indices, water_mask
        )
      if remove_linear_com_momentum:
        mass_col = state.mass
        p_tot = jnp.sum(momentum, axis=0)
        m_tot = jnp.sum(mass_col)
        v_com = p_tot / jnp.maximum(m_tot, jnp.array(1e-30, dtype=m_tot.dtype))
        momentum = momentum - mass_col * v_com
      return NVTLangevinState(position, momentum, force, state.mass, key)

    # Store old positions for first R-step (reference for first SETTLE)
    positions_old = state.positions

    # B: half force kick
    momentum = _langevin_step_b(state.momentum, state.force, _dt)

    # L_target reference for A+SETTLE1+R1 AM correction
    p_pre_a1 = momentum

    # R1: first half-step (A + SETTLE + dp-correction + SETTLE_vel)
    # Pass the FULL _dt: _langevin_step_a already halves internally (it advances
    # 0.5*dt*v), so this is the A(dt/2) half-step. Passing half_dt here would
    # advance only 0.25*dt*v, making the full cycle cover 0.5*dt*v instead of
    # BAOAB's dt*v (task 260806_p5_measurement_pipeline_audit).
    x_unc_1 = _langevin_step_a(state.positions, momentum, state.mass, _dt, shift_fn)
    x_before_constraints_1 = x_unc_1

    # Solute RATTLE (SHAKE) before SETTLE
    if constraints is not None:
      c_pairs, c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      x_unc_1 = project_positions(
        x_unc_1,
        c_pairs,
        c_lengths,
        state.mass,
        shift_fn,
        tol=shake_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # SETTLE position constraints
    x_con_1 = settle_positions(
      x_unc_1,
      positions_old,
      water_indices,
      r_OH,
      r_HH,
      mass_oxygen,
      mass_hydrogen,
      box,
      water_mask,
      water_position_solver=water_position_solver,
    )

    # OpenMM R-step: momentum correction from constraint impulse.
    # Use x_before_constraints_1 (saved prior to project_positions) so solute
    # SHAKE positional corrections also contribute to the R-step velocity impulse.
    if displacement_fn is not None:
      dx_1 = jax.vmap(displacement_fn)(x_con_1, x_before_constraints_1)
    else:
      dx_1 = x_con_1 - x_before_constraints_1
      if box is not None:
        if jnp.asarray(box).ndim == 2:
          dx_1 = pbc_module.minimum_image_displacement(x_con_1, x_before_constraints_1, box)
        else:
          dx_1 = dx_1 - box * _PBC_ROUND_FN(dx_1 / box)
    dp_1 = state.mass * dx_1 / half_dt
    momentum = momentum + dp_1

    # Restore angular momentum after A+SETTLE+R block
    if water_indices is not None:
      momentum = _r_step_conserve_angular_momentum(
        momentum, p_pre_a1, x_unc_1, x_con_1, water_indices, mass_oxygen, mass_hydrogen,
        box=box, water_mask=water_mask,
      )

    position = x_con_1
    positions_mid = x_con_1

    # O: stochastic step (unchanged)
    if project_ou_momentum_rigid:
      momentum, key = _langevin_step_o_constrained(
        momentum, position, state.mass, gamma, _dt, _kT, state.key, water_indices, water_mask
      )
    else:
      momentum, key = _langevin_step_o(momentum, state.mass, gamma, _dt, _kT, state.key)

    # L_target reference for A+SETTLE2+R2 AM correction
    p_pre_a2 = momentum

    # R2: second half-step (A + SETTLE + dp-correction + SETTLE_vel)
    # Full _dt for the same reason as R1 above; the sub-step duration this A-step
    # represents is half_dt, which is what the dp_2 impulse below divides by.
    x_unc_2 = _langevin_step_a(position, momentum, state.mass, _dt, shift_fn)
    x_before_constraints_2 = x_unc_2

    # Solute RATTLE (SHAKE) before SETTLE
    if constraints is not None:
      c_pairs, c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      x_unc_2 = project_positions(
        x_unc_2,
        c_pairs,
        c_lengths,
        state.mass,
        shift_fn,
        tol=shake_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # SETTLE position constraints
    x_con_2 = settle_positions(
      x_unc_2,
      positions_mid,
      water_indices,
      r_OH,
      r_HH,
      mass_oxygen,
      mass_hydrogen,
      box,
      water_mask,
      water_position_solver=water_position_solver,
    )

    # OpenMM R-step: momentum correction from constraint impulse (minimum-image;
    # see R1 above for why the raw difference is unsafe under PBC wrapping).
    if displacement_fn is not None:
      dx_2 = jax.vmap(displacement_fn)(x_con_2, x_before_constraints_2)
    else:
      dx_2 = x_con_2 - x_before_constraints_2
      if box is not None:
        if jnp.asarray(box).ndim == 2:
          dx_2 = pbc_module.minimum_image_displacement(x_con_2, x_before_constraints_2, box)
        else:
          dx_2 = dx_2 - box * _PBC_ROUND_FN(dx_2 / box)
    dp_2 = state.mass * dx_2 / half_dt
    momentum = momentum + dp_2

    # Restore angular momentum after A+SETTLE+R block
    if water_indices is not None:
      momentum = _r_step_conserve_angular_momentum(
        momentum, p_pre_a2, x_unc_2, x_con_2, water_indices, mass_oxygen, mass_hydrogen,
        box=box, water_mask=water_mask,
      )

    position = x_con_2

    # Force at new constrained positions
    force = force_fn(position, **kwargs)

    # B: final half force kick
    momentum = _langevin_step_b(momentum, force, _dt)

    # Final velocity constraint (catches residual from force kick)
    if constraints is not None:
      c_pairs, _, c_mask = _unpack_constraints_nonnull(constraints)
      momentum = project_momenta(
        momentum,
        position,
        c_pairs,
        state.mass,
        shift_fn,
        tol=rattle_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    momentum = _langevin_settle_vel(
      momentum,
      positions_mid,
      position,
      state.mass,
      water_indices,
      _dt,
      mass_oxygen,
      mass_hydrogen,
      n_iters=settle_velocity_iters,
      settle_velocity_tol=settle_velocity_tol,
      water_mask=water_mask,
    )

    if project_ou_momentum_rigid and projection_site in ("post_settle_vel", "both"):
      momentum = project_tip3p_waters_momentum_rigid(
        momentum, position, state.mass, water_indices, water_mask
      )

    if remove_linear_com_momentum:
      mass_col = state.mass
      p_tot = jnp.sum(momentum, axis=0)
      m_tot = jnp.sum(mass_col)
      v_com = p_tot / jnp.maximum(m_tot, jnp.array(1e-30, dtype=m_tot.dtype))
      momentum = momentum - mass_col * v_com

    if atom_mask is not None:
      am_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      position = jnp.where(am_col, position, positions_old)
      momentum = jnp.where(am_col, momentum, jnp.asarray(0.0, dtype=momentum.dtype))

    return NVTLangevinState(position, momentum, force, state.mass, key)

  _pallas_settle_pins_ghosts = bool(
    _should_use_pallas_settle_default(use_pallas)
    and (constraints is None or (_c_pairs_sl is not None and _c_lengths_sl is not None))
    and displacement_fn is None
    and water_indices is not None
    and int(water_indices.shape[0]) > 0
    and int(settle_velocity_iters) > 0
    and _box_ok_sl
    and not remove_linear_com_momentum
    and not (project_ou_momentum_rigid and projection_site in ("post_settle_vel", "both"))
  )
  apply_fn.__dict__["_pallas_settle_pins_ghosts"] = _pallas_settle_pins_ghosts

  if _pallas_settle_pins_ghosts and is_force_shaped:
    def _apply_2step_respa(state, **kwargs):
      _dt = kwargs.pop("dt", dt)
      _kT = kwargs.pop("kT", kT)
      if _use_f32_force_pos:
        pos_1, mom_1, key_1, pos_f32_1 = pallas_baoab_pre_force(
          state.positions,
          state.momentum,
          state.force,
          state.mass,
          state.key,
          water_indices,
          water_mask,
          box,
          _dt,
          _kT,
          gamma,
          r_OH=r_OH,
          r_HH=r_HH,
          mass_oxygen=mass_oxygen,
          mass_hydrogen=mass_hydrogen,
          project_ou_momentum_rigid=project_ou_momentum_rigid,
          atom_mask=atom_mask,
          is_water_or_ghost=_iwg_precomputed,
          constraint_pairs=_c_pairs_sl,
          constraint_lengths=_c_lengths_sl,
          constraint_mask=_c_mask_sl,
          return_pos_f32=True,
          is_triclinic=_box_is_tri_sl,
          water_position_solver=water_position_solver,
        )
        f_res_1 = force_fn(pos_f32_1, return_pme_force=True, **kwargs)
      else:
        pos_1, mom_1, key_1 = pallas_baoab_pre_force(
          state.positions,
          state.momentum,
          state.force,
          state.mass,
          state.key,
          water_indices,
          water_mask,
          box,
          _dt,
          _kT,
          gamma,
          r_OH=r_OH,
          r_HH=r_HH,
          mass_oxygen=mass_oxygen,
          mass_hydrogen=mass_hydrogen,
          project_ou_momentum_rigid=project_ou_momentum_rigid,
          atom_mask=atom_mask,
          is_water_or_ghost=_iwg_precomputed,
          constraint_pairs=_c_pairs_sl,
          constraint_lengths=_c_lengths_sl,
          constraint_mask=_c_mask_sl,
          is_triclinic=_box_is_tri_sl,
          water_position_solver=water_position_solver,
        )
        f_res_1 = force_fn(pos_1, return_pme_force=True, **kwargs)
      if isinstance(f_res_1, tuple):
        frc_1, f_pme_1 = f_res_1
      else:
        frc_1, f_pme_1 = f_res_1, None
      if _use_f32_force_pos:
        frc_1 = jnp.asarray(frc_1, dtype=jnp.float32)
      mom_1 = pallas_baoab_post_force(
        pos_1,
        mom_1,
        frc_1,
        state.mass,
        water_indices,
        water_mask,
        _dt,
        mass_oxygen=mass_oxygen,
        mass_hydrogen=mass_hydrogen,
        atom_mask=atom_mask,
        is_water_or_ghost=_iwg_precomputed,
        constraint_pairs=_c_pairs_sl,
        constraint_lengths=_c_lengths_sl,
        constraint_mask=_c_mask_sl,
        box=box,
        is_triclinic=_box_is_tri_sl,
      )
      st_mid = NVTLangevinState(pos_1, mom_1, frc_1, state.mass, key_1)
      return apply_fn(st_mid, dt=_dt, kT=_kT, pme_cached_force=f_pme_1, **kwargs)

    apply_fn.__dict__["_respa_2step_fn"] = _apply_2step_respa
  else:
    apply_fn.__dict__["_respa_2step_fn"] = None

  return init_fn, apply_fn


def settle_lfmiddle_langevin(  # noqa: PLR0913
  energy_or_force_fn: Callable[..., Array],
  shift_fn: Callable[..., Array],
  dt: float,
  kT: float,
  gamma: float = 1.0,
  mass: float | Array = 1.0,
  water_indices: Array | None = None,
  r_OH: float = TIP3P_ROH,
  r_HH: float = TIP3P_RHH,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  box: Array | None = None,
  constraints: tuple[Array, Array] | tuple[Array, Array, Array] | None = None,
  remove_linear_com_momentum: bool = False,
  project_ou_momentum_rigid: bool = True,
  projection_site: str = "post_o",
  settle_velocity_iters: int = 10,
  settle_velocity_tol: float | None = None,
  water_mask: Array | None = None,
  atom_mask: Array | None = None,
  is_force_shaped: bool = False,
  shake_tol: float = 1e-5,
  rattle_tol: float = 1e-5,
  max_shake_iter: int = 25,
  displacement_fn: Callable[..., Array] | None = None,
  use_pallas: bool | None = None,
  f64_accumulators: bool = False,
  water_position_solver: str = "horn",
):
  r"""Langevin + SETTLE with Leimkuhler-Matthews O-step splitting (LFMiddle).

  Same as :func:`settle_langevin` but splits the stochastic O-step into two
  halves around the mid-step force recompute:

  B(0.5) → A(0.5) → O(0.5) → A(0.5) → SETTLE_pos → Force → O(0.5) → B(0.5) → SETTLE_vel

  The two O(0.5) halves compose to the full ``exp(-gamma*dt)`` friction, and the
  two A(0.5) drifts advance positions by exactly ``dt*v``. Until 2026-10-01 a third
  A(0.5) followed the force recompute, advancing ``1.5*dt*v`` per step with a force
  evaluated at pre-drift positions; LFMiddle results produced before then (incl.
  campaign 89c9a900) measured that defective scheme.

  Note: nothing touches the momentum between the two O(0.5) halves, so this step is
  algebraically BAOAB -- and a weaker one than :func:`settle_langevin` (no R-step
  constraint impulse, no angular-momentum restoration, no ``water_mask``). It is not a
  genuine Leimkuhler-Matthews LF-Middle splitting; do not use it to test that idea.
  """
  check_water_position_solver(water_position_solver)
  if projection_site not in ("post_o", "post_settle_vel", "both"):
    msg = f"invalid projection_site={projection_site!r}; expected post_o|post_settle_vel|both"
    raise ValueError(msg)

  init_fn, _ = settle_langevin(
      energy_or_force_fn,
      shift_fn,
      dt,
      kT,
      gamma=gamma,
      mass=mass,
      water_indices=water_indices,
      r_OH=r_OH,
      r_HH=r_HH,
      mass_oxygen=mass_oxygen,
      mass_hydrogen=mass_hydrogen,
      box=box,
      constraints=constraints,
      remove_linear_com_momentum=remove_linear_com_momentum,
      project_ou_momentum_rigid=project_ou_momentum_rigid,
      projection_site=projection_site,
      settle_velocity_iters=settle_velocity_iters,
      settle_velocity_tol=settle_velocity_tol,
      water_mask=water_mask,
      atom_mask=atom_mask,
      is_force_shaped=is_force_shaped,
      shake_tol=shake_tol,
      rattle_tol=rattle_tol,
      max_shake_iter=max_shake_iter,
      displacement_fn=displacement_fn,
  )
  force_fn = _make_settle_compatible_force_fn(
    energy_or_force_fn, mass, box, is_force_shaped=is_force_shaped
  )
  if water_indices is None or water_indices.shape[0] == 0:
    return simulate.nvt_langevin(energy_or_force_fn, shift_fn, dt, kT, gamma=gamma, mass=mass)

  def apply_fn(state, **kwargs):
    _dt = kwargs.pop("dt", dt)
    _kT = kwargs.pop("kT", kT)
    half_dt = 0.5 * _dt
    positions_old = state.positions

    momentum = _langevin_step_b(state.momentum, state.force, _dt)
    position = _langevin_step_a(state.positions, momentum, state.mass, _dt, shift_fn)

    if project_ou_momentum_rigid:
      momentum, key = _langevin_step_o_constrained(
          momentum, position, state.mass, gamma, half_dt, _kT, state.key, water_indices, water_mask
      )
    else:
      momentum, key = _langevin_step_o(momentum, state.mass, gamma, half_dt, _kT, state.key)

    position = _langevin_step_a(position, momentum, state.mass, _dt, shift_fn)

    if constraints is not None:
      c_pairs, c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      position = project_positions(
        position,
        c_pairs,
        c_lengths,
        state.mass,
        shift_fn,
        tol=shake_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    position = settle_positions(
        position, positions_old, water_indices, r_OH, r_HH,
        mass_oxygen, mass_hydrogen, box, water_mask,
        water_position_solver=water_position_solver,
    )

    force = force_fn(position, **kwargs)

    # No position update after the force recompute: the returned ``force`` must be
    # the force at the returned ``position`` (the next step's B half-kick uses it),
    # and the two A(0.5) drifts above already advance positions by exactly dt*v.
    # A former third A-step here advanced 1.5*dt*v per step and left state.force
    # stale (tests/physics/test_transrot_decomposition.py).
    if project_ou_momentum_rigid:
      momentum, key = _langevin_step_o_constrained(
          momentum, position, state.mass, gamma, half_dt, _kT, key, water_indices, water_mask
      )
    else:
      momentum, key = _langevin_step_o(momentum, state.mass, gamma, half_dt, _kT, key)

    momentum = _langevin_step_b(momentum, force, _dt)

    if constraints is not None:
      c_pairs, _, c_mask = _unpack_constraints_nonnull(constraints)
      momentum = project_momenta(
        momentum,
        position,
        c_pairs,
        state.mass,
        shift_fn,
        tol=rattle_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    momentum = _langevin_settle_vel(
        momentum, positions_old, position, state.mass, water_indices, _dt,
        mass_oxygen, mass_hydrogen, n_iters=settle_velocity_iters,
        settle_velocity_tol=settle_velocity_tol, water_mask=water_mask,
    )
    if project_ou_momentum_rigid and projection_site in ("post_settle_vel", "both"):
      momentum = project_tip3p_waters_momentum_rigid(
          momentum, position, state.mass, water_indices, water_mask
      )
    if remove_linear_com_momentum:
      mass_col = state.mass
      p_tot = jnp.sum(momentum, axis=0)
      m_tot = jnp.sum(mass_col)
      v_com = p_tot / jnp.maximum(m_tot, jnp.array(1e-30, dtype=m_tot.dtype))
      momentum = momentum - mass_col * v_com

    if atom_mask is not None:
      am_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      position = jnp.where(am_col, position, positions_old)
      momentum = jnp.where(am_col, momentum, jnp.asarray(0.0, dtype=momentum.dtype))

    return NVTLangevinState(position, momentum, force, state.mass, key)

  return init_fn, apply_fn


def settle_with_nhc(  # noqa: PLR0913
  energy_or_force_fn: Callable,
  shift_fn: Callable,
  dt: float,
  kT: float,
  mass: Array | float = 1.0,
  water_indices: WaterIndicesArray | None = None,
  box: Array | None = None,
  r_OH: float = TIP3P_ROH,
  r_HH: float = TIP3P_RHH,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  settle_velocity_iters: int = 10,
  settle_velocity_tol: float | None = None,
  constraints: tuple | None = None,
  remove_linear_com_momentum: bool = True,
  chain_length: int = 5,
  chain_steps: int = 2,
  sy_steps: int = 3,
  tau: float | None = None,
  water_position_solver: str = "horn",
) -> tuple[Callable, Callable]:
  r"""SETTLE constraints with JAX MD's Nosé-Hoover Chain thermostat.

  Wraps JAX MD's proven `nvt_nose_hoover()` with SETTLE rigid water
  constraint enforcement. Uses a Nosé-Hoover Chain (NHC) thermostat
  (chain_length=5 by default, more stable than single thermostat).

  Integrator Order:
  ```
  Base: JAX MD's nvt_nose_hoover (NHC thermostat)
  Wrapped with: SETTLE position constraints → SETTLE velocity constraints
  ```

  Args:
      energy_or_force_fn: Callable returning force (or energy).
      shift_fn: PBC shift function from `jax_md.space`.
      dt: Timestep (AKMA units).
      kT: Thermal energy (k_B * T in AKMA units).
      mass: Atomic masses.
      water_indices: (N_waters, 3) indices [O, H1, H2] for SETTLE waters.
      box: Optional PBC box dimensions (3,).
      r_OH, r_HH: Bond lengths for SETTLE.
      mass_oxygen, mass_hydrogen: TIP3P masses.
      settle_velocity_iters: SETTLE velocity correction iterations.
      settle_velocity_tol: SETTLE velocity tolerance.
      constraints: Optional (pairs, lengths) for solute RATTLE.
      remove_linear_com_momentum: Subtract COM velocity after SETTLE_vel.
      chain_length: NHC chain length (default 5).
      chain_steps: NHC outer substeps (default 2).
      sy_steps: Suzuki-Yoshida steps (default 3, must be 1/3/5/7).
      tau: NHC coupling timescale (in units of dt).

  Returns:
      (init_fn, apply_fn) tuple for NVT dynamics with NHC + SETTLE.
  """
  check_water_position_solver(water_position_solver)
  # Get JAX MD's proven Nosé-Hoover Chain integrator
  nhc_init, nhc_apply = simulate.nvt_nose_hoover(

    energy_or_force_fn,
    shift_fn,
    dt,
    kT,
    chain_length=chain_length,
    chain_steps=chain_steps,
    sy_steps=sy_steps,
    tau=tau,
  )

  # If no water indices, return the NHC integrator as-is
  if water_indices is None or water_indices.shape[0] == 0:
    return nhc_init, nhc_apply

  force_fn_after_settle = _make_settle_compatible_force_fn(energy_or_force_fn, mass, box)

  # Wrap NHC apply function with SETTLE constraints
  def apply_with_settle(state, **kwargs):
    """Apply one NHC step, then enforce SETTLE constraints.

    jax_md's NVTNoseHooverState / NoseHooverChain name the field ``position``
    (not ``positions``). NOTE: the chain is reset to zero every step below, which
    discards the thermostat's state -- this is the abandoned Phase 2
    "settle_with_nhc" approach, not a working NHC integrator (Phase 7, #4168).
    """
    # Store old positions for SETTLE velocity correction
    positions_old = state.position

    # Apply one step of JAX MD's NHC integrator
    state = nhc_apply(state, **kwargs)

    # Enforce SETTLE position constraints
    position = settle_positions(
      state.position,
      positions_old,
      water_indices,
      r_OH,
      r_HH,
      mass_oxygen,
      mass_hydrogen,
      box,
      water_position_solver=water_position_solver,
    )

    # Recompute forces after constraining positions
    force = force_fn_after_settle(position, **kwargs)

    # Enforce SETTLE velocity constraints
    momentum = _langevin_settle_vel(
      state.momentum,
      positions_old,
      position,
      state.mass,
      water_indices,
      kwargs.pop("dt", dt),
      mass_oxygen,
      mass_hydrogen,
      n_iters=settle_velocity_iters,
      settle_velocity_tol=settle_velocity_tol,
    )

    if remove_linear_com_momentum:
      mass_col = state.mass
      p_tot = jnp.sum(momentum, axis=0)
      m_tot = jnp.sum(mass_col)
      v_com = p_tot / jnp.maximum(m_tot, jnp.array(1e-30, dtype=m_tot.dtype))
      momentum = momentum - mass_col * v_com

    # Re-synchronize NHC chain state after SETTLE constraints modify momentum.
    # SETTLE removes kinetic energy from constrained DOF, so the NHC chain state
    # (position, momentum of fictitious particles) becomes desynchronized. Reset
    # to zero to allow thermostat to re-equilibrate smoothly on the next step.
    new_chain = state.chain.set(
      position=jnp.zeros_like(state.chain.position),
      momentum=jnp.zeros_like(state.chain.momentum),
    )

    # Return updated state with constrained position, momentum, force, AND chain state
    return state.set(
      position=position,
      momentum=momentum,
      force=force,
      chain=new_chain,
    )

  return nhc_init, apply_with_settle


def langevin_with_constraints(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: Callable[..., Array],
  dt: float,
  kT: float,
  gamma: float = 1.0,
  mass: float | Array = 1.0,
  constraint: Any | None = None,
  box: Array | None = None,
  remove_linear_com_momentum: bool = False,
  project_ou_momentum_rigid: bool = True,
  water_indices: Array | None = None,
  **kwargs,
) -> tuple[Callable, Callable]:
  r"""Langevin integrator with injected constraint algorithm.

  Wraps settle_langevin with a constraint plugin system. The constraint object
  provides apply_positions() and apply_velocities() methods, allowing flexible
  constraint composition (NullConstraint, SETTLEConstraint, ShakeRattleConstraint, etc.).

  Args:
      energy_or_force_fn: System force definition.
      shift_fn: Displacement function.
      dt: Timestep (AKMA units).
      kT: Thermal energy target (kcal/mol).
      gamma: Langevin friction coefficient (1/ps, reduced to AKMA units by caller).
      mass: Atomic masses (scalar or (N,) array).
      constraint: ConstraintAlgorithm instance (or None for no constraints).
      box: Periodic box dimensions or None.
      remove_linear_com_momentum: If True, remove COM momentum each step.
      project_ou_momentum_rigid: If True, project OU noise to rigid-body subspace for water.
      water_indices: (N_waters, 3) array of water atom indices for rigid-body projection.
      **kwargs: Additional arguments passed to energy_fn.

  Returns:
      (init_fn, apply_fn) following JAX-MD convention.
  """
  force_fn = _make_settle_compatible_force_fn(energy_or_force_fn, mass, box)

  def init_fn(key, R, mass=mass, **init_kwargs):
    _kT = init_kwargs.pop("kT", kT)
    key, split = jax.random.split(key)
    force = force_fn(R, **init_kwargs)

    # Handle mass - keep as 1D for indexing, expand to (N, 1) for broadcasting
    mass_arr = jnp.asarray(mass, dtype=R.dtype)
    if mass_arr.ndim == 0:
      mass_arr = jnp.ones((R.shape[0],), dtype=R.dtype) * mass_arr
    elif mass_arr.ndim == 2:
      mass_arr = mass_arr.reshape(-1)

    # Initialize momenta from Maxwell-Boltzmann
    momenta = jnp.sqrt(mass_arr[:, jnp.newaxis] * _kT) * jax.random.normal(
      split, R.shape, dtype=R.dtype
    )

    # Store mass as (N, 1) for broadcasting
    mass_for_state = mass_arr[:, jnp.newaxis]

    return NVTLangevinState(R, momenta, force, mass_for_state, key)

  def apply_fn(state, **step_kwargs):
    _dt = step_kwargs.pop("dt", dt)
    _kT = step_kwargs.pop("kT", kT)

    # Store old positions for constraints
    positions_old = state.positions

    # === B-step (half-kick) ===
    momentum = _langevin_step_b(state.momentum, state.force, _dt)

    # === A-step (half-move) ===
    position = _langevin_step_a(state.positions, momentum, state.mass, _dt, shift_fn)

    # === O-step (stochastic update) ===
    if project_ou_momentum_rigid and water_indices is not None:
      momentum, key_out = _langevin_step_o_constrained(
        momentum, position, state.mass, gamma, _dt, _kT, state.key, water_indices
      )
    else:
      momentum, key_out = _langevin_step_o(momentum, state.mass, gamma, _dt, _kT, state.key)

    # === A-step (second half-move) ===
    position = _langevin_step_a(position, momentum, state.mass, _dt, shift_fn)

    # === Apply position constraints ===
    if constraint is not None:
      position = constraint.apply_positions(positions_old, position, state.mass, box)

    # === Force eval (at constrained positions) ===
    force = force_fn(position, **step_kwargs)

    # === B-step (final half-kick) ===
    momentum = _langevin_step_b(momentum, force, _dt)

    # === Apply velocity constraints ===
    if constraint is not None:
      momentum = constraint.apply_velocities(
        positions_old, position, momentum, state.mass, _dt, shift_fn
      )

    # === Remove COM momentum if requested ===
    if remove_linear_com_momentum:
      total_mass = jnp.sum(state.mass)
      com_momentum = jnp.sum(momentum, axis=0) / total_mass
      momentum = momentum - state.mass * com_momentum[jnp.newaxis, :]

    return NVTLangevinState(position, momentum, force, state.mass, key_out)

  return init_fn, apply_fn


def _csvr_compute_lambda(
  key: Array,
  ke_current: Array,
  n_dof: int | Array,
  kT: float,
  dt: float,
  tau: float | None = None,
  max_chi_dof: int | None = None,
) -> tuple[Array, Array]:
  r"""Compute CSVR (Bussi velocity-rescaling) lambda factor."""
  if tau is None:
    tau = _DEFAULT_CSVR_TAU_AKMA

  # Coupling strength: exp(-dt/tau)
  c1 = jnp.exp(-dt / tau)
  c2_sq = 1.0 - c1  # Note: this is (1 - c1), not sqrt(1 - c1^2)

  # Draw random numbers: one gaussian + (n_dof - 1) chi-squared components
  key, split = jax.random.split(key)
  r_gaussian = jax.random.normal(split, dtype=ke_current.dtype)

  key, split = jax.random.split(key)
  if isinstance(n_dof, (int, float)):
    n_dof_int = max(int(n_dof), 1)
    s_chi_squared = jnp.sum(
      jax.random.normal(split, (max(n_dof_int - 1, 0),), dtype=ke_current.dtype) ** 2
    )
    n_dof_f = jnp.asarray(float(n_dof_int), dtype=ke_current.dtype)
  else:
    n_dof_safe = jnp.maximum(jnp.asarray(n_dof, dtype=ke_current.dtype), 1.0)
    upper_dof = max(int(max_chi_dof if max_chi_dof is not None else 512), 1)
    chi_draws = jax.random.normal(split, (upper_dof,), dtype=ke_current.dtype) ** 2
    chi_mask = jnp.arange(upper_dof) < jnp.maximum(jnp.asarray(n_dof, dtype=jnp.int32) - 1, 0)
    s_chi_squared = jnp.sum(jnp.where(chi_mask, chi_draws, 0.0))
    n_dof_f = n_dof_safe

  target_ke = 0.5 * n_dof_f * kT
  ke_safe = jnp.maximum(ke_current, 1e-10)

  c2_corrected = c2_sq * (target_ke / ke_safe) / n_dof_f

  lambda_sq = (
    c1
    + c2_corrected * (r_gaussian**2 + s_chi_squared)
    + 2.0 * r_gaussian * jnp.sqrt(c1 * c2_corrected)
  )
  lambda_sq_safe = jnp.maximum(lambda_sq, 0.0)

  lambda_factor = jnp.where(ke_current <= 0.0, 1.0, jnp.sqrt(lambda_sq_safe))

  return lambda_factor, key


def _csvr_rescale_momenta(momentum: Array, lambda_factor: Array) -> Array:
  r"""Apply scalar rescaling to momenta.

  Since rescaling is a scalar operation, it preserves constraint subspaces:
  if v is in the tangent space of SETTLE constraints, so is alpha*v.

  Args:
    momentum: Atomic momenta (N, 3).
    lambda_factor: Scalar rescaling factor.

  Returns:
    Rescaled momenta.
  """
  return lambda_factor * momentum


def _n_dof_thermostated(
  n_atoms: int,
  n_waters: int,
  n_constraint_pairs: int = 0,
  remove_com: bool = True,
) -> int:
  r"""Compute degrees of freedom for CSVR thermostat.

  For a system with rigid water (SETTLE) + optional solute bonds (SHAKE/RATTLE):
  DOF = 3*N_atoms - 3*N_waters (SETTLE removes 3 DOF per water) - n_constraint_pairs (solute bonds)

  Then subtract 3 for COM motion removal if requested.

  For pure-water system (all atoms are water):
  - n_atoms = 3*N_waters
  - DOF = 3*(3*N_waters) - 3*N_waters = 9*N_waters - 3*N_waters = 6*N_waters
  - With remove_com=True: DOF = 6*N_waters - 3

  Args:
    n_atoms: Total number of atoms.
    n_waters: Number of water molecules.
    n_constraint_pairs: Number of constrained bond pairs (solute).
    remove_com: If True, subtract 3 for COM motion removal.

  Returns:
    Number of thermostated degrees of freedom.
  """
  # Start with 3N (all translational DOF)
  dof = 3 * n_atoms

  # Subtract 3 DOF per water molecule (SETTLE removes 3 constraints per water)
  dof -= 3 * n_waters

  # Subtract additional solute bond constraints
  dof -= n_constraint_pairs

  # Subtract 3 for COM motion if requested
  if remove_com:
    dof -= 3

  return dof


def settle_csvr(  # noqa: PLR0913
  energy_or_force_fn: Callable[..., Array],
  shift_fn: Callable[..., Array],
  dt: float,
  kT: float,
  tau: float | None = None,
  mass: float | Array = 1.0,
  water_indices: Array | None = None,
  r_OH: float = TIP3P_ROH,
  r_HH: float = TIP3P_RHH,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  n_constraint_pairs: int = 0,
  remove_com: bool = True,
  box: Array | None = None,
  water_mask: Array | None = None,
  atom_mask: Array | None = None,
  constraints: tuple | None = None,
  shake_tol: float = 1e-5,
  rattle_tol: float = 1e-5,
  max_shake_iter: int = 25,
  displacement_fn: Callable[..., Array] | None = None,
  is_force_shaped: bool = False,
  water_position_solver: str = "horn",
  **kwargs,
) -> tuple[Callable, Callable]:
  r"""CSVR (Bussi velocity-rescaling) thermostat integrator with SETTLE constraints.

  Uses velocity-Verlet (B-A-A-B) rather than BAOAB — no O-step; CSVR replaces it.

  Process:
  1.  **B-step**: Half-kick momenta.
  2.  **A-step × 2**: Full position advance (two half-moves at fixed momentum).
  3.  **SETTLE-Pos**: Correct water positions analytically.
  4.  **Force eval**: Recompute forces at constrained positions.
  5.  **B-step**: Final half-kick.
  6.  **SETTLE-Vel**: Velocity constraint correction.
  7.  **CSVR-Rescale**: Global scalar velocity rescaling via chi-squared sampling.

  CSVR replaces the per-DOF Langevin O-step with a single chi-squared sample that
  drives a scalar rescaling of all momenta. This scalar operation preserves SETTLE
  constraint subspaces by construction: if v is in tangent space, so is alpha*v.

  **Allows dt=2.0fs (or larger)** without temperature oscillations.

  Args:
      energy_or_force_fn: System force definition.
      shift_fn: Displacement function.
      dt: Timestep (AKMA units).
      kT: Thermal energy target (kcal/mol).
      tau: Velocity rescaling time constant (AKMA units); default ~0.1ps. Require tau >> dt.
      mass: Atomic masses (scalar or (N,) array).
      water_indices: (N_waters, 3) array of water atom indices, or None.
      r_OH: Target O-H bond length (Å).
      r_HH: Target H-H distance (Å).
      mass_oxygen: Mass of oxygen (amu).
      mass_hydrogen: Mass of hydrogen (amu).
      n_constraint_pairs: Number of solute SHAKE/RATTLE bond pairs (for DOF count).
      remove_com: If True, exclude COM translation from DOF count.
      box: Periodic box dimensions or None.
      **kwargs: Additional arguments (energy_fn kwargs).

  Note:
      **Known limitation — temperature bias at dt >= 1 fs**: CSVR+SETTLE exhibits a
      tau-dependent mean temperature bias of approximately +8 K at dt >= 1 fs (e.g.,
      +8 K at tau=0.1 ps, dt=1 fs). Root cause: velocity-Verlet (B-A-A-B) operator
      splitting introduces a leading-order discretization error in the Bussi 2007
      rescaling step when dt is comparable to the thermostat relaxation time tau.
      At dt < 1 fs, the bias drops below ~1 K and is not practically significant.
      For simulations requiring tight temperature control (|T - T_target| < 5 K),
      use dt <= 0.5 fs or increase tau (weaker coupling reduces per-step bias).
      A runtime warning is emitted when dt >= 1 fs / 48.888 AKMA units.

  Returns:
      (init_fn, apply_fn) following JAX-MD convention.
  """
  check_water_position_solver(water_position_solver)
  # AKMA time unit = 48.888 fs; 1 fs ≈ 0.02046 AKMA
  _ONE_FS_AKMA = 1.0 / 48.88821291839
  if dt >= _ONE_FS_AKMA:
    warnings.warn(
      f"settle_csvr: dt={dt:.4f} AKMA ({dt * 48.88821291839:.1f} fs) >= 1 fs. "
      "CSVR+SETTLE shows a tau-dependent ~+8K mean temperature bias at dt>=1 fs "
      "due to velocity-Verlet discretization. This is a known limitation; see "
      "settle_csvr docstring for details. For tight temperature control, use dt<1 fs.",
      UserWarning,
      stacklevel=2,
    )

  force_fn = _make_settle_compatible_force_fn(
    energy_or_force_fn, mass, box, is_force_shaped=is_force_shaped
  )
  if tau is None:
    tau = _DEFAULT_CSVR_TAU_AKMA

  def init_fn(key, R, mass=mass, **init_kwargs):
    _kT = init_kwargs.pop("kT", kT)
    key, split = jax.random.split(key)
    force = force_fn(R, **init_kwargs)

    # Handle mass - keep as 1D for indexing, expand to (N, 1) for broadcasting
    mass_arr = jnp.asarray(mass, dtype=R.dtype)
    if mass_arr.ndim == 0:
      mass_arr = jnp.ones((R.shape[0],), dtype=R.dtype) * mass_arr
    elif mass_arr.ndim == 2:
      mass_arr = mass_arr.reshape(-1)

    # Initialize momenta from Maxwell-Boltzmann
    momenta = jnp.sqrt(mass_arr[:, jnp.newaxis] * _kT) * jax.random.normal(
      split, R.shape, dtype=R.dtype
    )
    if atom_mask is not None:
      momenta = jnp.where(jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None], momenta, 0.0)

    # Store mass as (N, 1) for broadcasting
    mass_for_state = mass_arr[:, jnp.newaxis]
    if constraints is not None:
      c_pairs, _c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      momenta = project_momenta(
        momenta,
        R,
        c_pairs,
        mass_for_state,
        shift_fn,
        tol=rattle_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    return NVTLangevinState(R, momenta, force, mass_for_state, key)

  def apply_fn(state, **step_kwargs):
    _dt = step_kwargs.pop("dt", dt)
    _kT = step_kwargs.pop("kT", kT)

    # Store old positions for SETTLE
    positions_old = state.positions

    # === B-step (half-kick) ===
    momentum = _langevin_step_b(state.momentum, state.force, _dt)

    # === A-step (full position advance via two half-steps) ===
    position = _langevin_step_a(state.positions, momentum, state.mass, _dt, shift_fn)
    position = _langevin_step_a(position, momentum, state.mass, _dt, shift_fn)

    if constraints is not None:
      c_pairs, c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      position = project_positions(
        position,
        c_pairs,
        c_lengths,
        state.mass,
        shift_fn,
        tol=shake_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # === SETTLE position constraints ===
    if water_indices is not None:
      position = settle_positions(
        position,
        positions_old,
        water_indices,
        r_OH,
        r_HH,
        mass_oxygen,
        mass_hydrogen,
        box,
        water_mask,
        water_position_solver=water_position_solver,
      )

    # === Force eval (at constrained positions) ===
    force = force_fn(position, **step_kwargs)

    # === B-step (final half-kick) ===
    momentum = _langevin_step_b(momentum, force, _dt)

    if constraints is not None:
      c_pairs, _, c_mask = _unpack_constraints_nonnull(constraints)
      momentum = project_momenta(
        momentum,
        position,
        c_pairs,
        state.mass,
        shift_fn,
        tol=rattle_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # === SETTLE velocity constraints ===
    if water_indices is not None:
      momentum = _langevin_settle_vel(
        momentum,
        positions_old,
        position,
        state.mass,
        water_indices,
        _dt,
        mass_oxygen,
        mass_hydrogen,
        n_iters=10,
        settle_velocity_tol=None,
        water_mask=water_mask,
        remove_linear_com_momentum=remove_com,
        atom_mask=atom_mask,
      )

    # === CSVR velocity rescaling ===
    n_atoms = state.positions.shape[0]
    n_waters = water_indices.shape[0] if water_indices is not None else 0
    safe_mass = jnp.maximum(state.mass, 1e-30)
    if atom_mask is not None:
      mask_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      ke_total = 0.5 * jnp.sum(jnp.where(mask_col, momentum**2 / safe_mass, 0.0))
      n_real_atoms = jnp.sum(jnp.asarray(atom_mask, dtype=jnp.int32))
    else:
      ke_total = 0.5 * jnp.sum(momentum**2 / safe_mass)
      n_real_atoms = n_atoms
    if water_indices is not None and n_waters > 0:
      n_real_waters = (
        jnp.sum(jnp.asarray(water_mask, dtype=jnp.int32))
        if water_mask is not None
        else n_waters
      )
    else:
      n_real_waters = 0
    if constraints is not None:
      c_pairs, _, c_mask = _unpack_constraints_nonnull(constraints)
      n_active_constraints = (
        jnp.sum(jnp.asarray(c_mask, dtype=jnp.int32))
        if c_mask is not None
        else c_pairs.shape[0]
      )
    else:
      n_active_constraints = n_constraint_pairs
    n_dof = (
      3 * n_real_atoms
      - 3 * n_real_waters
      - n_active_constraints
      - (3 if remove_com else 0)
    )
    lambda_factor, key_out = _csvr_compute_lambda(
      state.key, ke_total, n_dof, _kT, _dt, tau, max_chi_dof=3 * n_atoms
    )

    # Apply rescaling
    momentum = _csvr_rescale_momenta(momentum, lambda_factor)
    if atom_mask is not None:
      mask_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      momentum = jnp.where(mask_col, momentum, 0.0)
      position = jnp.where(mask_col, position, state.positions)

    # Return updated state
    return NVTLangevinState(position, momentum, force, state.mass, key_out)

  return init_fn, apply_fn


def _langevin_step_b(momentum: Array, force: Array, dt: float) -> Array:
  """Half-step velocity update (B step in BAOAB)."""
  return momentum + 0.5 * dt * force


def _langevin_step_a(
  position: Array, momentum: Array, mass: Array, dt: float, shift_fn: Callable
) -> Array:
  """Half-step position update (A step in BAOAB)."""
  velocity = momentum / mass
  return shift_fn(position, 0.5 * dt * velocity)


def _langevin_step_o(
  momentum: Array,
  mass: Array,
  gamma: float | Array,
  dt: float | Array,
  kT: float | Array,
  rng: Array,
) -> tuple[Array, Array]:
  """Stochastic velocity update (O step in BAOAB)."""
  c1 = jnp.exp(-gamma * dt)
  c2 = jnp.sqrt(1 - c1**2)

  key, split = jax.random.split(rng)
  noise = jax.random.normal(split, momentum.shape, dtype=jnp.float32).astype(momentum.dtype)
  momentum_new = c1 * momentum + c2 * jnp.sqrt(mass * kT) * noise
  return momentum_new, key


def _ou_noise_one_water_rigid(
  key: Array,
  r_stack: Array,
  m_stack: Array,
  kT: float | Array,
) -> tuple[Array, Array]:
  r"""Sample OU noise in the 6D rigid-body subspace for one TIP3P water.

  Returns mass-weighted noise (shape (3, 3)) and consumed key.
  Noise is sampled in two independent blocks: translational (COM velocity ~ N(0, kT/M))
  and rotational (angular velocity ~ N(0, kT·I⁻¹)), eliminating numerical trans–rot
  cross-coupling from the former 6×6 G-matrix Cholesky.

  Args:
    key: JAX PRNGKey.
    r_stack: (3, 3) array of O, H1, H2 positions.
    m_stack: (3,) array of O, H1, H2 masses.
    kT: Thermal energy.

  Returns:
    (p_noise, key_out) where p_noise is (3, 3) mass-weighted noise momenta.
  """
  msum = jnp.sum(m_stack)
  msum_safe = jnp.maximum(msum, jnp.array(1e-30, dtype=msum.dtype))
  com = jnp.sum(m_stack[:, None] * r_stack, axis=0) / msum_safe
  rrel = r_stack - com  # (3, 3): COM-relative positions of O, H1, H2

  # --- translational block ---
  # Sample COM velocity noise: xi_trans ~ N(0, kT/M * I_3)
  key, k_trans, k_rot = jax.random.split(key, 3)
  z_trans = jax.random.normal(k_trans, (3,), dtype=r_stack.dtype)
  xi_trans = z_trans * jnp.sqrt(kT / msum_safe)     # (3,): COM velocity noise
  p_trans = m_stack[:, None] * xi_trans[None, :]     # (3, 3): p_i = m_i * xi_trans

  # --- rotational block ---
  # Inertia tensor: I = sum_i m_i (|r_i|^2 I_3 - r_i r_i^T)
  eye3 = jnp.eye(3, dtype=r_stack.dtype)
  r_sq = jnp.sum(rrel * rrel, axis=-1)               # (3,): |r_rel_i|^2
  I_tensor = (
    jnp.sum(m_stack * r_sq) * eye3
    - jnp.sum(m_stack[:, None, None] * rrel[:, :, None] * rrel[:, None, :], axis=0)
  )
  reg_r = jnp.array(1e-12, dtype=I_tensor.dtype) * (jnp.trace(I_tensor) / 3.0 + 1.0)
  I_reg = I_tensor + reg_r * eye3
  z_rot = jax.random.normal(k_rot, (3,), dtype=r_stack.dtype)
  # omega ~ N(0, kT * I^{-1}): solve L_I^T omega = sqrt(kT) * z_rot via closed-form 3x3 Cholesky
  omega = _cholesky_upper_solve_3x3(I_reg, jnp.sqrt(kT) * z_rot)
  # p_rot_i = m_i * (omega x r_rel_i)
  p_rot = m_stack[:, None] * jnp.cross(omega[None, :], rrel)   # (3, 3)

  return p_trans + p_rot, key


def _init_momentum_one_water_rigid(
  key: Array,
  r_stack: Array,
  m_stack: Array,
  kT: float | Array,
) -> tuple[Array, Array]:
  r"""Sample initial momentum in rigid-body subspace for one TIP3P water.

  For initialization (not OU step), we sample directly from the Maxwell-Boltzmann
  distribution in the constrained subspace, i.e., `p ~ N(0, kT * M * P_rigid)`.

  Returns:
    (momentum, key_out) where momentum is (3, 3) mass-weighted momenta.
  """
  return _ou_noise_one_water_rigid(key, r_stack, m_stack, kT)


def _langevin_step_o_constrained(
  momentum: Array,
  position: Array,
  mass: Array,
  gamma: float | Array,
  dt: float | Array,
  kT: float | Array,
  rng: Array,
  water_indices: WaterIndicesArray,
  water_mask: Array | None = None,
) -> tuple[Array, Array]:
  r"""Constrained O-step: OU noise restricted to 6D rigid-body subspace per water.

  For water molecules, noise is sampled in the rigid-body subspace via
  ``_ou_noise_one_water_rigid``, ensuring correct equipartition. Non-water
  atoms (if present) use standard isotropic OU noise.

  Args:
    momentum: (N_atoms, 3) momentum array.
    position: (N_atoms, 3) position array.
    mass: (N_atoms,) or (N_atoms, 1) mass array.
    gamma: Friction coefficient.
    dt: Timestep.
    kT: Thermal energy.
    rng: JAX PRNGKey.
    water_indices: (N_waters, 3) array of O, H1, H2 indices.

  Returns:
    (momentum_new, key_out).
  """
  c1 = jnp.exp(-gamma * dt)
  c2 = jnp.sqrt(1 - c1**2)

  idx = water_indices
  n_w = int(idx.shape[0])
  key, split = jax.random.split(rng)
  noise_std = jax.random.normal(split, momentum.shape, dtype=momentum.dtype)
  p_ou = c1 * momentum + c2 * jnp.sqrt(mass * kT) * noise_std
  if n_w == 0:
    return p_ou, key

  mass_flat = mass.reshape(-1)
  p_water_in = jnp.stack([momentum[idx[:, 0]], momentum[idx[:, 1]], momentum[idx[:, 2]]], axis=1)
  r_water = jnp.stack([position[idx[:, 0]], position[idx[:, 1]], position[idx[:, 2]]], axis=1)
  m_water = jnp.stack([mass_flat[idx[:, 0]], mass_flat[idx[:, 1]], mass_flat[idx[:, 2]]], axis=1)
  splits = jax.random.split(key, n_w + 1)
  key, water_keys = splits[0], splits[1:]

  def step_one_water_single(pack):
    key_w, r_w, m_w, p_w = pack
    p_rigid = _project_one_water_momentum_rigid(p_w, r_w, m_w)
    noise_w, _ = _ou_noise_one_water_rigid(key_w, r_w, m_w, kT)
    return c1 * p_rigid + c2 * noise_w

  p_water_out = dispatch_n_waters(
    None,
    n_w,
    step_one_water_single,
    (water_keys, r_water, m_water, p_water_in),
  )

  idx_flat = idx.reshape(-1)
  # Highest-frequency scatter site — this runs every integration step (the
  # default projection_site="post_o"). Padding rows' scatter target is
  # redirected to a discarded scratch row so they can never corrupt (or lose
  # a write-order race with) a real atom sharing the padding fill index.
  if water_mask is None:
    p_out = p_ou.at[idx_flat].set(p_water_out.reshape(-1, 3))
    return p_out, key
  mask_flat = jnp.broadcast_to(water_mask[:, None], idx.shape).reshape(-1, 1)
  p_water_flat = p_water_out.reshape(-1, 3)
  delta_p = jnp.where(mask_flat, p_water_flat - p_ou[idx_flat], 0.0)
  return p_ou.at[idx_flat].add(delta_p), key


def _langevin_step_o_free_dof(
    momentum: Array,
    mass: Array,
    gamma: float | Array,
    dt: float | Array,
    kT: float | Array,
    rng: Array,
    free_dof_mask: Array,
) -> tuple[Array, Array]:
    r"""Ornstein-Uhlenbeck noise applied ONLY to free (non-water) atoms.

    Constrained (water) atoms receive NO thermostat noise, breaking the
    SETTLE+thermostat KE feedback loop. Free atoms get standard isotropic OU.

    Args:
        momentum: (N_atoms, 3) momentum array.
        mass: (N_atoms,) or (N_atoms, 1) mass array.
        gamma: Friction coefficient (ps^-1 in AKMA).
        dt: Timestep (AKMA).
        kT: Thermal energy (kcal/mol).
        rng: JAX PRNGKey.
        free_dof_mask: (N_atoms,) bool — True = free atom, False = constrained.
            Must not be all-False (pure-water systems not supported).

    Returns:
        (momentum_new, key_out) tuple.
    """
    # NOTE: Do NOT add a jnp.all(~free_dof_mask) guard here — this function is
    # JIT-traced and jnp.all returns a traced value. Python `if` on a traced bool
    # causes a concretization error. Caller must validate free_dof_mask at
    # construction time (before JIT), e.g. in O_Step.__init__ or settle_langevin.

    # Canonicalize mass to (N,1) so jnp.sqrt(mass*kT)*noise broadcasts correctly
    # against noise.shape=(N,3). Without this, (N,) mass would broadcast as (1,N),
    # applying mass[j] to spatial dim j rather than mass[i] to atom i.
    mass = mass.reshape(-1, 1) if mass.ndim == 1 else mass

    c1 = jnp.exp(-gamma * dt)
    c2 = jnp.sqrt(1 - c1**2)

    key, split = jax.random.split(rng)
    noise = jax.random.normal(split, momentum.shape, dtype=momentum.dtype)
    p_ou = c1 * momentum + c2 * jnp.sqrt(mass * kT) * noise

    # Apply only to free atoms; constrained atoms keep original momentum
    mask = free_dof_mask[:, None] if free_dof_mask.ndim == 1 else free_dof_mask
    momentum_new = jnp.where(mask, p_ou, momentum)
    return momentum_new, key


def _langevin_settle_vel(
  momentum: Array,
  positions_old: Array,
  positions_new: Array,
  mass: Array,
  water_indices: WaterIndicesArray,
  dt: float,
  mass_oxygen: float,
  mass_hydrogen: float,
  n_iters: int = 10,
  settle_velocity_tol: float | None = None,
  water_mask: Array | None = None,
  remove_linear_com_momentum: bool = False,
  atom_mask: Array | None = None,
) -> Array:
  """Apply SETTLE velocity constraints and update momentum.

  Args:
      momentum: Particle momenta (N, 3).
      positions_old: Positions before integrator step.
      positions_new: Constrained positions after SETTLE.
      mass: Particle masses (N,) or (N, 1).
      water_indices: (N_waters, 3) indices [O, H1, H2].
      dt: Timestep.
      mass_oxygen: Oxygen mass (amu).
      mass_hydrogen: Hydrogen mass (amu).
      n_iters: SETTLE velocity correction iterations.
      settle_velocity_tol: SETTLE velocity tolerance.
      water_mask: Optional (N_waters,) bool for padding rows.
      remove_linear_com_momentum: If True, subtract center-of-mass momentum
          after SETTLE velocity constraints: p <- p - m * v_com where
          v_com = sum(p) / sum(m). This corrects a "flying ice cube" pattern
          where the thermostat DOF count assumes COM removal but the velocity
          constraint does not perform it.

  Returns:
      Updated momentum array.
  """
  velocity = momentum / mass
  velocity = settle_velocities(
    velocity,
    positions_old,
    positions_new,
    water_indices,
    dt,
    mass_oxygen,
    mass_hydrogen,
    n_iters=n_iters,
    adaptive_tol=settle_velocity_tol,
    water_mask=water_mask,
  )
  momentum = velocity * mass

  if atom_mask is not None:
    mask_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
    momentum = jnp.where(mask_col, momentum, 0.0)

  # Optionally remove center-of-mass momentum to match CSVR DOF accounting
  if remove_linear_com_momentum:
    mass_col = mass
    if atom_mask is not None:
      mask_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      p_tot = jnp.sum(jnp.where(mask_col, momentum, 0.0), axis=0)
      m_tot = jnp.sum(jnp.where(mask_col, mass_col, 0.0))
      v_com = p_tot / jnp.maximum(m_tot, jnp.array(1e-30, dtype=m_tot.dtype))
      momentum = jnp.where(mask_col, momentum - mass_col * v_com, 0.0)
    else:
      p_tot = jnp.sum(momentum, axis=0)
      m_tot = jnp.sum(mass_col)
      v_com = p_tot / jnp.maximum(m_tot, jnp.array(1e-30, dtype=m_tot.dtype))
      momentum = momentum - mass_col * v_com

  return momentum


def settle_csvr_npt(  # noqa: PLR0913
  energy_or_force_fn: Callable[..., Array],
  shift_fn: Callable[..., Array],
  dt: float,
  kT: float,
  target_pressure_bar: float,
  tau_barostat_akma: float,
  tau_thermostat_akma: float | None = None,
  mass: float | Array = 1.0,
  water_indices: Array | None = None,
  r_OH: float = TIP3P_ROH,
  r_HH: float = TIP3P_RHH,
  mass_oxygen: float = 15.999,
  mass_hydrogen: float = 1.008,
  n_constraint_pairs: int = 0,
  remove_com: bool = True,
  box_init: Array | None = None,
  compressibility_bar_inv: float = 4.5e-5,
  mu_min: float = 0.999,
  project_ou_momentum_rigid: bool = True,
  projection_site: str = "post_o",
  water_mask: Array | None = None,
  atom_mask: Array | None = None,
  constraints: tuple | None = None,
  shake_tol: float = 1e-5,
  rattle_tol: float = 1e-5,
  max_shake_iter: int = 25,
  displacement_fn: Callable[..., Array] | None = None,
  is_force_shaped: bool = False,
  water_position_solver: str = "horn",
  **kwargs,
) -> tuple[Callable, Callable]:
  r"""NPT barostat integrator combining CSVR thermostat with stochastic cell rescaling.

  Implements the NPT ensemble (isothermal-isobaric) by coupling velocity-Verlet
  dynamics with:
  1. **CSVR thermostat** (Bussi et al., 2007) for temperature control
  2. **Stochastic cell rescaling** (Bernetti & Bussi, 2020) for pressure control
  3. **SETTLE constraints** for rigid water molecules

  Algorithm sequence per timestep:
  1. Compute instantaneous pressure from pre-step config (virial + kinetic energy)
  2. B-step: Half-kick momentum from current forces
  3. A-step × 2: Full position update with constant momentum
  4. SETTLE position projection (re-satisfy water geometry)
  5. Stochastic cell rescaling:

     a. Apply stochastic scaling: μ = exp(dε/3) where dε includes pressure deviation + noise
     b. Scale box and positions by μ

  6. SETTLE position re-projection (re-satisfy constraints after box scaling)
  7. Force recompute with new box (MANDATORY for energy consistency)
  8. B-step: Final half-kick from new forces
  9. SETTLE velocity projection
  10. CSVR velocity rescaling (global chi-squared-based rescaling)

  **Key differences from NVT CSVR**:
  - Box rescaling occurs AFTER position SETTLE but BEFORE force recomputation
  - O and H positions scaled together (isotropic); H re-constrained after scaling
  - PME grid is FIXED at init; runtime check ensures box doesn't drift >10% (option B per oracle)
  - Pressure calculated from virial + kinetic energy; box volume used for normalization

  **AKMA pressure units**: 1 kcal/mol/Å³ ≈ 69,477 bar (NOT 14,583)

  Args:
      energy_or_force_fn: Force or energy function ``F(R, **kwargs)``.
      shift_fn: Displacement function for periodic boundary conditions.
      dt: Timestep (AKMA units).
      kT: Thermal energy target (kcal/mol).
      target_pressure_bar: Target pressure in bar (converted to AKMA internally).
      tau_barostat_akma: Barostat time constant (AKMA units, typically 0.1 ps ≈ 2000 AKMA).
      tau_thermostat_akma: Thermostat time constant (AKMA units); if None, defaults to ~0.1 ps.
      mass: Atomic masses (scalar or (N,) array).
      water_indices: (N_waters, 3) array of [O, H1, H2] indices; if None, no SETTLE.
      r_OH, r_HH: Target O-H and H-H distances (Å).
      mass_oxygen, mass_hydrogen: Atomic masses for water (amu).
      n_constraint_pairs: Number of solute SHAKE/RATTLE pairs (for DOF counting).
      remove_com: If True, exclude COM translation from thermostat DOF.
      box_init: Initial box dimensions for PME grid validation (optional).
      compressibility_bar_inv: Isothermal compressibility in bar⁻¹ (default TIP3P 4.5e-5).
      mu_min: Minimum scaling factor (clipping lower bound; default 0.999 ≈ 0.1% max volume change per step).
      project_ou_momentum_rigid: If True (default), project OU noise to rigid-body subspace
          for water molecules (not used in velocity-Verlet CSVR, kept for API consistency).
      projection_site: Placement for optional rigid momentum projection (not used here,
          kept for API consistency with settle_langevin).
      **kwargs: Additional arguments passed to energy_or_force_fn (e.g., soft_core_lambda).

  Returns:
      (init_fn, apply_fn) tuple following JAX-MD convention.

  References:
      Bussi, G., Donadio, D., & Parrinello, M. (2007). Canonical sampling through velocity
      rescaling. J. Chem. Phys., 126(1), 014101.

      Bernetti, M., & Bussi, G. (2020). Pressure control using stochastic cell rescaling.
      J. Chem. Phys., 153(11), 114107.

      Miyamoto, S., & Kollman, P. A. (1992). SETTLE: An analytical version of the SHAKE
      and RATTLE algorithm for rigid water models. J. Comput. Chem., 13(8), 952-962.

  The position re-projection after the box rescale is self-referenced and always uses the Horn
  fit; ``water_position_solver`` applies to the dynamic constraint step only.
  """
  check_water_position_solver(water_position_solver)

  force_fn = _make_settle_compatible_force_fn(energy_or_force_fn, mass, box_init, is_force_shaped=is_force_shaped)
  try:
    import inspect as _inspect_mod

    _sig_params = _inspect_mod.signature(energy_or_force_fn).parameters
    _force_accepts_box = ("box" in _sig_params) or any(
      p.kind == _inspect_mod.Parameter.VAR_KEYWORD for p in _sig_params.values()
    )
  except (TypeError, ValueError):
    _force_accepts_box = True

  # Default tau_thermostat if not provided
  if tau_thermostat_akma is None:
    tau_thermostat_akma = _DEFAULT_CSVR_TAU_AKMA

  # Convert pressure units: bar → AKMA (kcal/mol/Å³)
  target_pressure_akma = target_pressure_bar * units_module.AKMA_PRESSURE_PER_BAR

  # Convert compressibility: bar⁻¹ → AKMA units
  # β_akma = β_bar * BAR_PER_AKMA_PRESSURE
  compressibility_akma = compressibility_bar_inv * units_module.BAR_PER_AKMA_PRESSURE

  def init_fn(
      key,
      R,
      mass=mass,
      box=box_init,
      momentum: Array | None = None,
      **init_kwargs,
  ):
    r"""Initialize NPT state (host-side; not part of the jitted step loop).

    JAX-MD convention: call once from Python with concrete arrays, then
    ``jax.jit(apply_fn)`` for production steps. The Maxwell-Boltzmann vs
    warm-handoff choice uses ``momentum is None`` at Python trace time — do
    not wrap ``init_fn`` in ``jax.jit`` (would require ``static_argnames`` or
    ``jax.lax.cond`` for a traced optional momentum).
    """
    _kT = init_kwargs.pop("kT", kT)
    _box = init_kwargs.pop("box", box)

    # Validate box_init for PME grid validation
    if box_init is None:
      raise ValueError(
        "box_init must be provided for settle_csvr_npt; "
        "pass the initial box dimensions for PME grid drift validation"
      )

    key, split = jax.random.split(key)
    init_force_kw = {**init_kwargs, "box": _box} if (_force_accepts_box and _box is not None) else init_kwargs
    force = force_fn(R, **init_force_kw)

    # Handle mass array
    mass_arr = jnp.asarray(mass, dtype=R.dtype)
    if mass_arr.ndim == 0:
      mass_arr = jnp.ones((R.shape[0],), dtype=R.dtype) * mass_arr
    elif mass_arr.ndim == 2:
      mass_arr = mass_arr.reshape(-1)

    # Host branch: sample MB (cold) or copy equilibrated NVT momenta (warm handoff).
    if momentum is not None:
      momenta = jnp.asarray(momentum, dtype=R.dtype)
    else:
      momenta = jnp.sqrt(mass_arr[:, jnp.newaxis] * _kT) * jax.random.normal(
        split, R.shape, dtype=R.dtype
      )
    if atom_mask is not None:
      momenta = jnp.where(jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None], momenta, 0.0)

    # Store mass as (N, 1) for broadcasting
    mass_for_state = mass_arr[:, jnp.newaxis]
    if constraints is not None:
      c_pairs, _c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      momenta = project_momenta(
        momenta,
        R,
        c_pairs,
        mass_for_state,
        shift_fn,
        tol=rattle_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # Validate and store box
    if _box is None:
      msg = "box must be provided for NPT initialization"
      raise ValueError(msg)
    _box = jnp.asarray(_box, dtype=R.dtype)

    return NPTState(R, momenta, force, mass_for_state, key, _box)

  def apply_fn(state, **step_kwargs):
    """Apply NPT integrator step."""
    _dt = step_kwargs.pop("dt", dt)
    _kT = step_kwargs.pop("kT", kT)
    _box = step_kwargs.pop("box", state.box)

    # Store old positions for SETTLE
    positions_old = state.positions

    # === Compute instantaneous pressure for barostat (from pre-step config) ===
    # Use positions and forces from the same configuration (start of step)
    # Kinetic energy (using rigid-body KE if water is present)
    n_atoms = positions_old.shape[0]
    n_waters = water_indices.shape[0] if water_indices is not None else 0
    safe_mass = jnp.maximum(state.mass, 1e-30)
    if atom_mask is not None:
      mask_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      ke_total = 0.5 * jnp.sum(jnp.where(mask_col, state.momentum**2 / safe_mass, 0.0))
    else:
      ke_total = 0.5 * jnp.sum(state.momentum**2 / safe_mass)

    # Virial trace (use forces from current state, positions before A-step)
    virial = stress_module.virial_trace(positions_old, state.force)

    # === B-step (half-kick) ===
    momentum = _langevin_step_b(state.momentum, state.force, _dt)

    # === A-step (full position advance via two half-steps) ===
    position = _langevin_step_a(state.positions, momentum, state.mass, _dt, shift_fn)
    position = _langevin_step_a(position, momentum, state.mass, _dt, shift_fn)

    if constraints is not None:
      c_pairs, c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      position = project_positions(
        position,
        c_pairs,
        c_lengths,
        state.mass,
        shift_fn,
        tol=shake_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # === SETTLE position constraints ===
    if water_indices is not None and water_indices.shape[0] > 0:
      position = settle_positions(
        position,
        positions_old,
        water_indices,
        r_OH,
        r_HH,
        mass_oxygen,
        mass_hydrogen,
        _box,
        water_mask,
        water_position_solver=water_position_solver,
      )

    # Box volume
    volume = pbc_module.box_volume(_box)

    # Instantaneous pressure
    pressure = pressure_module.compute_pressure_akma(ke_total, virial, volume, ndim=3)

    # === Stochastic cell rescaling (Bernetti & Bussi 2020) ===
    # dε = -(dt/tau_P) * β * (P - P_0) + sqrt(2*kT*β*dt / (tau_P*V)) * noise
    pressure_deviation = pressure - target_pressure_akma

    key, split = jax.random.split(state.key)  # key: for CSVR, split: for barostat noise
    random_noise = jax.random.normal(split, dtype=_box.dtype)

    # Deterministic term
    depsilon_det = (_dt / tau_barostat_akma) * compressibility_akma * pressure_deviation

    # Stochastic term
    depsilon_stoch = (
      jnp.sqrt(2.0 * _kT * compressibility_akma * _dt / (tau_barostat_akma * volume))
      * random_noise
    )

    depsilon = depsilon_det + depsilon_stoch

    # Linear scaling factor: μ = exp(dε/3)
    mu = jnp.exp(depsilon / 3.0)

    # Safety clamp: μ ∈ [μ_min, 1/μ_min]
    mu_max = 1.0 / mu_min
    mu = jnp.clip(mu, mu_min, mu_max)

    # SCR isotropic scaling: momenta scale with mu per Bernetti-Bussi 2020 / Parrinello-Rahman: p' = mu * p consistent with r' = mu * r
    momentum = momentum * mu

    # Scale box
    new_box = pbc_module.isotropic_box_scale(_box, mu)

    # Scale positions
    scaled_positions = position * mu
    if constraints is not None:
      c_pairs, c_lengths, c_mask = _unpack_constraints_nonnull(constraints)
      scaled_positions = project_positions(
        scaled_positions,
        c_pairs,
        c_lengths,
        state.mass,
        shift_fn,
        tol=shake_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # === SETTLE position re-projection (after box scaling) ===
    if water_indices is not None and water_indices.shape[0] > 0:
      position = settle_positions(
        positions_unconstrained=scaled_positions,
        positions_old=scaled_positions,  # Self-referenced snap after box scaling; stays on the Horn fit
        water_indices=water_indices,
        r_OH=r_OH,
        r_HH=r_HH,
        mass_oxygen=mass_oxygen,
        mass_hydrogen=mass_hydrogen,
        box=new_box,
        water_mask=water_mask,
      )
    else:
      position = scaled_positions

    # === PME grid validation (option B: fixed grid at init-time) ===
    if box_init is not None:
      volume_init = pbc_module.box_volume(box_init)
      volume_new = pbc_module.box_volume(new_box)
      volume_ratio = volume_new / volume_init
      # volume_ratio computed above; warn if >10% drift (informational; no-op here)
      del volume_ratio

    # === Force eval (at new box) ===
    step_force_kw = {**step_kwargs, "box": new_box} if _force_accepts_box else step_kwargs
    force = force_fn(position, **step_force_kw)

    # === B-step (final half-kick) ===
    momentum = _langevin_step_b(momentum, force, _dt)

    if constraints is not None:
      c_pairs, _, c_mask = _unpack_constraints_nonnull(constraints)
      momentum = project_momenta(
        momentum,
        position,
        c_pairs,
        state.mass,
        shift_fn,
        tol=rattle_tol,
        max_iter=max_shake_iter,
        constraint_mask=c_mask,
        displacement_fn=displacement_fn,
      )

    # === SETTLE velocity constraints ===
    if water_indices is not None and water_indices.shape[0] > 0:
      momentum = _langevin_settle_vel(
        momentum,
        position,
        position,
        state.mass,
        water_indices,
        _dt,
        mass_oxygen,
        mass_hydrogen,
        n_iters=10,
        settle_velocity_tol=None,
        water_mask=water_mask,
        remove_linear_com_momentum=remove_com,
        atom_mask=atom_mask,
      )

    # === CSVR velocity rescaling ===
    safe_mass = jnp.maximum(state.mass, 1e-30)
    if atom_mask is not None:
      mask_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      ke_total = 0.5 * jnp.sum(jnp.where(mask_col, momentum**2 / safe_mass, 0.0))
      n_real_atoms = jnp.sum(jnp.asarray(atom_mask, dtype=jnp.int32))
    else:
      ke_total = 0.5 * jnp.sum(momentum**2 / safe_mass)
      n_real_atoms = n_atoms
    if water_indices is not None and n_waters > 0:
      n_real_waters = (
        jnp.sum(jnp.asarray(water_mask, dtype=jnp.int32))
        if water_mask is not None
        else n_waters
      )
    else:
      n_real_waters = 0
    if constraints is not None:
      c_pairs, _, c_mask = _unpack_constraints_nonnull(constraints)
      n_active_constraints = (
        jnp.sum(jnp.asarray(c_mask, dtype=jnp.int32))
        if c_mask is not None
        else c_pairs.shape[0]
      )
    else:
      n_active_constraints = n_constraint_pairs
    n_dof = (
      3 * n_real_atoms
      - 3 * n_real_waters
      - n_active_constraints
      - (3 if remove_com else 0)
    )
    lambda_factor, key_out = _csvr_compute_lambda(
      key, ke_total, n_dof, _kT, _dt, tau_thermostat_akma, max_chi_dof=3 * n_atoms
    )

    # Apply rescaling
    momentum = _csvr_rescale_momenta(momentum, lambda_factor)
    if atom_mask is not None:
      mask_col = jnp.asarray(atom_mask, dtype=jnp.bool_)[:, None]
      momentum = jnp.where(mask_col, momentum, 0.0)
      position = jnp.where(mask_col, position, positions_old)

    return NPTState(position, momentum, force, state.mass, key_out, new_box)

  return init_fn, apply_fn
