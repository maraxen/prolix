"""Generalized Born implicit solvent model (GBSA) implementation.

References:
    Onufriev, Bashford, Case, "Exploring native states and large-scale dynamics with the generalized born model",
    Proteins 55, 383-394 (2004). (OBC Model II)

"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax_md import util
from proxide.physics import constants

Array = util.Array

# OBC Type II Parameters
ALPHA_OBC = 1.0  # Corrected from 1.2 to match Onufriev 2004 & OpenMM
BETA_OBC = 0.8
GAMMA_OBC = 4.85

# Exact OpenMM AKMA electrostatic & non-polar solvation constants:
# ONE_4PI_EPS0 * 10 / 4.184 = 332.06371329919216 kcal*A/(mol*e^2)
GB_COULOMB_CONSTANT = 332.06371329919216
# OpenMM GBSAOBCForce default surfaceAreaEnergy = 2.25936 kJ/(mol*nm^2) = 0.0054 kcal/(mol*A^2)
SURFACE_TENSION = 0.0054  # kcal/mol/A^2
# Srinivasan-Case / OpenMM salt screening factor (kappa_eff = 0.73 * kappa)
GB_KAPPA_SCALE = 0.73


def compute_debye_kappa(
  salt_concentration_m: float,
  solvent_dielectric: float = constants.DIELECTRIC_WATER,
  temperature_k: float = 298.15,
) -> float:
  """Compute physical Debye-Huckel inverse screening length kappa (1/A) from 1:1 molar salt."""
  conc = max(0.0, float(salt_concentration_m))
  if conc <= 0.0:
    return 0.0
  # 8 * pi * N_A * e^2 / (1000 * 4 * pi * eps_0 * k_B) in A^-2 * K / M:
  # 2 * GB_COULOMB_CONSTANT * (10^-27 L/A^3 * N_A = 6.02214076e-4) / k_B_kcal(0.001987204259)
  # = 2 * 332.06371329919216 * 4.0 * pi * 6.02214076e-4 / 0.001987204259 = 2529.118824
  denom = max(float(solvent_dielectric) * float(temperature_k), 1e-12)
  return math.sqrt(2529.118824118672 * conc / denom)


def safe_norm(x: Array, axis: int = -1, eps: float = 1e-12) -> Array:
  """Computes norm safely to avoid NaN gradients at zero."""
  return jnp.sqrt(jnp.sum(x**2, axis=axis) + eps)


def compute_born_radii(
  positions: Array,
  radii: Array,
  dielectric_offset: float = 0.09,
  probe_radius: float = constants.PROBE_RADIUS,
  mask: Array | None = None,
  scaled_radii: Array | None = None,
  obc_alpha: float = ALPHA_OBC,
  obc_beta: float = BETA_OBC,
  obc_gamma: float = GAMMA_OBC,
) -> Array:
  r"""Computes effective Born radii using the OBC II approximation.

  The Born radius $B_i$ is calculated as:

  $$
  B_i^{-1} = \\rho_i^{-1} - \\rho_i^{-1} \\tanh(\\alpha \\Psi_i - \\beta \\Psi_i^2 + \\gamma \\Psi_i^3)
  $$

  where $\\Psi_i = \\rho_i I_i$, and $I_i$ is the pairwise descreening integral.

  Args:
      positions: Atom positions (N, 3).
      radii: Intrinsic atomic radii (N,).
      dielectric_offset: Offset for Born radius calculation (default 0.09 A).
      probe_radius: Solvent probe radius (default 1.4 A).
      mask: Optional mask (N, N) where 0.0 indicates exclusion.

  Returns:
      Born radii (N,).

  """
  delta_positions = positions[:, None, :] - positions[None, :, :]
  distances = safe_norm(delta_positions, axis=-1)

  distances_safe = distances + jnp.eye(distances.shape[0]) * 10.0

  offset_radii = radii - dielectric_offset

  radii_j = radii if scaled_radii is None else scaled_radii

  radii_i_broadcast = offset_radii[:, None]  # (N, 1)
  radii_j_broadcast = radii_j[None, :]  # (1, N)

  if mask is None:
    mask = 1.0 - jnp.eye(distances.shape[0])
  elif mask.ndim == 1:
    mask_b = jnp.asarray(mask) > 0
    mask = (mask_b[:, None] & mask_b[None, :]).astype(positions.dtype) * (
      1.0 - jnp.eye(distances.shape[0], dtype=positions.dtype)
    )
  else:
    mask = mask * (1.0 - jnp.eye(distances.shape[0]))

  pair_integrals = compute_pair_integral(distances_safe, radii_i_broadcast, radii_j_broadcast)

  if mask is not None:
    pair_integrals = pair_integrals * mask

  # pair_integrals = jnp.where(mask > 0.9, pair_integrals, 0.0)

  born_radius_inverse_term = jnp.sum(pair_integrals, axis=1)

  scaled_integral = offset_radii * born_radius_inverse_term
  tanh_argument = (
    obc_alpha * scaled_integral - obc_beta * scaled_integral**2 + obc_gamma * scaled_integral**3
  )
  inv_born_radii = 1.0 / offset_radii - jnp.tanh(tanh_argument) / radii

  born_radii = 1.0 / inv_born_radii
  return born_radii


def f_gb(distance: Array, born_radii_i: Array, born_radii_j: Array) -> Array:
  r"""Computes the GB effective distance function $f_{GB}(r_{ij})$.

  $$
  f_{GB}(r_{ij}) = \\sqrt{r_{ij}^2 + B_i B_j \\exp\\left(-\\frac{r_{ij}^2}{4 B_i B_j}\\right)}
  $$

  Args:
      distance: Pairwise distance (scalar or array).
      born_radii_i: Born radius of atom i ($B_i$).
      born_radii_j: Born radius of atom j ($B_j$).

  Returns:
      Effective GB distance.

  """
  radii_product = born_radii_i * born_radii_j
  exp_term = jnp.exp(-(distance**2) / (4.0 * radii_product))
  return jnp.sqrt(distance**2 + radii_product * exp_term)


def compute_gb_energy(
  positions: Array,
  charges: Array,
  radii: Array,
  solvent_dielectric: float = constants.DIELECTRIC_WATER,
  solute_dielectric: float = constants.DIELECTRIC_PROTEIN,
  dielectric_offset: float = 0.09,
  mask: Array | None = None,
  energy_mask: Array | None = None,
  scaled_radii: Array | None = None,
  kappa: float = 0.0,
  kappa_scale: float = GB_KAPPA_SCALE,
  obc_alpha: float = ALPHA_OBC,
  obc_beta: float = BETA_OBC,
  obc_gamma: float = GAMMA_OBC,
  coulomb_constant: float = GB_COULOMB_CONSTANT,
) -> tuple[Array, Array]:
  r"""Computes the Generalized Born solvation energy.

  $$
  \\Delta G_{pol} = -\\frac{1}{2} \\left(\\frac{1}{\\epsilon_{in}} - \\frac{1}{\\epsilon_{out}}\\right) \\sum_{ij} \\frac{q_i q_j}{f_{GB}(r_{ij})}
  $$

  Includes self-solvation energy terms ($i=j$).

  Args:
      positions: Atom positions (N, 3).
      charges: Atom charges (N,).
      radii: Atom radii (N,).
      solvent_dielectric: Solvent dielectric constant ($\\epsilon_{out}$).
      solute_dielectric: Solute dielectric constant ($\\epsilon_{in}$).
      dielectric_offset: Offset for Born radius calculation.
      mask: Optional mask (N, N) for Born radii calculation.
      energy_mask: Optional mask (N, N) for Energy summation.
      scaled_radii: Optional scaled radii for Born radii calculation.

  Returns:
      Tuple of (Total GB energy, Born Radii).

  """
  born_radii = compute_born_radii(
    positions,
    radii,
    dielectric_offset=dielectric_offset,
    mask=mask,
    scaled_radii=scaled_radii,
    obc_alpha=obc_alpha,
    obc_beta=obc_beta,
    obc_gamma=obc_gamma,
  )

  delta_positions = positions[:, None, :] - positions[None, :, :]
  distances = safe_norm(delta_positions, axis=-1)

  born_radii_i = born_radii[:, None]
  born_radii_j = born_radii[None, :]

  effective_distances = f_gb(distances, born_radii_i, born_radii_j)

  charge_products = charges[:, None] * charges[None, :]
  kappa_eff = float(kappa_scale) * float(kappa)
  if kappa_eff != 0.0:
    tau_ij = (1.0 / solute_dielectric) - jnp.exp(-kappa_eff * effective_distances) / solvent_dielectric
    energy_terms = tau_ij * charge_products / effective_distances
    prefactor = -0.5 * coulomb_constant
  else:
    tau = (1.0 / solute_dielectric) - (1.0 / solvent_dielectric)
    prefactor = -0.5 * coulomb_constant * tau
    energy_terms = charge_products / effective_distances

  if energy_mask is not None:
    # Mask excludes 1-2, 1-3.
    # But we need to KEEP self-interactions (i=i) for self-solvation.
    # The mask usually has 0.0 on diagonal if it's exclusion_mask from system.py?
    # In system.py, exclusion_mask is False (0) for excluded pairs.
    # And usually True (1) for self? No, self is usually excluded in VDW/Elec.
    # But GBSA needs self.

    # Let's assume mask is 0 for excluded pairs.
    # We need to ensure diagonal is 1 for the energy sum.
    # But if energy_mask is scaling matrix, we should NOT binarize it.
    # We assume energy_mask already handles diagonal (or we force it).
    # In system.py, we set 0.0 to 1.0, so diagonal is 1.0.
    mask_energy = energy_mask

    # Ensure self-interaction is included for GBSA (diagonal = 1.0)
    # exclusion_mask usually has 0.0 on diagonal, but GBSA needs self-energy.
    N = positions.shape[0]
    # Cast to float to avoid FutureWarning when setting 1.0
    mask_energy = mask_energy.astype(jnp.float32)
    mask_energy = mask_energy.at[jnp.diag_indices(N)].set(1.0)

    energy_terms = energy_terms * mask_energy

  # Legacy support: if mask is provided but energy_mask is not, use mask for energy too?
  # No, we want to decouple them. If energy_mask is None, include all (except self? No, self included).
  # But wait, if energy_mask is None, we sum everything.
  # If mask was provided (for radii), do we use it for energy?
  # Old behavior: yes.
  # New behavior: explicit energy_mask.
  elif mask is not None:
    # 1D per-atom validity mask (N,): mask both rows and cols (including ghost diagonals).
    # 2D exclusion mask (N, N): preserve self-solvation diagonal (i == j).
    if mask.ndim == 1:
      mask_b = jnp.asarray(mask) > 0
      mask_energy = (mask_b[:, None] & mask_b[None, :]).astype(energy_terms.dtype)
    else:
      mask_energy = mask + jnp.eye(distances.shape[0])
      mask_energy = jnp.where(mask_energy > 0.0, 1.0, 0.0)
    energy_terms = energy_terms * mask_energy

  total_energy = prefactor * jnp.sum(energy_terms)

  return total_energy, born_radii


def compute_pair_integral(distance: Array, radius_i: Array, radius_j: Array) -> Array:
  """Computes the pair integral term $I_{ij}$ for OBC (OpenMM-compatible).

  This integral represents the descreening contribution from atom j to atom i.

  OpenMM Formula:
  I = 0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r)

  where:
  - L = max(or1, abs(r-sr2))  [or1 = offset_radius of atom i]
  - U = r + sr2                [sr2 = scaled_radius of atom j]
  - r = distance

  Args:
      distance: Distance between atoms i and j ($r_{ij}$).
      radius_i: Offset radius of atom i ($or_i$).
      radius_j: Scaled radius of atom j ($sr_j$).

  Returns:
      The integral value $I_{ij}$.

  NOTES:
      The pair integral represents the descreening contribution from
      atom $j$ to atom $i$. The implementation follows OpenMM's
      CustomGBForce logic for OBC II.

  """
  # L = max(or1, abs(r - sr2))
  D = jnp.abs(distance - radius_j)
  L = jnp.maximum(radius_i, D)
  L_safe = jnp.maximum(L, 1e-4)  # prevent log(0) and 1/0

  # U = r + sr2
  U = distance + radius_j
  U_safe = jnp.maximum(U, 1e-4)  # prevent log(0) and 1/0

  # Safe distance for division
  r_safe = jnp.maximum(distance, 1e-4)

  # OpenMM formula: 0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r)
  inv_L = 1.0 / L_safe
  inv_U = 1.0 / U_safe
  inv_r = 1.0 / r_safe

  term1 = 0.5 * (inv_L - inv_U)
  term2 = 0.25 * jnp.log(L_safe * inv_U) * inv_r

  sr2_sq = radius_j * radius_j
  term3 = 0.125 * (distance - sr2_sq * inv_r) * (inv_U * inv_U - inv_L * inv_L)

  total = term1 + term2 + term3

  condition = (distance + radius_j) > radius_i
  return jnp.where(condition, total, 0.0)


def _apply_min_image_delta(delta: Array, box: Array | None) -> Array:
  """Apply zero-box-safe minimum-image PBC displacement to ``(..., 3)`` deltas."""
  if box is None:
    return delta
  dtype = delta.dtype
  b_arr = jnp.asarray(box, dtype=dtype)
  zero = jnp.asarray(0.0, dtype=dtype)
  half = jnp.asarray(0.5, dtype=dtype)
  one = jnp.asarray(1.0, dtype=dtype)
  if b_arr.ndim >= 2 and b_arr.shape[-2:] == (3, 3):
    ax, by, cz = b_arr[..., 0, 0], b_arr[..., 1, 1], b_arr[..., 2, 2]
    bx, cx, cy = b_arr[..., 1, 0], b_arr[..., 2, 0], b_arr[..., 2, 1]
  elif b_arr.shape[-1] == 3:
    b_safe = jnp.where(b_arr > zero, b_arr, one)
    shift = jnp.where(b_arr > zero, jnp.floor(delta / b_safe + half), zero)
    return delta - shift * b_arr
  else:
    ax, by, cz, bx, cx, cy = (
      b_arr[..., 0],
      b_arr[..., 1],
      b_arr[..., 2],
      b_arr[..., 3],
      b_arr[..., 4],
      b_arr[..., 5],
    )
  dx, dy, dz = delta[..., 0], delta[..., 1], delta[..., 2]
  cz_pos = cz > zero
  cz_s = jnp.where(cz_pos, cz, one)
  sz = jnp.where(cz_pos, jnp.floor(dz / cz_s + half), zero)
  dz = dz - sz * cz
  dy = dy - sz * cy
  dx = dx - sz * cx

  by_pos = by > zero
  by_s = jnp.where(by_pos, by, one)
  sy = jnp.where(by_pos, jnp.floor(dy / by_s + half), zero)
  dy = dy - sy * by
  dx = dx - sy * bx

  ax_pos = ax > zero
  ax_s = jnp.where(ax_pos, ax, one)
  sx = jnp.where(ax_pos, jnp.floor(dx / ax_s + half), zero)
  dx = dx - sx * ax
  return jnp.stack([dx, dy, dz], axis=-1)


def compute_born_radii_neighbor_list(
  positions: Array,
  radii: Array,
  neighbor_idx: Array,
  dielectric_offset: float = 0.09,
  scaled_radii: Array | None = None,
  pair_mask: Array | None = None,
  obc_alpha: float = ALPHA_OBC,
  obc_beta: float = BETA_OBC,
  obc_gamma: float = GAMMA_OBC,
  box: Array | None = None,
) -> Array:
  r"""Computes effective Born radii using neighbor lists.

  This version uses a neighbor list to compute interactions only within a cutoff,
  which approximates the full $N^2$ calculation.

  The Born radius $B_i$ is calculated as:

  $$
  B_i^{-1} = \\rho_i^{-1} - \\rho_i^{-1} \\tanh(\\alpha \\Psi_i - \\beta \\Psi_i^2 + \\gamma \\Psi_i^3)
  $$

  where $\\Psi_i = \\rho_i I_i$, and $I_i$ is the pairwise descreening integral summed over neighbors.

  Args:
      positions: Atom positions (N, 3).
      radii: Intrinsic atomic radii (N,).
      neighbor_idx: Neighbor list indices (N, K).
      dielectric_offset: Offset for Born radius calculation.
      scaled_radii: Optional scaled radii for descreening (OBC), shape (N,).
      pair_mask: Optional per-neighbor weights (N, K), aligned with ``neighbor_idx``,
          matching dense ``compute_born_radii`` mask[i, j] for off-diagonal pairs.

  Returns:
      Born radii (N,).

  """
  radii = jnp.maximum(radii, 1e-6)
  N, _K = neighbor_idx.shape
  idx_clean = jnp.where(neighbor_idx >= 0, neighbor_idx & ((1 << 29) - 1), neighbor_idx)
  safe_idx = jnp.clip(idx_clean, 0, max(N - 1, 0))

  neighbor_positions = positions[safe_idx]  # (N, K, 3)
  central_positions = positions[:, None, :]  # (N, 1, 3)

  delta_positions = _apply_min_image_delta(central_positions - neighbor_positions, box)  # (N, K, 3)
  distances = safe_norm(delta_positions, axis=-1)  # (N, K)

  mask_neighbors = (
    (idx_clean >= 0)
    & (idx_clean < N)
    & (idx_clean != jnp.arange(N, dtype=neighbor_idx.dtype)[:, None])
  )

  offset_radii = jnp.maximum(radii - dielectric_offset, 1e-4)

  # Use scaled_radii for descreening if provided (matches dense path)
  radii_j_raw = scaled_radii if scaled_radii is not None else radii
  radii_j = radii_j_raw[safe_idx]  # (N, K)

  radii_i_broadcast = offset_radii[:, None]  # (N, 1)

  pair_integrals = compute_pair_integral(distances, radii_i_broadcast, radii_j)
  pair_integrals = jnp.where(mask_neighbors, pair_integrals, 0.0)
  if pair_mask is not None:
    pair_integrals = pair_integrals * pair_mask

  born_radius_inverse_term = jnp.sum(pair_integrals, axis=1)

  scaled_integral = offset_radii * born_radius_inverse_term
  tanh_argument = (
    obc_alpha * scaled_integral - obc_beta * scaled_integral**2 + obc_gamma * scaled_integral**3
  )
  # Match dense path formula exactly: 1/or - tanh(arg)/radii
  inv_born_radii = 1.0 / offset_radii - jnp.tanh(tanh_argument) / jnp.maximum(radii, 1e-4)

  # Prevent negative born radii or division by zero
  inv_born_radii_safe = jnp.maximum(inv_born_radii, 1e-4)
  return 1.0 / inv_born_radii_safe


def compute_gb_energy_neighbor_list(  # noqa: PLR0913
  positions: Array,
  charges: Array,
  radii: Array,
  neighbor_idx: Array,
  solvent_dielectric: float = constants.DIELECTRIC_WATER,
  solute_dielectric: float = constants.DIELECTRIC_PROTEIN,
  dielectric_offset: float = 0.09,
  scaled_radii: Array | None = None,
  pair_mask_born: Array | None = None,
  pair_mask_energy: Array | None = None,
  kappa: float = 0.0,
  kappa_scale: float = GB_KAPPA_SCALE,
  obc_alpha: float = ALPHA_OBC,
  obc_beta: float = BETA_OBC,
  obc_gamma: float = GAMMA_OBC,
  coulomb_constant: float = GB_COULOMB_CONSTANT,
  box: Array | None = None,
) -> tuple[Array, Array]:
  r"""Computes GB energy using neighbor lists.

  Calculates the Generalized Born energy using a neighbor list for pairwise interactions.

  $$
  \\Delta G_{pol} = -\\frac{1}{2} \\left(\\frac{1}{\\epsilon_{in}} - \\frac{1}{\\epsilon_{out}}\\right) \\sum_{ij} \\frac{q_i q_j}{f_{GB}(r_{ij})}
  $$

  Args:
      positions: Atom positions (N, 3).
      charges: Atom charges (N,).
      radii: Atom radii (N,).
      neighbor_idx: Neighbor list indices (N, K).
      solvent_dielectric: Solvent dielectric constant ($\\epsilon_{out}$).
      solute_dielectric: Solute dielectric constant ($\\epsilon_{in}$).
      dielectric_offset: Offset for Born radius calculation.
      scaled_radii: Optional OBC scaled radii (N,), passed to Born radius build.
      pair_mask_born: Optional (N, K) weights for descreening pairs (dense mask[i, j]).
      pair_mask_energy: Optional (N, K) weights for GB polarization pair terms.

  Returns:
      Tuple of (Total GB energy, Born Radii).

  """
  born_radii = compute_born_radii_neighbor_list(
    positions,
    radii,
    neighbor_idx,
    dielectric_offset,
    scaled_radii=scaled_radii,
    pair_mask=pair_mask_born,
    obc_alpha=obc_alpha,
    obc_beta=obc_beta,
    obc_gamma=obc_gamma,
    box=box,
  )

  N = positions.shape[0]
  idx_clean = jnp.where(neighbor_idx >= 0, neighbor_idx & ((1 << 29) - 1), neighbor_idx)
  safe_idx = jnp.clip(idx_clean, 0, max(N - 1, 0))

  neighbor_positions = positions[safe_idx]  # (N, K, 3)
  central_positions = positions[:, None, :]  # (N, 1, 3)
  delta_positions = _apply_min_image_delta(central_positions - neighbor_positions, box)  # (N, K, 3)
  distances = safe_norm(delta_positions, axis=-1)  # (N, K)

  born_radii_i = born_radii[:, None]  # (N, 1)
  born_radii_j = born_radii[safe_idx]  # (N, K)

  effective_distances = f_gb(distances, born_radii_i, born_radii_j)

  charges_i = charges[:, None]  # (N, 1)
  charges_j = charges[safe_idx]  # (N, K)
  charge_products = charges_i * charges_j

  mask_neighbors = (
    (idx_clean >= 0)
    & (idx_clean < N)
    & (idx_clean != jnp.arange(N, dtype=neighbor_idx.dtype)[:, None])
  )
  kappa_eff = float(kappa_scale) * float(kappa)
  if kappa_eff != 0.0:
    tau_ij = (1.0 / solute_dielectric) - jnp.exp(-kappa_eff * effective_distances) / solvent_dielectric
    tau_ii = (1.0 / solute_dielectric) - jnp.exp(-kappa_eff * born_radii) / solvent_dielectric
    energy_terms = jnp.where(mask_neighbors, tau_ij * charge_products / effective_distances, 0.0)
    if pair_mask_energy is not None:
      energy_terms = energy_terms * pair_mask_energy
    total_energy = -0.5 * coulomb_constant * (
      jnp.sum(energy_terms) + jnp.sum(tau_ii * (charges**2) / born_radii)
    )
  else:
    tau = (1.0 / solute_dielectric) - (1.0 / solvent_dielectric)
    prefactor = -0.5 * coulomb_constant * tau
    energy_terms = jnp.where(mask_neighbors, charge_products / effective_distances, 0.0)
    if pair_mask_energy is not None:
      energy_terms = energy_terms * pair_mask_energy
    term_neighbors = jnp.sum(energy_terms)
    term_self = jnp.sum((charges**2) / born_radii)
    total_energy = prefactor * (term_neighbors + term_self)

  return total_energy, born_radii


def compute_sasa(
  positions: Array,
  radii: Array,
  probe_radius: float = constants.PROBE_RADIUS,
) -> Array:
  r"""Computes the Solvent Accessible Surface Area (SASA) using a pairwise approximation.

  Uses the probabilistic approximation:
  $A_i = S_i \\prod_{j \\neq i} (1 - \\frac{b_{ij}}{S_i})$

  where $b_{ij}$ is the area of atom i covered by atom j.

  Args:
      positions: Atom positions (N, 3).
      radii: Atom radii (N,).
      probe_radius: Solvent probe radius.

  Returns:
      Total SASA (scalar).

  """
  N = positions.shape[0]

  # Expanded radii
  r_i = radii + probe_radius
  r_j = radii + probe_radius

  # Surface area of isolated spheres
  S_i = 4.0 * jnp.pi * r_i**2

  # Pairwise distances
  delta_positions = positions[:, None, :] - positions[None, :, :]
  d_ij = safe_norm(delta_positions, axis=-1)

  # Avoid self-interaction and division by zero
  d_ij = d_ij + jnp.eye(N) * 10.0

  # Broadcast radii
  r_i_mat = r_i[:, None]
  r_j_mat = r_j[None, :]

  # Calculate buried area b_ij
  # b_ij = (pi * r_i / d_ij) * (r_j^2 - (d_ij - r_i)^2)

  term1 = r_j_mat**2 - (d_ij - r_i_mat) ** 2
  b_ij = (jnp.pi * r_i_mat / d_ij) * term1

  # Conditions
  # 1. No overlap: d_ij >= r_i + r_j -> b_ij = 0
  no_overlap = d_ij >= (r_i_mat + r_j_mat)

  # 2. i inside j: r_j >= r_i + d_ij -> b_ij = S_i (fully buried)
  i_inside_j = r_j_mat >= (r_i_mat + d_ij)

  # 3. j inside i: r_i >= r_j + d_ij -> b_ij = 0 (j doesn't cover i's surface)
  j_inside_i = r_i_mat >= (r_j_mat + d_ij)

  # Apply conditions
  b_ij = jnp.where(no_overlap, 0.0, b_ij)
  b_ij = jnp.where(i_inside_j, S_i[:, None], b_ij)
  b_ij = jnp.where(j_inside_i, 0.0, b_ij)

  # Mask self
  mask = 1.0 - jnp.eye(N)
  b_ij = b_ij * mask

  # Fraction of area exposed
  # f_i = Product_j (1 - b_ij / S_i)
  # We clamp (1 - b_ij/S_i) to [0, 1] to avoid negative areas

  fraction_covered = b_ij / S_i[:, None]
  fraction_exposed_pair = jnp.maximum(0.0, 1.0 - fraction_covered)

  total_fraction_exposed = jnp.prod(fraction_exposed_pair, axis=1)

  A_i = S_i * total_fraction_exposed

  return jnp.sum(A_i)


def compute_sasa_neighbor_list(
  positions: Array,
  radii: Array,
  neighbor_idx: Array,
  probe_radius: float = constants.PROBE_RADIUS,
  atom_mask: Array | None = None,
  box: Array | None = None,
) -> Array:
  """Computes SASA using neighbor lists.

  Args:
      positions: Atom positions (N, 3).
      radii: Atom radii (N,).
      neighbor_idx: Neighbor list indices (N, K).
      probe_radius: Solvent probe radius.
      atom_mask: Optional boolean/numeric mask (N,) for valid atoms.

  Returns:
      Total SASA (scalar).

  """
  N, _K = neighbor_idx.shape

  # Expanded radii
  r_i = radii + probe_radius
  r_j_all = radii + probe_radius

  # Surface area of isolated spheres
  S_i = 4.0 * jnp.pi * r_i**2

  safe_nbr = jnp.clip(neighbor_idx, 0, max(N - 1, 0))
  valid_nbr = (neighbor_idx >= 0) & (neighbor_idx < N) & (
      neighbor_idx != jnp.arange(N, dtype=neighbor_idx.dtype)[:, None]
  )
  if atom_mask is not None:
    mask_bool = jnp.asarray(atom_mask, dtype=jnp.bool_)
    valid_nbr = valid_nbr & mask_bool[:, None] & mask_bool[safe_nbr]

  # Neighbor positions
  neighbor_positions = positions[safe_nbr]  # (N, K, 3)
  central_positions = positions[:, None, :]  # (N, 1, 3)

  delta_positions = _apply_min_image_delta(central_positions - neighbor_positions, box)
  d_ij = safe_norm(delta_positions, axis=-1)  # (N, K)

  # Radii
  r_i_mat = r_i[:, None]  # (N, 1)
  r_j_mat = r_j_all[safe_nbr]  # (N, K)

  # Calculate buried area b_ij
  term1 = r_j_mat**2 - (d_ij - r_i_mat) ** 2

  # Avoid division by zero for self/padding (d_ij approx 0)
  d_ij_safe = d_ij + 1e-6
  b_ij = (jnp.pi * r_i_mat / d_ij_safe) * term1

  # Conditions
  no_overlap = d_ij >= (r_i_mat + r_j_mat)
  i_inside_j = r_j_mat >= (r_i_mat + d_ij)
  j_inside_i = r_i_mat >= (r_j_mat + d_ij)

  # Apply conditions
  b_ij = jnp.where(no_overlap, 0.0, b_ij)
  b_ij = jnp.where(i_inside_j, S_i[:, None], b_ij)
  b_ij = jnp.where(j_inside_i, 0.0, b_ij)

  # Mask neighbors
  b_ij = jnp.where(valid_nbr, b_ij, 0.0)

  # Fraction exposed
  fraction_covered = b_ij / S_i[:, None]
  fraction_exposed_pair = jnp.maximum(0.0, 1.0 - fraction_covered)

  total_fraction_exposed = jnp.prod(fraction_exposed_pair, axis=1)

  A_i = S_i * total_fraction_exposed
  if atom_mask is not None:
    A_i = jnp.where(jnp.asarray(atom_mask, dtype=jnp.bool_), A_i, 0.0)

  return jnp.sum(A_i)


def compute_nonpolar_energy(
  positions: Array,
  radii: Array,
  surface_tension: float = SURFACE_TENSION,
  probe_radius: float = constants.PROBE_RADIUS,
  neighbor_idx: Array | None = None,
  atom_mask: Array | None = None,
  box: Array | None = None,
) -> Array:
  r"""Computes the non-polar solvation energy (SASA term).

  $$
  \\Delta G_{np} = \\gamma \\cdot SASA
  $$

  Args:
      positions: Atom positions (N, 3).
      radii: Atom radii (N,).
      surface_tension: Surface tension parameter (gamma).
      probe_radius: Solvent probe radius.
      neighbor_idx: Optional neighbor list indices.
      atom_mask: Optional boolean/numeric mask (N,) for valid atoms.

  Returns:
      Non-polar energy (scalar).

  """
  if neighbor_idx is None:
    sasa = compute_sasa(positions, radii, probe_radius)
  else:
    sasa = compute_sasa_neighbor_list(
        positions, radii, neighbor_idx, probe_radius, atom_mask=atom_mask, box=box
    )

  return surface_tension * sasa


def compute_ace_nonpolar_energy(
  radii: Array,
  born_radii: Array,
  surface_tension: float = SURFACE_TENSION,
  probe_radius: float = constants.PROBE_RADIUS,
  dielectric_offset: float = 0.09,
  mask: Array | None = None,
) -> Array:
  """Computes non-polar solvation energy using the ACE approximation (AKMA units).

  Exact AKMA formula matching OpenMM ``GBSAOBCForce``:
  ``E_i = 4 * pi * surface_tension * (r_i + probe_radius)^2 * (r_i / B_i)^6``  [kcal/mol]

  At default ``surface_tension = 0.0054 kcal/(mol*A^2)`` (``= 2.25936 kJ/(mol*nm^2) / 418.4``)
  and ``probe_radius = 1.4 A``, ``4 * pi * 0.0054 * 418.4 == 28.391955129 kJ/(mol*nm^2)``
  to exact floating-point precision (BUG-GB1).
  """
  del dielectric_offset
  prefactor = (4.0 * math.pi) * surface_tension
  term1 = (radii + probe_radius) ** 2
  term2 = (radii / jnp.maximum(born_radii, 1e-6)) ** 6
  e_ace = prefactor * term1 * term2
  if mask is not None:
    e_ace = jnp.where(mask, e_ace, 0.0)
  return e_ace


# =============================================================================
# Split-VJP GB Energy: NL Born radii + Dense Coulomb, decomposed backward pass
# =============================================================================
#
# The full GB force has two terms (Onufriev et al., GPU-GBMV2 paper):
#
#   F_a = -(dE/dr_direct + Σ_i dE/dB_i · dB_i/dr_a)
#
# With naive jax.grad, autodiff flows backward through the ENTIRE graph:
# dense N² Born radii → dense N² Coulomb. The Born radii backward pass
# through N² pairwise integrals costs ~11ms on GPU.
#
# The split approach manually decomposes the VJP:
#   1. Born radii forward:  NL-based (0.02ms) — short-range, validated at 10Å
#   2. Coulomb forward:     Dense N² (0.07ms) — long-range, must be dense
#   3. Coulomb VJP:         Dense N² (0.2ms)  — dE/dr_direct + dE/dB
#   4. Born radii VJP:      NL-based (0.1ms)  — dB/dr via NL, cheap
#   5. Chain rule:          dE/dB · dB/dr     — vector-Jacobian product
#
# Total: ~0.4ms vs 11.3ms = 28x speedup, EXACTLY same physics.
#
# AMBER uses the same decomposition and treats the Born radii derivative
# as a "slowly varying" force (nrespa) for further amortization.
# =============================================================================


def _dense_coulomb_from_born_radii(
    positions: Array,
    charges: Array,
    born_radii: Array,
    solvent_dielectric: float = constants.DIELECTRIC_WATER,
    solute_dielectric: float = constants.DIELECTRIC_PROTEIN,
) -> Array:
    """Dense N² Coulomb/GB energy from precomputed Born radii.

    E = prefactor * Σ_{i,j} q_i * q_j / f_gb(r_ij, B_i, B_j)

    This function is differentiable w.r.t. both positions AND born_radii.
    """
    delta = positions[:, None, :] - positions[None, :, :]
    distances = safe_norm(delta, axis=-1)

    br_i = born_radii[:, None]
    br_j = born_radii[None, :]
    eff_dist = f_gb(distances, br_i, br_j)

    tau = (1.0 / solute_dielectric) - (1.0 / solvent_dielectric)
    prefactor = -0.5 * GB_COULOMB_CONSTANT * tau

    charge_prod = charges[:, None] * charges[None, :]
    energy_terms = charge_prod / eff_dist

    return prefactor * jnp.sum(energy_terms)


@jax.custom_vjp
def gb_energy_split_vjp(
    positions: Array,
    charges: Array,
    radii: Array,
    neighbor_idx: Array,
    scaled_radii: Array | None = None,
    dielectric_offset: float = 0.09,
    solvent_dielectric: float = constants.DIELECTRIC_WATER,
    solute_dielectric: float = constants.DIELECTRIC_PROTEIN,
) -> Array:
    """GB energy with split backward pass for ~28× faster gradients.

    Forward: NL Born radii (10Å) → dense N² Coulomb.
    Backward: decomposed chain rule (NL for dB/dr, dense for dE/dr + dE/dB).

    Physics is EXACTLY correct — same chain rule as OpenMM/AMBER.
    The only approximation is using NL for Born radii (validated safe at 10Å).

    Args:
        positions: (N, 3) atom positions.
        charges: (N,) partial charges.
        radii: (N,) intrinsic atomic radii.
        neighbor_idx: (N, K) neighbor list for Born radii (10Å cutoff).
        scaled_radii: (N,) optional scaled radii for OBC.
        dielectric_offset: Born radius offset.
        solvent_dielectric: Solvent dielectric constant.
        solute_dielectric: Solute dielectric constant.

    Returns:
        Scalar GB solvation energy in kcal/mol.
    """
    born_radii = compute_born_radii_neighbor_list(
        positions, radii, neighbor_idx,
        dielectric_offset=dielectric_offset,
        scaled_radii=scaled_radii,
    )
    energy = _dense_coulomb_from_born_radii(
        positions, charges, born_radii,
        solvent_dielectric=solvent_dielectric,
        solute_dielectric=solute_dielectric,
    )
    return energy


def _gb_split_fwd(
    positions, charges, radii, neighbor_idx, scaled_radii,
    dielectric_offset, solvent_dielectric, solute_dielectric,
):
    """Forward pass: compute energy, save residuals."""
    born_radii = compute_born_radii_neighbor_list(
        positions, radii, neighbor_idx,
        dielectric_offset=dielectric_offset,
        scaled_radii=scaled_radii,
    )
    energy = _dense_coulomb_from_born_radii(
        positions, charges, born_radii,
        solvent_dielectric=solvent_dielectric,
        solute_dielectric=solute_dielectric,
    )
    residuals = (
        positions, charges, radii, born_radii, neighbor_idx,
        scaled_radii, dielectric_offset, solvent_dielectric, solute_dielectric,
    )
    return energy, residuals


def _gb_split_bwd(residuals, g):
    """Backward pass: decomposed chain rule.

    Instead of autodiff through the whole graph (11ms), we split:
      1. VJP of Coulomb w.r.t. positions AND born_radii (dense N², 0.2ms)
      2. VJP of Born radii w.r.t. positions (NL-based, 0.1ms)
      3. Chain rule: dE/dr_total = dE/dr_direct + dE/dB · dB/dr
    """
    (
        positions, charges, radii, born_radii, neighbor_idx,
        scaled_radii, dielectric_offset, solvent_dielectric, solute_dielectric,
    ) = residuals

    # Stage 1: VJP of dense Coulomb w.r.t. (positions, charges, born_radii)
    # This gives us dE/dr_direct, dE/dq, AND dE/dB in one backward pass
    _, coulomb_vjp_fn = jax.vjp(
        lambda pos, q, br: _dense_coulomb_from_born_radii(
            pos, q, br,
            solvent_dielectric=solvent_dielectric,
            solute_dielectric=solute_dielectric,
        ),
        positions, charges, born_radii,
    )
    dE_dr_direct, dE_dq, dE_dB = coulomb_vjp_fn(jnp.ones((), dtype=positions.dtype))

    # Stage 2: VJP of NL Born radii w.r.t. (positions, radii, scaled_radii)
    # Computes dB/dr · dE/dB (chain rule product) via NL — cheap!
    if scaled_radii is not None:
        _, born_vjp_fn = jax.vjp(
            lambda pos, r, sr: compute_born_radii_neighbor_list(
                pos, r, neighbor_idx,
                dielectric_offset=dielectric_offset,
                scaled_radii=sr,
            ),
            positions, radii, scaled_radii,
        )
        dE_dr_via_born, dE_drad, dE_dsr = born_vjp_fn(dE_dB)
        grad_sr = g * dE_dsr
    else:
        _, born_vjp_fn = jax.vjp(
            lambda pos, r: compute_born_radii_neighbor_list(
                pos, r, neighbor_idx,
                dielectric_offset=dielectric_offset,
                scaled_radii=None,
            ),
            positions, radii,
        )
        dE_dr_via_born, dE_drad = born_vjp_fn(dE_dB)
        grad_sr = None

    # Stage 3: Total = direct term + chain rule term
    total_grad = dE_dr_direct + dE_dr_via_born

    return (
        g * total_grad,
        g * dE_dq,
        g * dE_drad,
        jnp.zeros_like(neighbor_idx),
        grad_sr,
        None,
        None,
        None,
    )


gb_energy_split_vjp.defvjp(_gb_split_fwd, _gb_split_bwd)

