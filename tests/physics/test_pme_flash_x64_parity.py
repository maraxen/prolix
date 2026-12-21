"""Fast synthetic x64 VJP parity for SPME + FlashMD (debts 832/835).

Under ``jax_enable_x64=True``:
- Pure-JAX SPME and FlashMD (``use_pallas=False``) stay strictly ``float64``
  end-to-end, including ``jax.grad``, and match the dense x64 reference to
  ``rtol=1e-10, atol=1e-10``.
- Mixed-precision Pallas SPME and FlashMD (``use_pallas=True``) dispatch the
  float32-internal GPU Pallas kernels without dtype-mix crashes, return
  ``float64`` outputs, and match the dense x64 reference within float32
  tolerance (``rtol=1e-4, atol=1.0``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import erfc

from proxide.physics.constants import COULOMB_CONSTANT

from prolix.padding import PaddedSystem
from prolix.physics import explicit_corrections, pbc
from prolix.physics.flash_explicit import flash_explicit_energy, flash_explicit_forces
from prolix.physics.pme import (
    compute_pme_grid_dims,
    make_spme_energy_fn,
    spme_background_energy,
    spme_energy_with_forces,
)

_N = 8
_BOX = 20.0
_ALPHA = 0.34
_GRID_POINTS = 16
_CUTOFF = 9.0
_T = 8


@pytest.fixture
def enable_x64():
    """Enable JAX x64 for this test and restore the previous value on teardown."""
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _tiny_periodic_system() -> PaddedSystem:
    """Eight-atom orthorhombic lattice with 1-2 exclusions and a 1-4 scale."""
    dtype = jnp.float64
    positions = jnp.array(
        [
            [2.0, 2.0, 2.0],
            [3.1, 2.0, 2.0],
            [2.0, 3.2, 2.0],
            [8.0, 8.0, 8.0],
            [9.2, 8.0, 8.0],
            [8.0, 9.1, 8.0],
            [14.0, 5.0, 11.0],
            [5.0, 14.0, 6.0],
        ],
        dtype=dtype,
    )
    charges = jnp.array(
        [0.42, -0.31, -0.11, 0.38, -0.29, -0.09, 0.15, -0.15], dtype=dtype
    )
    n = _N
    excl_indices = jnp.full((n, 4), -1, dtype=jnp.int32)
    excl_scales_vdw = jnp.ones((n, 4), dtype=dtype)
    excl_scales_elec = jnp.ones((n, 4), dtype=dtype)
    # Symmetric 1-2 exclusions among atoms 0-1-2, plus a 1-4 scale on 2-5.
    excl_pairs = (
        (0, 1, 0.0, 0.0),
        (1, 0, 0.0, 0.0),
        (0, 2, 0.0, 0.0),
        (2, 0, 0.0, 0.0),
        (1, 2, 0.0, 0.0),
        (2, 1, 0.0, 0.0),
        (2, 5, 0.5, 0.83333333),
        (5, 2, 0.5, 0.83333333),
    )
    slot = np.zeros((n,), dtype=np.int32)
    excl_indices_np = np.full((n, 4), -1, dtype=np.int32)
    excl_vdw_np = np.ones((n, 4), dtype=np.float64)
    excl_elec_np = np.ones((n, 4), dtype=np.float64)
    for i, j, sv, se in excl_pairs:
        k = int(slot[i])
        excl_indices_np[i, k] = j
        excl_vdw_np[i, k] = sv
        excl_elec_np[i, k] = se
        slot[i] += 1
    excl_indices = jnp.asarray(excl_indices_np)
    excl_scales_vdw = jnp.asarray(excl_vdw_np, dtype=dtype)
    excl_scales_elec = jnp.asarray(excl_elec_np, dtype=dtype)

    atom_mask = jnp.ones(n, dtype=jnp.bool_)
    return PaddedSystem(
        positions=positions,
        charges=charges,
        sigmas=jnp.full((n,), 3.0, dtype=dtype),
        epsilons=jnp.full((n,), 0.1, dtype=dtype),
        radii=jnp.full((n,), 1.5, dtype=dtype),
        scaled_radii=jnp.full((n,), 0.8, dtype=dtype),
        masses=jnp.full((n,), 12.0, dtype=dtype),
        element_ids=jnp.full((n,), 6, dtype=jnp.int32),
        atom_mask=atom_mask,
        is_hydrogen=jnp.zeros(n, dtype=jnp.bool_),
        is_backbone=jnp.ones(n, dtype=jnp.bool_),
        is_heavy=jnp.ones(n, dtype=jnp.bool_),
        protein_atom_mask=atom_mask,
        water_atom_mask=jnp.zeros(n, dtype=jnp.bool_),
        bonds=jnp.zeros((0, 2), dtype=jnp.int32),
        bond_params=jnp.zeros((0, 2), dtype=dtype),
        bond_mask=jnp.zeros((0,), dtype=jnp.bool_),
        angles=jnp.zeros((0, 3), dtype=jnp.int32),
        angle_params=jnp.zeros((0, 2), dtype=dtype),
        angle_mask=jnp.zeros((0,), dtype=jnp.bool_),
        dihedrals=jnp.zeros((0, 4), dtype=jnp.int32),
        dihedral_params=jnp.zeros((0, 3), dtype=dtype),
        dihedral_mask=jnp.zeros((0,), dtype=jnp.bool_),
        impropers=jnp.zeros((0, 4), dtype=jnp.int32),
        improper_params=jnp.zeros((0, 3), dtype=dtype),
        improper_mask=jnp.zeros((0,), dtype=jnp.bool_),
        urey_bradley_bonds=None,
        urey_bradley_params=None,
        urey_bradley_mask=None,
        excl_indices=excl_indices,
        excl_scales_vdw=excl_scales_vdw,
        excl_scales_elec=excl_scales_elec,
        n_padded_atoms=n,
        box_size=np.array([_BOX, _BOX, _BOX], dtype=np.float64),
        pme_alpha=_ALPHA,
        pme_grid_points=_GRID_POINTS,
        nonbonded_cutoff=_CUTOFF,
    )


def _dense_exclusion_matrix(
    n: int, excl_indices: jnp.ndarray, excl_scales: jnp.ndarray, dtype
) -> jnp.ndarray:
    """Build an (N, N) exclusion-scale matrix from per-atom sparse rows."""
    j = jnp.arange(n, dtype=jnp.int32)[None, :, None]
    matches = excl_indices[:, None, :] == j
    ones = jnp.asarray(1.0, dtype=dtype)
    scale = excl_scales.astype(dtype)[:, None, :]
    matched = jnp.min(jnp.where(matches, scale, ones), axis=-1)
    return jnp.where(jnp.any(matches, axis=-1), matched, ones)


def _dense_explicit_energy(positions: jnp.ndarray, sys: PaddedSystem) -> jnp.ndarray:
    """Dense O(N^2) explicit PME energy matching FlashMD's x64 reference terms."""
    dtype = positions.dtype
    n = positions.shape[0]
    box = jnp.asarray(sys.box_size, dtype=dtype)
    dr = pbc.minimum_image_displacement(positions[:, None, :], positions[None, :, :], box)
    dist_sq = jnp.sum(dr**2, axis=-1) + jnp.asarray(1e-10, dtype=dtype)
    dist = jnp.sqrt(dist_sq)
    vdw = _dense_exclusion_matrix(n, sys.excl_indices, sys.excl_scales_vdw, dtype)
    elec = _dense_exclusion_matrix(n, sys.excl_indices, sys.excl_scales_elec, dtype)
    mask = sys.atom_mask
    pair_mask = (mask[:, None] & mask[None, :]).astype(dtype)
    pair_mask = pair_mask * (1.0 - jnp.eye(n, dtype=dtype))

    sig_ij = 0.5 * (sys.sigmas[:, None] + sys.sigmas[None, :])
    sig_ij_safe = jnp.where(pair_mask > 0, jnp.maximum(sig_ij, 1e-4), 1.0)
    eps_ij = jnp.sqrt(jnp.maximum(sys.epsilons[:, None] * sys.epsilons[None, :], 0.0)) * vdw
    r_over_sig_6 = (dist / sig_ij_safe) ** 6
    x_inv6 = 1.0 / jnp.maximum(r_over_sig_6, 1e-6)
    e_lj = 4.0 * eps_ij * (x_inv6 * x_inv6 - x_inv6)
    e_lj = jnp.where(pair_mask > 0, e_lj, 0.0)

    qq = sys.charges[:, None] * sys.charges[None, :] * COULOMB_CONSTANT * elec
    e_coul = qq * erfc(jnp.asarray(_ALPHA, dtype=dtype) * dist) / dist
    e_coul = jnp.where(pair_mask > 0, e_coul, 0.0)
    e_direct = 0.5 * jnp.sum(e_lj) + 0.5 * jnp.sum(e_coul)

    mean_l = float(np.mean(np.asarray(sys.box_size)))
    grid_spacing = mean_l / float(max(int(sys.pme_grid_points), 1))
    grid_dims = compute_pme_grid_dims(sys.box_size, grid_spacing)
    e_pme = spme_energy_with_forces(
        positions,
        sys.charges,
        sys.atom_mask,
        box,
        grid_dims,
        float(sys.pme_alpha),
        4,
        False,
    )
    e_bg = spme_background_energy(sys.charges, sys.atom_mask, sys.pme_alpha, box)

    i_grid = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32)[:, None], sys.excl_indices.shape)
    j_grid = sys.excl_indices
    valid = (j_grid >= 0) & (j_grid < n) & (i_grid != j_grid)
    j_safe = jnp.clip(j_grid, 0, n - 1)
    valid = valid & sys.atom_mask[:, None] & sys.atom_mask[j_safe]
    dr_ex = pbc.minimum_image_displacement(positions[:, None, :], positions[j_safe], box)
    dist_ex = jnp.sqrt(jnp.sum(dr_ex**2, axis=-1) + jnp.asarray(1e-12, dtype=dtype))
    dist_safe = dist_ex + jnp.asarray(1e-6, dtype=dtype)
    erf_term = jax.scipy.special.erf(jnp.asarray(_ALPHA, dtype=dtype) * dist_ex)
    e_pair_recip = (
        jnp.asarray(COULOMB_CONSTANT, dtype=dtype)
        * (sys.charges[:, None] * sys.charges[j_safe] / dist_safe)
        * erf_term
    )
    factor = jnp.where(
        valid,
        jnp.asarray(1.0, dtype=dtype) - sys.excl_scales_elec.astype(dtype),
        jnp.asarray(0.0, dtype=dtype),
    )
    e_excl = -jnp.asarray(0.5, dtype=dtype) * jnp.sum(e_pair_recip * factor)
    e_tail = explicit_corrections.lj_dispersion_tail_energy(
        box, sys.sigmas, sys.epsilons, float(sys.nonbonded_cutoff), sys.atom_mask
    )
    return (e_direct + e_pme + e_bg + e_excl + e_tail).astype(dtype)


def test_spme_and_flash_x64_vjp_matches_dense_reference(enable_x64):
    """Pure-JAX x64 stays float64 at 1e-10; Pallas mixed x64 matches at f32 tolerance."""
    sys = _tiny_periodic_system()
    pos = sys.positions
    box = jnp.asarray(sys.box_size, dtype=jnp.float64)
    grid_spacing = float(np.mean(np.asarray(sys.box_size))) / float(_GRID_POINTS)
    grid_dims = compute_pme_grid_dims(sys.box_size, grid_spacing)

    # 1. Pure-JAX x64 path (use_pallas=False): strict float64 end-to-end parity.
    e_pme_ref, g_pme_ref = jax.value_and_grad(
        lambda r: spme_energy_with_forces(
            r, sys.charges, sys.atom_mask, box, grid_dims, _ALPHA, 4, False
        )
    )(pos)
    assert e_pme_ref.dtype == jnp.float64
    assert g_pme_ref.dtype == jnp.float64

    recip_fn_x64 = make_spme_energy_fn(
        box_size=sys.box_size,
        alpha=_ALPHA,
        grid_spacing=grid_spacing,
        use_pallas_pme=False,
    )
    e_cached_x64 = recip_fn_x64(pos, sys.charges, sys.atom_mask)
    g_cached_x64 = jax.grad(lambda r: recip_fn_x64(r, sys.charges, sys.atom_mask))(pos)
    assert e_cached_x64.dtype == jnp.float64
    assert g_cached_x64.dtype == jnp.float64

    e_flash_x64 = flash_explicit_energy(sys, T=_T, remat=False, use_pallas=False)
    f_flash_x64 = flash_explicit_forces(sys, T=_T, remat=False, use_pallas=False)
    assert e_flash_x64.dtype == jnp.float64
    assert f_flash_x64.dtype == jnp.float64
    assert jnp.all(jnp.isfinite(f_flash_x64))

    e_dense = _dense_explicit_energy(pos, sys)
    f_dense = -jax.grad(lambda r: _dense_explicit_energy(r, sys))(pos)
    g_flash_x64 = jax.grad(
        lambda r: flash_explicit_energy(
            sys.replace(positions=r), T=_T, remat=False, use_pallas=False
        )
    )(pos)
    assert e_dense.dtype == jnp.float64
    assert f_dense.dtype == jnp.float64
    assert g_flash_x64.dtype == jnp.float64

    np.testing.assert_allclose(
        np.asarray(e_flash_x64), np.asarray(e_dense), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(f_flash_x64), np.asarray(f_dense), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(-g_flash_x64), np.asarray(f_flash_x64), rtol=1e-10, atol=1e-10
    )

    # 2. Mixed-precision Pallas path under x64 (use_pallas=True): no dtype-mix crash,
    #    returns float64 outputs, matches dense x64 within float32 kernel tolerance.
    e_pme_p, g_pme_p = jax.value_and_grad(
        lambda r: spme_energy_with_forces(
            r, sys.charges, sys.atom_mask, box, grid_dims, _ALPHA, 4, True
        )
    )(pos)
    assert e_pme_p.dtype == jnp.float64
    assert g_pme_p.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(e_pme_p), np.asarray(e_pme_ref), rtol=1e-4, atol=1.0)
    np.testing.assert_allclose(np.asarray(g_pme_p), np.asarray(g_pme_ref), rtol=1e-4, atol=1.0)

    recip_fn_p = make_spme_energy_fn(
        box_size=sys.box_size,
        alpha=_ALPHA,
        grid_spacing=grid_spacing,
        use_pallas_pme=True,
    )
    e_cached_p = recip_fn_p(pos, sys.charges, sys.atom_mask)
    g_cached_p = jax.grad(lambda r: recip_fn_p(r, sys.charges, sys.atom_mask))(pos)
    assert e_cached_p.dtype == jnp.float64
    assert g_cached_p.dtype == jnp.float64

    e_flash_p = flash_explicit_energy(sys, T=_T, remat=False, use_pallas=True)
    f_flash_p = flash_explicit_forces(sys, T=_T, remat=False, use_pallas=True)
    g_flash_p = jax.grad(
        lambda r: flash_explicit_energy(
            sys.replace(positions=r), T=_T, remat=False, use_pallas=True
        )
    )(pos)
    assert e_flash_p.dtype == jnp.float64
    assert f_flash_p.dtype == jnp.float64
    assert g_flash_p.dtype == jnp.float64
    assert jnp.all(jnp.isfinite(f_flash_p))
    np.testing.assert_allclose(np.asarray(e_flash_p), np.asarray(e_dense), rtol=1e-4, atol=1.0)
    np.testing.assert_allclose(np.asarray(f_flash_p), np.asarray(f_dense), rtol=1e-4, atol=1.0)
    np.testing.assert_allclose(np.asarray(-g_flash_p), np.asarray(f_flash_p), rtol=1e-4, atol=1.0)
