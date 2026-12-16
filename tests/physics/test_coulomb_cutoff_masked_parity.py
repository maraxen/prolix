"""Unit parity tests for ``_coulomb_energy_masked`` cutoff truncation (#4070)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import space
from scipy.special import erfc

from prolix.batched_energy import _coulomb_energy_masked
from prolix.constants import COULOMB_CONSTANT
from prolix.physics.pallas_tile_pairs import pallas_morton_tile_pairs_energy


@pytest.fixture(autouse=True, scope="module")
def _scoped_x64():
    """Enable JAX float64 within this module and restore prior state on exit."""
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _reference_truncated_direct_coulomb(
    positions: np.ndarray,
    charges: np.ndarray,
    atom_mask: np.ndarray,
    box_len: float,
    cutoff: float,
    pme_alpha: float,
) -> float:
    """Explicit numpy reference summing COULOMB_CONSTANT * q_i * q_j * erfc(alpha * r) / r for r < cutoff."""
    n = len(charges)
    total = 0.0
    for i in range(n):
        if not atom_mask[i]:
            continue
        for j in range(i + 1, n):
            if not atom_mask[j]:
                continue
            dr = positions[i] - positions[j]
            dr = dr - box_len * np.round(dr / box_len)
            r = float(np.linalg.norm(dr))
            if r < cutoff:
                total += COULOMB_CONSTANT * float(charges[i]) * float(charges[j]) * float(erfc(pme_alpha * r)) / r
    return total


@pytest.mark.parametrize("method", ["pme", "ewald"])
def test_coulomb_energy_masked_truncates_pme_and_ewald_at_cutoff(method: str) -> None:
    """``_coulomb_energy_masked`` must zero pairs with ``r >= cutoff`` for ``pme`` and ``ewald``."""
    box_len = 24.0
    cutoff = 6.0
    alpha = 0.34
    # Place atoms 0-1 at r=3.0 Å (< 6.0), 0-2 at r=7.5 Å (> 6.0), 1-2 at r=4.5 Å (< 6.0), plus 1 padded atom.
    pos_np = np.array(
        [
            [2.0, 2.0, 2.0],
            [5.0, 2.0, 2.0],
            [9.5, 2.0, 2.0],
            [12.0, 12.0, 12.0],
        ],
        dtype=np.float64,
    )
    q_np = np.array([0.8, -0.5, -0.3, 9.9], dtype=np.float64)
    mask_np = np.array([True, True, True, False], dtype=bool)

    disp_fn, _ = space.periodic(jnp.asarray([box_len, box_len, box_len], dtype=jnp.float64))
    e_trunc = float(
        _coulomb_energy_masked(
            jnp.asarray(pos_np),
            jnp.asarray(q_np),
            jnp.asarray(mask_np),
            disp_fn,
            pme_alpha=alpha,
            electrostatic_method=method,
            cutoff=cutoff,
        )
    )
    e_untrunc = float(
        _coulomb_energy_masked(
            jnp.asarray(pos_np),
            jnp.asarray(q_np),
            jnp.asarray(mask_np),
            disp_fn,
            pme_alpha=alpha,
            electrostatic_method=method,
            cutoff=None,
        )
    )
    e_ref = _reference_truncated_direct_coulomb(pos_np, q_np, mask_np, box_len, cutoff, alpha)

    np.testing.assert_allclose(e_trunc, e_ref, rtol=1e-7, atol=1e-7)
    assert abs(e_trunc - e_untrunc) > 1e-4, "Pairs beyond cutoff must be truncated"


def test_coulomb_energy_masked_matches_morton_tile_pairs_direct_coulomb() -> None:
    """Direct Coulomb from ``_coulomb_energy_masked`` matches ``pallas_morton_tile_pairs_energy``."""
    rng = np.random.default_rng(4070)
    box_len = 32.0
    cutoff = 6.0
    alpha = 0.34
    n_real = 28
    n_pad = 32
    pos_np = np.zeros((n_pad, 3), dtype=np.float64)
    pos_np[:n_real] = rng.uniform(0.0, box_len, size=(n_real, 3))
    q_np = np.zeros((n_pad,), dtype=np.float64)
    q_np[:n_real] = rng.uniform(-0.6, 0.6, size=(n_real,))
    q_np[:n_real] -= np.mean(q_np[:n_real])
    mask_np = np.arange(n_pad) < n_real

    box_vec = jnp.asarray([box_len, box_len, box_len], dtype=jnp.float64)
    disp_fn, _ = space.periodic(box_vec)

    e_masked = float(
        _coulomb_energy_masked(
            jnp.asarray(pos_np),
            jnp.asarray(q_np),
            jnp.asarray(mask_np),
            disp_fn,
            pme_alpha=alpha,
            electrostatic_method="pme",
            cutoff=cutoff,
        )
    )
    e_morton = float(
        pallas_morton_tile_pairs_energy(
            jnp.asarray(pos_np, dtype=jnp.float32),
            jnp.asarray(q_np, dtype=jnp.float32),
            jnp.ones((n_pad,), dtype=jnp.float32),
            jnp.zeros((n_pad,), dtype=jnp.float32),
            box_vec.astype(jnp.float32),
            atom_mask=jnp.asarray(mask_np),
            n_act=n_real,
            pme_alpha=alpha,
            cutoff=cutoff,
            skin=1.0,
            lj_switch_width=0.0,
            interpret=True,
        )
    )

    np.testing.assert_allclose(e_masked, e_morton, rtol=1e-5, atol=1e-5)
