"""Tests for backlog:4999 — canonical rank-3 dihedral_params contract."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import space

from prolix.physics import analytical_forces, bonded


def _sample_geometry():
    r = jnp.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 0.7, 0.8],
        ],
        dtype=jnp.float32,
    )
    idx = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    return r, idx


def test_normalize_dihedral_params_promotes_rank2_and_preserves_rank3():
    rank2 = jnp.array([[2.0, 0.5, 1.2]], dtype=jnp.float32)
    promoted = bonded.normalize_dihedral_params(rank2)
    assert promoted.shape == (1, 1, 3)
    np.testing.assert_allclose(promoted[:, 0, :], rank2)

    rank3 = jnp.array([[[1.0, 0.0, 0.5], [3.0, 1.0, 0.25]]], dtype=jnp.float32)
    preserved = bonded.normalize_dihedral_params(rank3)
    assert preserved.shape == (1, 2, 3)
    np.testing.assert_allclose(preserved, rank3)


@pytest.mark.parametrize(
    "bad_shape",
    [
        (3,),
        (1, 2),
        (1, 1, 2),
        (1, 1, 4),
        (1, 1, 1, 3),
    ],
)
def test_normalize_dihedral_params_rejects_invalid_shapes(bad_shape: tuple[int, ...]):
    bad = jnp.zeros(bad_shape, dtype=jnp.float32)
    with pytest.raises(ValueError, match="dihedral_params"):
        bonded.normalize_dihedral_params(bad)


def test_make_dihedral_energy_fn_rank2_matches_rank3_and_grad():
    disp_fn, _ = space.free()
    r, idx = _sample_geometry()
    energy_fn = bonded.make_dihedral_energy_fn(disp_fn, idx)
    p2 = jnp.array([[2.0, 0.4, 1.5]], dtype=jnp.float32)
    p3 = p2[:, jnp.newaxis, :]

    e2 = energy_fn(r, p2)
    e3 = energy_fn(r, p3)
    np.testing.assert_allclose(e2, e3, rtol=1e-6, atol=1e-6)

    g2 = jax.grad(energy_fn)(r, p2)
    g3 = jax.grad(energy_fn)(r, p3)
    np.testing.assert_allclose(g2, g3, rtol=1e-6, atol=1e-6)


def test_dihedral_forces_analytical_rank2_matches_rank3():
    disp_fn, _ = space.free()
    r, idx = _sample_geometry()
    p2 = jnp.array([[2.0, 0.4, 1.5]], dtype=jnp.float32)
    p3 = p2[:, jnp.newaxis, :]

    f2 = analytical_forces.dihedral_forces_analytical(r, idx, p2, disp_fn)
    f3 = analytical_forces.dihedral_forces_analytical(r, idx, p3, disp_fn)
    np.testing.assert_allclose(f2, f3, rtol=1e-6, atol=1e-6)


def test_dihedral_multi_term_rank3_sums_terms():
    disp_fn, _ = space.free()
    r, idx = _sample_geometry()
    energy_fn = bonded.make_dihedral_energy_fn(disp_fn, idx)
    t1 = jnp.array([[[1.0, 0.2, 1.1]]], dtype=jnp.float32)
    t2 = jnp.array([[[3.0, 0.8, 0.7]]], dtype=jnp.float32)
    both = jnp.concatenate([t1, t2], axis=1)
    np.testing.assert_allclose(energy_fn(r, both), energy_fn(r, t1) + energy_fn(r, t2), rtol=1e-6, atol=1e-6)


def test_dihedral_energy_and_forces_reject_bad_shape():
    disp_fn, _ = space.free()
    r, idx = _sample_geometry()
    energy_fn = bonded.make_dihedral_energy_fn(disp_fn, idx)
    bad = jnp.zeros((1, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="dihedral_params"):
        energy_fn(r, bad)
    with pytest.raises(ValueError, match="dihedral_params"):
        analytical_forces.dihedral_forces_analytical(r, idx, bad, disp_fn)
