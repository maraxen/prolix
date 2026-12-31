"""Tests for debt:4386 — fail-loud exclusion contract in make_energy_fn / make_energy_fn_pure."""

from __future__ import annotations

import jax.numpy as jnp
import pytest
from jax_md import space

from prolix.physics.system import make_energy_fn, make_energy_fn_pure
from prolix.typing import PhysicsSystem


def _make_simple_system(*, with_bonds: bool, with_excl_indices: bool) -> PhysicsSystem:
    n_atoms = 3
    bonds = jnp.array([[0, 1], [1, 2]], dtype=jnp.int32) if with_bonds else jnp.zeros((0, 2), dtype=jnp.int32)
    bond_params = jnp.array([[1.0, 300.0], [1.0, 300.0]], dtype=jnp.float32) if with_bonds else jnp.zeros((0, 2), dtype=jnp.float32)
    excl_indices = jnp.array([[1, 2], [0, 2], [0, 1]], dtype=jnp.int32) if with_excl_indices else None
    excl_scales_vdw = jnp.zeros((n_atoms, 2), dtype=jnp.float32) if with_excl_indices else None
    excl_scales_elec = jnp.zeros((n_atoms, 2), dtype=jnp.float32) if with_excl_indices else None
    positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float32)
    return PhysicsSystem.from_dict(
        {
            "charges": jnp.array([-0.5, 1.0, -0.5], dtype=jnp.float32),
            "sigmas": jnp.array([3.0, 3.0, 3.0], dtype=jnp.float32),
            "epsilons": jnp.array([0.1, 0.1, 0.1], dtype=jnp.float32),
            "bonds": bonds,
            "bond_params": bond_params,
            "excl_indices": excl_indices,
            "excl_scales_vdw": excl_scales_vdw,
            "excl_scales_elec": excl_scales_elec,
        },
        positions=positions,
        box_size=None,
    )


def test_make_energy_fn_raises_when_bonds_present_and_no_exclusions():
    disp_fn, _ = space.free()
    sys = _make_simple_system(with_bonds=True, with_excl_indices=False)
    with pytest.raises(ValueError, match=r"excl_indices.*exclusion_spec|exclusion_spec.*excl_indices"):
        make_energy_fn(disp_fn, sys, use_pallas=False)


def test_make_energy_fn_pure_raises_when_bonds_present_and_no_exclusions():
    disp_fn, _ = space.free()
    sys = _make_simple_system(with_bonds=True, with_excl_indices=False)
    with pytest.raises(ValueError, match=r"excl_indices.*exclusion_spec|exclusion_spec.*excl_indices"):
        make_energy_fn_pure(disp_fn, sys, use_pallas=False)


def test_make_energy_fn_allows_opt_in_no_exclusions():
    disp_fn, _ = space.free()
    sys = _make_simple_system(with_bonds=True, with_excl_indices=False)
    energy_fn = make_energy_fn(disp_fn, sys, use_pallas=False, allow_no_exclusions=True)
    r = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float32)
    e = energy_fn(r)
    assert jnp.isfinite(e)


def test_make_energy_fn_pure_allows_opt_in_no_exclusions():
    disp_fn, _ = space.free()
    sys = _make_simple_system(with_bonds=True, with_excl_indices=False)
    params, energy_fn = make_energy_fn_pure(disp_fn, sys, use_pallas=False, allow_no_exclusions=True)
    r = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float32)
    e = energy_fn(params, r)
    assert jnp.isfinite(e)


def test_make_energy_fn_allows_empty_bonds_without_exclusions():
    disp_fn, _ = space.free()
    sys = _make_simple_system(with_bonds=False, with_excl_indices=False)
    energy_fn = make_energy_fn(disp_fn, sys, use_pallas=False)
    r = jnp.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]], dtype=jnp.float32)
    assert jnp.isfinite(energy_fn(r))


def test_make_energy_fn_pure_allows_empty_bonds_without_exclusions():
    disp_fn, _ = space.free()
    sys = _make_simple_system(with_bonds=False, with_excl_indices=False)
    params, energy_fn = make_energy_fn_pure(disp_fn, sys, use_pallas=False)
    r = jnp.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]], dtype=jnp.float32)
    assert jnp.isfinite(energy_fn(params, r))


def test_make_energy_fn_succeeds_with_excl_indices():
    disp_fn, _ = space.free()
    sys = _make_simple_system(with_bonds=True, with_excl_indices=True)
    r = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float32)
    energy_fn = make_energy_fn(disp_fn, sys, use_pallas=False)
    params, energy_fn_pure = make_energy_fn_pure(disp_fn, sys, use_pallas=False)
    assert jnp.isfinite(energy_fn(r))
    assert jnp.isfinite(energy_fn_pure(params, r))
