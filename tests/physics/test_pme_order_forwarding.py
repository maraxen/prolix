"""Tests for debt:4655 — pme_order validation and forwarding across SPME call sites."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import pytest
from jax_md import space

from prolix import batched_energy
from prolix.physics import flash_explicit, pme
from prolix.physics.system import make_energy_fn
from prolix.typing import PhysicsSystem


def _periodic_system(*, pme_order: int | None = None) -> PhysicsSystem:
    positions = jnp.array([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]], dtype=jnp.float32)
    box = jnp.array([20.0, 20.0, 20.0], dtype=jnp.float32)
    sys = PhysicsSystem.from_dict(
        {
            "charges": jnp.array([0.5, -0.5], dtype=jnp.float32),
            "sigmas": jnp.array([3.0, 3.0], dtype=jnp.float32),
            "epsilons": jnp.array([0.1, 0.1], dtype=jnp.float32),
            "bonds": jnp.zeros((0, 2), dtype=jnp.int32),
            "bond_params": jnp.zeros((0, 2), dtype=jnp.float32),
        },
        positions=positions,
        box_size=box,
    )
    sys = sys.replace(pme_alpha=0.34, pme_grid_points=16)
    if pme_order is not None:
        object.__setattr__(sys, "pme_order", pme_order)
    return sys


def _record_spme(monkeypatch, module, attr: str = "make_spme_energy_fn", *, raise_first: bool = False):
    recorded: list[int | None] = []

    def _fake_make_spme(*args, **kwargs):
        order = kwargs.get("order")
        recorded.append(order)
        if raise_first and len(recorded) == 1:
            raise TypeError("simulated first-call fallback")
        return lambda r, q, mask: jnp.asarray(0.0, dtype=r.dtype)

    monkeypatch.setattr(module, attr, _fake_make_spme)
    return recorded


def test_make_energy_fn_forwards_and_validates_pme_order(monkeypatch):
    recorded = _record_spme(monkeypatch, pme)
    box = jnp.array([20.0, 20.0, 20.0], dtype=jnp.float32)
    disp_fn, _ = space.periodic(box)

    make_energy_fn(disp_fn, _periodic_system(pme_order=3), box=box, use_pbc=True, use_pallas=False)
    make_energy_fn(disp_fn, _periodic_system(pme_order=4), box=box, use_pbc=True, use_pallas=False, pme_order=3)
    make_energy_fn(disp_fn, _periodic_system(pme_order=4), box=box, use_pbc=True, use_pallas=False)
    assert recorded == [3, 3, 4]

    with pytest.raises(ValueError, match="pme_order"):
        make_energy_fn(disp_fn, _periodic_system(pme_order=5), box=box, use_pbc=True, use_pallas=False)
    with pytest.raises(ValueError, match="pme_order"):
        make_energy_fn(disp_fn, _periodic_system(pme_order=4), box=box, use_pbc=True, use_pallas=False, pme_order=5)


def test_flash_explicit_forwards_and_validates_pme_order(monkeypatch):
    recorded = _record_spme(monkeypatch, flash_explicit)
    pos = jnp.array([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]], dtype=jnp.float32)
    sys3 = SimpleNamespace(
        charges=jnp.array([0.5, -0.5], dtype=jnp.float32),
        sigmas=jnp.array([3.0, 3.0], dtype=jnp.float32),
        epsilons=jnp.array([0.1, 0.1], dtype=jnp.float32),
        atom_mask=jnp.ones((2,), dtype=bool),
        box_size=jnp.array([20.0, 20.0, 20.0], dtype=jnp.float32),
        pme_alpha=0.34,
        pme_grid_points=16,
        pme_order=3,
        nonbonded_cutoff=9.0,
        excl_indices=jnp.zeros((2, 0), dtype=jnp.int32),
        excl_scales_vdw=jnp.zeros((2, 0), dtype=jnp.float32),
        excl_scales_elec=jnp.zeros((2, 0), dtype=jnp.float32),
    )
    monkeypatch.setattr(
        flash_explicit,
        "chunked_explicit_nonbonded_energy",
        lambda *args, **kwargs: jnp.asarray(0.0, dtype=jnp.float32),
    )
    monkeypatch.setattr(
        flash_explicit,
        "_excl_correction_from_sys",
        lambda *args, **kwargs: jnp.asarray(0.0, dtype=jnp.float32),
    )
    flash_explicit._total_energy_from_positions(pos, sys3, use_pallas=False)
    assert recorded == [3]

    sys_bad = SimpleNamespace(**{**sys3.__dict__, "pme_order": 5})
    with pytest.raises(ValueError, match="pme_order"):
        flash_explicit._total_energy_from_positions(pos, sys_bad, use_pallas=False)


def test_batched_energy_pme_reciprocal_forwards_and_validates_pme_order(monkeypatch):
    recorded = _record_spme(monkeypatch, batched_energy, raise_first=True)
    r = jnp.array([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]], dtype=jnp.float32)
    box = jnp.array([20.0, 20.0, 20.0], dtype=jnp.float32)
    disp_fn, _ = space.periodic(box)
    sys3 = SimpleNamespace(
        charges=jnp.array([0.5, -0.5], dtype=jnp.float32),
        sigmas=jnp.array([3.0, 3.0], dtype=jnp.float32),
        epsilons=jnp.array([0.1, 0.1], dtype=jnp.float32),
        atom_mask=jnp.ones((2,), dtype=bool),
        box_size=box,
        pme_alpha=0.34,
        pme_grid_points=16,
        pme_order=3,
        nonbonded_cutoff=9.0,
        excl_pair_indices=None,
        excl_pair_scales_elec=None,
    )
    batched_energy._pme_reciprocal_and_corrections(
        r,
        sys3,
        2,
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        disp_fn,
        implicit_solvent=False,
        direct_space_includes_exclusion_correction=True,
        use_dispersion_correction=False,
        use_pallas=False,
    )
    # Both primary call (:604) and fallback call (:613) must forward order=3.
    assert recorded == [3, 3]

    sys_bad = SimpleNamespace(**{**sys3.__dict__, "pme_order": 5})
    with pytest.raises(ValueError, match="pme_order"):
        batched_energy._pme_reciprocal_and_corrections(
            r,
            sys_bad,
            2,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            disp_fn,
            implicit_solvent=False,
            direct_space_includes_exclusion_correction=True,
            use_dispersion_correction=False,
            use_pallas=False,
        )
