"""Regression tests for CMAP map-bucket padding in make_bundle_from_system.

Debt #1170: unique CMAP energy grids were padded to the torsion bucket ``cb``.
When the unique-map count exceeded ``cb`` (1UAO has 8 CMAP torsions; ff19SB
ships 16 maps), ``jnp.pad`` saw a negative width and raised
``ValueError: index can't contain negative values``.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp

from prolix.physics.system import make_bundle_from_system
from prolix.types.bundles import CMAP_BUCKETS, CMAP_MAP_BUCKETS, cmap_map_pad_length


def _cmap_system(*, n_torsions: int, n_maps: int) -> SimpleNamespace:
    """Minimal host system with unique CMAP maps and per-torsion indices."""
    n_atoms = 10
    return SimpleNamespace(
        positions=jnp.zeros((n_atoms, 3), dtype=jnp.float32),
        cmap_torsions=jnp.zeros((n_torsions, 8), dtype=jnp.int32),
        cmap_energy_grids=jnp.zeros((n_maps, 24, 24), dtype=jnp.float32),
        cmap_indices=jnp.arange(n_torsions, dtype=jnp.int32) % max(n_maps, 1),
        cmap_coeffs=jnp.zeros((n_maps, 24, 24, 16), dtype=jnp.float32),
    )


def test_make_bundle_pads_cmap_grids_to_map_bucket_when_maps_exceed_torsions():
    """n_maps > cb must pad grids/coeffs to mb, not raise on negative pad."""
    n_torsions = 8
    n_maps = 16  # ff19SB unique maps; CMAP_BUCKETS[0] == 8
    assert n_maps > CMAP_BUCKETS[0]
    sys = _cmap_system(n_torsions=n_torsions, n_maps=n_maps)

    bundle = make_bundle_from_system(sys, boundary_condition="free")

    mb = cmap_map_pad_length(bundle.shape_spec)
    cb = CMAP_BUCKETS[bundle.shape_spec.cmap_bucket_idx]
    assert cb == CMAP_BUCKETS[0]
    assert mb == CMAP_MAP_BUCKETS[-1]
    assert int(bundle.cmap_energy_grids.shape[0]) == mb
    assert bundle.cmap_coeffs is not None
    assert int(bundle.cmap_coeffs.shape[0]) == mb
    assert int(bundle.cmap_torsion_idx.shape[0]) == cb
    assert int(bundle.n_cmap) == n_torsions


def test_make_bundle_cmap_map_count_covers_grids_when_coeffs_are_short():
    """When coeffs under-count the unique grid table, mb still covers grids."""
    n_torsions = 8
    n_maps = 16
    sys = _cmap_system(n_torsions=n_torsions, n_maps=n_maps)
    sys.cmap_coeffs = jnp.zeros((4, 24, 24, 16), dtype=jnp.float32)

    bundle = make_bundle_from_system(sys, boundary_condition="free")

    mb = cmap_map_pad_length(bundle.shape_spec)
    assert int(bundle.cmap_energy_grids.shape[0]) == mb
    assert bundle.cmap_coeffs is not None
    assert int(bundle.cmap_coeffs.shape[0]) == mb
    assert mb >= n_maps


def test_make_bundle_exact_pad_when_twenty_four_maps_exceed_torsion_bucket():
    """AC example: nc=8 torsions with 24 unique maps, exact (unbucketed) pad."""
    n_torsions = 8
    n_maps = 24
    sys = _cmap_system(n_torsions=n_torsions, n_maps=n_maps)

    bundle = make_bundle_from_system(
        sys, boundary_condition="free", use_size_buckets=False
    )

    assert int(bundle.cmap_torsion_idx.shape[0]) == n_torsions
    assert int(bundle.cmap_energy_grids.shape[0]) == n_maps
    assert bundle.cmap_coeffs is not None
    assert int(bundle.cmap_coeffs.shape[0]) == n_maps
