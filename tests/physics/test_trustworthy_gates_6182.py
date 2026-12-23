"""Regression tests for the defects found under backlog 6182."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import space
from proxide import (
  CoordFormat,
  OutputSpec,
  assign_mbondi2_radii,
  assign_obc2_scaling_factors,
  parse_structure,
)

from prolix.physics import neighbor_list as nl
from prolix.physics import system
from prolix.physics.optimization import chunked_lj_energy, chunked_lj_energy_nl
from tests._proxide_assets import proxide_asset

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "pdb"
FF_PATH = proxide_asset("protein.ff19SB.xml")


def _chignolin(add_hydrogens: bool = False):
  spec = OutputSpec(
    parameterize_md=True,
    force_field=str(FF_PATH),
    add_hydrogens=add_hydrogens,
    coord_format=CoordFormat.Full,
  )
  return parse_structure(str(DATA_DIR / "1UAO.pdb"), spec)


@pytest.mark.parametrize("use_neighbor_list", [False, True])
def test_zero_epsilon_overlap_gives_zero_lj_force(use_neighbor_list):
  """An eps=0 atom on top of another has zero LJ energy, so it must have zero LJ force."""
  displacement_fn, _ = space.free()
  r = jnp.array([[0.0, 0.0, 0.0], [0.009, 0.0, 0.0]], dtype=jnp.float32)
  sigmas = jnp.array([1e-6, 10.0], dtype=jnp.float32)
  epsilons = jnp.array([0.0, 0.0157], dtype=jnp.float32)
  excl_idx = jnp.full((2, 1), -1, dtype=jnp.int32)
  excl_scale = jnp.ones((2, 1), dtype=jnp.float32)

  def energy(pos):
    if use_neighbor_list:
      nb_idx = jnp.array([[1], [0]], dtype=jnp.int32)
      return chunked_lj_energy_nl(
        pos, sigmas, epsilons, excl_idx, excl_scale, nb_idx, displacement_fn, 9.0, 128, 0.0
      )
    return chunked_lj_energy(
      pos, sigmas, epsilons, excl_idx, excl_scale, displacement_fn, 9.0, 128
    )

  value, grad = jax.value_and_grad(energy)(r)
  assert float(value) == 0.0
  np.testing.assert_array_equal(np.asarray(grad), 0.0)


@pytest.mark.parametrize("use_neighbor_list", [False, True])
def test_force_gradient_wrt_epsilon_is_finite_with_zero_epsilon(use_neighbor_list):
  """Force matching differentiates the backward pass; an eps=0 atom must not produce NaN."""
  displacement_fn, _ = space.free()
  r = jnp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.5, 0.0]], dtype=jnp.float32)
  sigmas = jnp.array([1.0, 3.0, 3.0], dtype=jnp.float32)
  epsilons = jnp.array([0.0, 0.1, 0.2], dtype=jnp.float32)
  excl_idx = jnp.full((3, 1), -1, dtype=jnp.int32)
  excl_scale = jnp.ones((3, 1), dtype=jnp.float32)
  nb_idx = jnp.array([[1, 2], [0, 2], [0, 1]], dtype=jnp.int32)

  def loss(eps):
    def energy(pos):
      if use_neighbor_list:
        return chunked_lj_energy_nl(
          pos, sigmas, eps, excl_idx, excl_scale, nb_idx, displacement_fn, 9.0, 128, 0.0
        )
      return chunked_lj_energy(pos, sigmas, eps, excl_idx, excl_scale, displacement_fn, 9.0, 128)

    return jnp.sum(jax.grad(energy)(r) ** 2)

  assert np.all(np.isfinite(np.asarray(jax.grad(loss)(epsilons))))


def test_protein_without_exclusion_spec_gets_bonded_exclusions():
  protein = _chignolin()
  displacement_fn, _ = space.free()
  r = protein.coordinates

  implicit = system.make_energy_fn(displacement_fn, protein, implicit_solvent=True)
  explicit = system.make_energy_fn(
    displacement_fn,
    protein,
    implicit_solvent=True,
    exclusion_spec=nl.ExclusionSpec.from_protein(protein),
  )

  np.testing.assert_allclose(float(implicit(r)), float(explicit(r)), rtol=1e-6)


def test_gb_radii_fallback_passes_scaled_offset_radii():
  """The fallback must use factor * (radius - offset), not the unitless factor itself."""
  protein = _chignolin()
  names = list(protein.atom_names)
  radii = jnp.array(assign_mbondi2_radii(names, protein.bonds))
  screen = jnp.array(assign_obc2_scaling_factors(names))
  explicit_protein = protein.replace(radii=radii, scaled_radii=screen * (radii - 0.09))
  displacement_fn, _ = space.free()
  r = protein.coordinates

  def gb(p):
    fns = system.make_energy_fn(displacement_fn, p, implicit_solvent=True, return_decomposed=True)
    return float(fns["electrostatics"](r)[0])

  np.testing.assert_allclose(gb(protein), gb(explicit_protein), rtol=1e-6)


@pytest.mark.xfail(
  strict=True,
  raises=AssertionError,
  reason=(
    "proxide 0.1.0a9: add_hydrogens=True on the already-protonated 1UAO appends 43 more H "
    "(181 atoms instead of 138), some within 0.01 A of existing atoms and unparameterised. "
    "Needs a proxide fix."
  ),
)
def test_proxide_add_hydrogens_does_not_duplicate_existing_hydrogens():
  assert _chignolin(add_hydrogens=True).charges.shape[0] == 138
