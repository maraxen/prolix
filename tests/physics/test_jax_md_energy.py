"""Tests for JAX MD energy function with parse_structure API.

This module tests that the Protein object from parse_structure contains
the correct parameters for building energy functions.
"""

from pathlib import Path

import jax.numpy as jnp
import pytest

# XA-CI: API/physics drift or heavy compile — deselect from GitHub-faithful suite; tracked under XA-DRIFT.
pytestmark = pytest.mark.slow
from proxide import OutputSpec, parse_structure
from tests._proxide_assets import proxide_asset

# Paths
DATA_DIR = Path(__file__).parent.parent.parent / "data" / "pdb"
FF_PATH = proxide_asset("protein.ff19SB.xml")


@pytest.fixture
def parameterized_protein():
  """Load a parameterized protein."""
  pdb_path = DATA_DIR / "1CRN.pdb"

  from proxide import CoordFormat
  spec = OutputSpec(
      parameterize_md=True,
      force_field=str(FF_PATH),
      add_hydrogens=True,
      coord_format=CoordFormat.Full,
  )

  return parse_structure(str(pdb_path), spec)


def test_charges_shape(parameterized_protein):
  """Test that charges have the correct shape."""
  protein = parameterized_protein
  n_atoms = len(protein.charges)
  assert protein.charges.shape == (n_atoms,)
  assert n_atoms > 0


def test_lj_params_shape(parameterized_protein):
  """Test that LJ params have matching shapes."""
  protein = parameterized_protein
  assert protein.sigmas.shape == protein.charges.shape
  assert protein.epsilons.shape == protein.charges.shape


def test_bond_params_count(parameterized_protein):
  """Test that bond params match bond indices."""
  protein = parameterized_protein
  assert protein.bonds.shape[0] == protein.bond_params.shape[0]


def test_angle_params_count(parameterized_protein):
  """Test that angle params match angle indices."""
  protein = parameterized_protein
  assert protein.angles.shape[0] == protein.angle_params.shape[0]


def test_dihedral_params_count(parameterized_protein):
  """Test that dihedral params match dihedral indices."""
  protein = parameterized_protein
  assert protein.proper_dihedrals.shape[0] == protein.dihedral_params.shape[0]


def test_bond_indices_valid(parameterized_protein):
  """Test that bond indices are within valid range."""
  protein = parameterized_protein
  n_atoms = len(protein.charges)
  bonds = protein.bonds

  assert jnp.all(bonds >= 0), "Negative bond index found"
  assert jnp.all(bonds < n_atoms), f"Bond index >= n_atoms ({n_atoms})"


def test_angle_indices_valid(parameterized_protein):
  """Test that angle indices are within valid range."""
  protein = parameterized_protein
  n_atoms = len(protein.charges)
  angles = protein.angles

  assert jnp.all(angles >= 0), "Negative angle index found"
  assert jnp.all(angles < n_atoms), f"Angle index >= n_atoms ({n_atoms})"


def test_dihedral_indices_valid(parameterized_protein):
  """Test that dihedral indices are within valid range."""
  protein = parameterized_protein
  n_atoms = len(protein.charges)
  dihedrals = protein.proper_dihedrals

  assert jnp.all(dihedrals >= 0), "Negative dihedral index found"
  assert jnp.all(dihedrals < n_atoms), f"Dihedral index >= n_atoms ({n_atoms})"


def test_epsilons_non_negative(parameterized_protein):
  """Test that LJ epsilon values are non-negative."""
  protein = parameterized_protein
  assert jnp.all(protein.epsilons >= 0), "Negative epsilon found"


@pytest.mark.xfail(
  strict=True,
  raises=AssertionError,
  reason=(
    "proxide 0.1.0a9: add_hydrogens=True on 1CRN (no H in file) returns 223 H instead of 315 "
    "(about 92 missing), and 9 of those added have an empty atom_type and q=0, sigma=0, eps=0; "
    "num_skipped reports 0 and the net charge is -14.18 instead of 0. Needs a proxide fix."
  ),
)
def test_sigmas_positive(parameterized_protein):
  """Test that LJ sigma values are strictly positive (sigma=0 causes LJ singularity)."""
  protein = parameterized_protein
  # Typing the untyped H alone must not turn this green: the structure also has to be complete.
  # 315 = all H of 46-residue crambin (3 disulfides, charged termini, Arg+/Asp-/Glu-), net 0.
  n_hydrogens = sum(name.startswith("H") for name in protein.atom_names)
  assert n_hydrogens == 315, f"1CRN has {n_hydrogens} H, expected 315"
  assert abs(float(protein.charges.sum())) < 0.01, "1CRN net charge must be 0"
  assert jnp.all(protein.sigmas > 0), (
    f"Zero sigma found: min={float(protein.sigmas.min()):.6f}. "
    f"This causes inf LJ energy. Check force field parameterization."
  )


def test_total_energy_finite(parameterized_protein):
  """Test that total energy is finite (not inf/NaN) for parameterized protein."""
  from jax_md import space

  from prolix.physics import neighbor_list as nl
  from prolix.physics import system as physics_system

  protein = parameterized_protein
  coords = jnp.array(protein.coordinates)
    
  displacement_fn, _ = space.free()
  exclusion_spec = nl.ExclusionSpec.from_protein(protein)
  energy_fn = physics_system.make_energy_fn(
    displacement_fn, protein, exclusion_spec=exclusion_spec,
    implicit_solvent=True, use_pbc=False,
  )
  e = float(energy_fn(coords))
  assert jnp.isfinite(e), f"Energy is non-finite: {e}"
