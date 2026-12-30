"""Tests for the OutputSpec → Protein → make_energy_fn migration.

Validates:
1. Full-format Protein has consistent shapes (coords ↔ physics params)
2. ExclusionSpec builds correctly from Protein
3. Energy computation produces finite, non-zero values
4. Legacy system_params_to_protein converter works correctly
5. RATTLE constraints are correctly passed through the converter
"""

import pytest

# XA-CI: API drift / heavy compile — deselect from GitHub-faithful suite; tracked under XA-DRIFT.
pytestmark = pytest.mark.slow
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from proxide import OutputSpec, parse_structure, CoordFormat
from prolix.physics import system as physics_system
from prolix.physics import neighbor_list as nl
from prolix.utils.topology import find_bonded_exclusions
from jax_md import space
from tests._proxide_assets import proxide_asset

# Path to test data and force field
DATA_DIR = Path(__file__).parent.parent / "data" / "pdb"
FF_PATH = proxide_asset("protein.ff19SB.xml")


@pytest.fixture
def crambin_protein():
    """Load 1CRN with CoordFormat.Full and MD parameterization."""
    pdb_path = DATA_DIR / "1CRN.pdb"
    spec = OutputSpec(
        parameterize_md=True, force_field=str(FF_PATH), coord_format=CoordFormat.Full
    )
    return parse_structure(str(pdb_path), spec)


class TestOutputSpecProteinPipeline:
    """Tests for the new OutputSpec → Protein pipeline."""

    def test_full_format_shape_consistency(self, crambin_protein):
        """Coords N must match charges N (the Padding Paradox fix)."""
        protein = crambin_protein
        assert protein.format == "Full"
        n_atoms = protein.coordinates.shape[0]
        assert protein.charges.shape == (n_atoms,)
        assert protein.sigmas.shape == (n_atoms,)
        assert protein.epsilons.shape == (n_atoms,)

    def test_exclusion_spec_from_protein(self, crambin_protein):
        """ExclusionSpec builds correctly from Protein with bonds."""
        protein = crambin_protein
        assert protein.bonds is not None
        assert protein.bonds.shape[0] > 0

        excl = nl.ExclusionSpec.from_protein(protein)
        assert excl.idx_12_13.shape[0] > 0

        # proxide supplies per-pair 1-4 parameters, so 1-4 pairs are fully excluded from the
        # main kernels and evaluated as exceptions; idx_14 is empty by design.
        topo_14 = find_bonded_exclusions(protein.bonds, protein.charges.shape[0]).idx_14

        def _pairs(a):
            return {tuple(sorted((int(i), int(j)))) for i, j in np.asarray(a)}

        assert len(_pairs(topo_14)) > 0
        assert _pairs(excl.exception_pairs) == _pairs(topo_14)
        assert excl.exception_pairs.shape[0] == len(_pairs(topo_14))  # no double counting
        assert _pairs(topo_14) <= _pairs(excl.idx_12_13)
        assert excl.idx_14.shape[0] == 0
        assert excl.n_atoms == protein.charges.shape[0]

    def test_energy_computation_finite(self, crambin_protein):
        """Full pipeline: parse → ExclusionSpec → make_energy_fn → energy."""
        protein = crambin_protein
        displacement_fn, _ = space.free()

        exclusion_spec = nl.ExclusionSpec.from_protein(protein)
        energy_fn = physics_system.make_energy_fn(
            displacement_fn, protein,
            exclusion_spec=exclusion_spec,
            implicit_solvent=False,
        )

        coords = protein.coordinates
        energy = energy_fn(coords)
        assert jnp.isfinite(energy), f"Energy is not finite: {energy}"
        assert energy != 0.0, "Energy should be non-zero for a real protein"

    def test_energy_with_implicit_solvent(self, crambin_protein):
        """Energy computation with implicit solvent (GBSA)."""
        import dataclasses
        from proxide import assign_mbondi2_radii, assign_obc2_scaling_factors

        protein = crambin_protein

        # Assign radii if not present (parse_structure doesn't populate them yet)
        if protein.radii is None:
            radii = assign_mbondi2_radii(list(protein.atom_names), protein.bonds)
            scaled = assign_obc2_scaling_factors(list(protein.atom_names))
            protein = dataclasses.replace(
                protein,
                radii=jnp.asarray(radii),
                scaled_radii=jnp.asarray(scaled) * (jnp.asarray(radii) - 0.09),
            )

        displacement_fn, _ = space.free()
        exclusion_spec = nl.ExclusionSpec.from_protein(protein)
        energy_fn = physics_system.make_energy_fn(
            displacement_fn, protein,
            exclusion_spec=exclusion_spec,
            implicit_solvent=True,
        )

        coords = protein.coordinates
        energy = energy_fn(coords)
        assert jnp.isfinite(energy), f"Energy is not finite: {energy}"


class TestLegacyCompatShim:
    """Tests for system_params_to_protein backward compatibility."""

    def test_system_params_to_protein_basic(self):
        """Converter creates a valid Protein from a legacy dict."""
        from prolix.compat import system_params_to_protein

        charges = jnp.ones((5,))
        legacy = {
            "charges": charges,
            "bonds": jnp.array([[0, 1], [1, 2]], dtype=jnp.int32),
            "bond_params": jnp.zeros((2, 2)),
            "angles": jnp.zeros((0, 3), dtype=jnp.int32),
            "angle_params": jnp.zeros((0, 2)),
            "sigmas": jnp.ones((5,)) * 3.0,
            "epsilons": jnp.ones((5,)) * 0.1,
        }

        with pytest.warns(DeprecationWarning):
            protein = system_params_to_protein(legacy)

        assert protein.charges.shape == (5,)
        assert protein.bonds.shape == (2, 2)

    def test_rattle_constraints_passed(self):
        """constrained_bonds and constrained_bond_lengths round-trip."""
        from prolix.compat import system_params_to_protein

        legacy = {
            "charges": jnp.zeros((2,)),
            "bonds": jnp.zeros((0, 2), dtype=jnp.int32),
            "bond_params": jnp.zeros((0, 2)),
            "angles": jnp.zeros((0, 3), dtype=jnp.int32),
            "angle_params": jnp.zeros((0, 2)),
            "sigmas": jnp.ones((2,)) * 3.0,
            "epsilons": jnp.ones((2,)) * 0.1,
            "constrained_bonds": jnp.array([[0, 1]], dtype=jnp.int32),
            "constrained_bond_lengths": jnp.array([1.0], dtype=jnp.float32),
        }

        with pytest.warns(DeprecationWarning):
            protein = system_params_to_protein(legacy)

        assert protein.constrained_bonds is not None
        assert protein.constrained_bonds.shape == (1, 2)
        assert protein.constrained_bond_lengths.shape == (1,)
        assert protein.constrained_bond_lengths[0] == 1.0
