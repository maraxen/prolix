"""MolecularBundle: Typed host-to-device boundary with bucketed dynamic topology.

Core design:

- MolecularBundle: eqx.Module with concrete arrays, no Optional fields
- MolecularShapeSpec: Frozen dataclass, hashable, serves as JIT cache key
- Topology arrays are DYNAMIC (not static=True) to avoid O(n) recompilations
- shape_spec is the ONLY static=True field — carries plain Python scalars
- displacement_fn is NOT stored; reconstructed from boundary_condition flag
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

# Bucketed array size thresholds: systems are padded to the smallest bucket
# that fits their actual count. This enables XLA to cache on bucket size,
# not distinct topology.
#
# HP4 (260520) — Refined ATOM_BUCKETS ladder to enable cross-bucket evidence for §7.1 figure.
# Previously (256, 1024, ...) all ANI-1x + most COMP6 molecules fit in bucket[0].
# New ladder (64, 128, 256, 1024, ...) allows:
# - Small molecules (10–64 atoms) → bucket 0
# - Dipeptides (65–128 atoms) → bucket 1
# - Larger peptides (129–256 atoms) → bucket 2
# - Large proteins (257–1024 atoms, e.g. Trp-cage 312) → bucket 3
# - Allows Lane B ensemble to span 4 distinct buckets (cross-bucket heterogeneity).
# Bonded ladders also refined to small-molecule scale; same proportional principle.
ATOM_BUCKETS = (64, 128, 256, 1_024, 2_048, 5_000, 25_000, 60_000)
# Bonded ladders refined: prepend small-molecule entries (HP3 design forward-compatible)
BOND_BUCKETS = (16, 64, 256, 1_024, 5_000, 25_000)
ANGLE_BUCKETS = (32, 128, 256, 1_024, 5_000, 25_000)
DIHEDRAL_BUCKETS = (32, 128, 512, 2_048, 10_000, 50_000)
# Water / exclusion / exception: proportionally finer, capped at original scale
WATER_BUCKETS = (8, 16, 128, 1_024, 8_000)
EXCL_BUCKETS = (32, 128, 512, 2_048, 10_000, 50_000)
CMAP_BUCKETS = (8, 16, 128, 512)
CMAP_MAP_BUCKETS = (1, 8, 16)
CONSTRAINT_BUCKETS = (0, 256, 512, 1_024, 2_048, 4_096, 8_192)
EXCEPTION_BUCKETS = (32, 128, 512, 2_048, 10_000, 50_000)


def _bucket_idx(n: int, ladder: tuple[int, ...]) -> int:
    """Return the index of the smallest bucket >= n.

    Args:
        n: Actual count (e.g., number of atoms)
        ladder: Sorted tuple of bucket thresholds (e.g., ATOM_BUCKETS)

    Returns:
        Index of smallest bucket containing n. Raises ValueError if n exceeds all buckets.

    Example:
        _bucket_idx(100, (256, 1024, 5000)) -> 0  (256 is at index 0)
        _bucket_idx(500, (256, 1024, 5000)) -> 1  (1024 is at index 1)
    """
    for i, bucket in enumerate(ladder):
        if n <= bucket:
            return i
    # Overflow: n exceeds largest bucket
    raise ValueError(f"Count {n} exceeds all buckets {ladder}")


@dataclass(frozen=True)
class MolecularShapeSpec:
    """Hashable static descriptor — the JIT cache key for MolecularBundle.

    All fields are plain Python scalars. CRITICAL: bucket indices (not real counts)
    enable identical hashing for two systems with different real counts but same
    bucket sizes. This is required for Claim 1 (heterogeneous batch substrate).

    Attributes:
        atom_bucket_idx: Index into ATOM_BUCKETS (all systems in same bucket share key)
        bond_bucket_idx: Index into BOND_BUCKETS
        angle_bucket_idx: Index into ANGLE_BUCKETS
        dihedral_bucket_idx: Index into DIHEDRAL_BUCKETS
        water_bucket_idx: Index into WATER_BUCKETS
        excl_bucket_idx: Index into EXCL_BUCKETS
        cmap_bucket_idx: Index into CMAP_BUCKETS
        exception_bucket_idx: Index into EXCEPTION_BUCKETS
        has_pbc: Whether periodic boundary conditions are enabled
        has_implicit_solvent: Whether implicit solvent is present
        boundary_condition: "free" or "periodic" — used to reconstruct displacement_fn
        has_real_water: Whether this bundle has >=1 real (non-padding) water
            molecule. WATER_BUCKETS has no zero-size entry (smallest is 8), so
            `water_indices.shape[0] == 0` can never be true for a bucketed/padded
            bundle even when every row is a masked-off placeholder -- without
            this static (host-known, vmap-safe) signal, settle_langevin's
            "no water -> plain Langevin" fallback is unreachable from the
            batched/stacked EnsemblePlan dispatch path, causing it to silently
            run the SETTLE rigid-body-projected integrator (with a different
            PRNG-consumption pattern) for non-water systems instead of plain
            unconstrained Langevin -- see debt 841.
    """

    atom_bucket_idx: int
    bond_bucket_idx: int
    angle_bucket_idx: int
    dihedral_bucket_idx: int
    water_bucket_idx: int
    excl_bucket_idx: int
    cmap_bucket_idx: int
    exception_bucket_idx: int
    has_pbc: bool
    has_implicit_solvent: bool
    boundary_condition: Literal["free", "periodic"] = "periodic"
    has_real_water: bool = False
    # When False, arrays are padded to exact counts (single long-running
    # homogeneous system). exact_* are host-static JIT keys; 0 when unused.
    use_size_buckets: bool = True
    exact_n_atoms: int = 0
    exact_n_waters: int = 0
    cmap_map_bucket_idx: int = 0
    constraint_bucket_idx: int = 0
    has_real_constraints: bool = False
    is_triclinic: bool = False
    has_real_cosolvents: bool = False


def cmap_map_pad_length(spec: MolecularShapeSpec) -> int:
    """Host-static padded CMAP map count (minimum 1, never 0)."""
    return CMAP_MAP_BUCKETS[spec.cmap_map_bucket_idx]


def constraint_pad_length(spec: MolecularShapeSpec) -> int:
    """Host-static padded non-water constraint count."""
    return CONSTRAINT_BUCKETS[spec.constraint_bucket_idx]


def atom_pad_length(spec: MolecularShapeSpec) -> int:
    """Host-static padded atom count (bucket ladder or exact)."""
    if spec.use_size_buckets:
        return ATOM_BUCKETS[spec.atom_bucket_idx]
    if spec.exact_n_atoms <= 0:
        raise ValueError("use_size_buckets=False requires exact_n_atoms > 0")
    return spec.exact_n_atoms


def water_pad_length(spec: MolecularShapeSpec) -> int:
    """Host-static padded water-slot count (bucket ladder or exact)."""
    if spec.use_size_buckets:
        return WATER_BUCKETS[spec.water_bucket_idx]
    if spec.exact_n_waters <= 0:
        raise ValueError("use_size_buckets=False requires exact_n_waters > 0")
    return spec.exact_n_waters


class MolecularBundle(eqx.Module):
    """Flat host-to-device boundary: all fields concrete, no Optional.

    Topology arrays are padded to bucket sizes (ATOM_BUCKETS, BOND_BUCKETS, etc.).
    Real entries are identified by mask arrays (atom_mask, bond_mask, etc.).

    Design constraints:

    - All topology arrays are DYNAMIC (not static=True) to avoid XLA recompilation
      per distinct topology. Instead, XLA caches on bucketed size.
    - shape_spec is the ONLY eqx.field(static=True) — it carries bucket indices
      (coarse) as plain Python ints, serving as the JIT cache key. Two systems with
      different real counts but same bucket size produce identical shape_spec (enabling
      Claim 1: heterogeneous batch substrate).
    - Real per-system counts are stored as dynamic fields (n_atoms, n_bonds, etc.)
      using atom_mask, bond_mask, etc. to identify real vs padded entries.
    - displacement_fn is NOT stored — it's reconstructed from shape_spec.boundary_condition
      inside energy and integrator factories.
    - No Optional fields: all arrays are concrete and pre-allocated.
    """

    # Per-atom arrays (padded to ATOM_BUCKETS)
    positions: Float[Array, "N 3"]
    masses: Float[Array, "N"]  # noqa: UP037
    charges: Float[Array, "N"]  # noqa: UP037
    sigmas: Float[Array, "N"]  # noqa: UP037
    epsilons: Float[Array, "N"]  # noqa: UP037
    radii: Float[Array, "N"]  # noqa: UP037
    scaled_radii: Float[Array, "N"]  # noqa: UP037
    atom_mask: Bool[Array, "N"]  # noqa: UP037
    n_atoms: Int[Array, ""]  # Real count (derived from atom_mask.sum())

    # Periodic boundary condition box (zero array when has_pbc=False)
    box: Float[Array, "3 3"]

    # Bond terms (padded to BOND_BUCKETS)
    bond_idx: Int[Array, "B 2"]
    bond_params: Float[Array, "B 2"]
    bond_mask: Bool[Array, "B"]  # noqa: UP037
    n_bonds: Int[Array, ""]  # Real count (derived from bond_mask.sum())

    # Angle terms (padded to ANGLE_BUCKETS)
    angle_idx: Int[Array, "A 3"]
    angle_params: Float[Array, "A 2"]
    angle_mask: Bool[Array, "A"]  # noqa: UP037
    n_angles: Int[Array, ""]  # Real count

    # Proper dihedral terms (padded to DIHEDRAL_BUCKETS)
    dihedral_idx: Int[Array, "D 4"]
    dihedral_params: Float[Array, "D 4"]
    dihedral_mask: Bool[Array, "D"]  # noqa: UP037
    n_dihedrals: Int[Array, ""]  # Real count

    # Improper dihedral terms (padded to DIHEDRAL_BUCKETS)
    improper_idx: Int[Array, "I 4"]
    improper_params: Float[Array, "I 3"]
    improper_mask: Bool[Array, "I"]  # noqa: UP037
    improper_is_periodic: Bool[Array, ""]
    n_impropers: Int[Array, ""]  # Real count

    # Urey-Bradley 1-3 interaction terms (padded to ANGLE_BUCKETS)
    urey_bradley_idx: Int[Array, "U 3"]
    urey_bradley_params: Float[Array, "U 2"]
    urey_bradley_mask: Bool[Array, "U"]  # noqa: UP037
    n_urey_bradley: Int[Array, ""]  # Real count

    # CMAP cross-term tables. Torsion rows pad to CMAP_BUCKETS; unique energy
    # grids pad to CMAP_MAP_BUCKETS and are indexed by cmap_indices.
    cmap_torsion_idx: Int[Array, "CM 8"]
    cmap_energy_grids: Float[Array, "M G G"]
    cmap_mask: Bool[Array, "CM"]  # noqa: UP037
    n_cmap: Int[Array, ""]  # Real count

    # SETTLE rigid water molecules (padded to WATER_BUCKETS)
    water_indices: Int[Array, "W 3"]
    water_mask: Bool[Array, "W"]  # noqa: UP037
    n_waters: Int[Array, ""]  # Real count

    # Nonbonded exclusion pairs (padded to EXCL_BUCKETS)
    excl_indices: Int[Array, "E 2"]
    excl_scales_vdw: Float[Array, "E"]  # noqa: UP037
    excl_scales_elec: Float[Array, "E"]  # noqa: UP037
    excl_mask: Bool[Array, "E"]  # noqa: UP037
    n_excl: Int[Array, ""]  # Real count

    # 1-4 exception pairs (special LJ/Coulomb scaling, padded to EXCEPTION_BUCKETS)
    exception_pairs: Int[Array, "X 2"]
    exception_sigmas: Float[Array, "X"]  # noqa: UP037
    exception_epsilons: Float[Array, "X"]  # noqa: UP037
    exception_chargeprods: Float[Array, "X"]  # noqa: UP037
    exception_mask: Bool[Array, "X"]  # noqa: UP037
    n_exception_pairs: Int[Array, ""]  # Real count

    # Nonbonded computation parameters
    pme_alpha: Float[Array, ""]
    cutoff_distance: Float[Array, ""]

    # Static shape descriptor (the ONLY static=True field)
    shape_spec: MolecularShapeSpec = eqx.field(static=True)

    # Nonbonded exclusions, per-atom-row form (N, 32) -- for neighbor-list/
    # flash consumers (chunked_lj_energy_nl/chunked_coulomb_energy_nl,
    # flash_explicit.py, flash_nonbonded.py), which need the documented
    # PhysicsSystem.excl_indices contract (typing.py:300-302), distinct from
    # excl_indices/excl_scales_vdw/excl_scales_elec above (which are this
    # bundle's own (E, 2) pair-list format). Optional/None because only
    # make_bundle_from_system's exclusion_spec path populates it today
    # (debt 765, found 2026-07-17: physics_system_from_bundle was squatting
    # the pair-list data directly on PhysicsSystem's per-atom-row-contracted
    # excl_indices field, crashing every NL/flash kernel).
    excl_dense_indices: Int[Array, "N 32"] | None = None
    excl_dense_scales_vdw: Float[Array, "N 32"] | None = None
    excl_dense_scales_elec: Float[Array, "N 32"] | None = None

    # Optional CMAP precomputed bicubic coefficients & per-torsion map indices
    cmap_indices: Int[Array, "CM"] | None = None  # noqa: UP037
    cmap_coeffs: Float[Array, "M G G 16"] | None = None

    # Optional solute holonomic constraints (padded to CONSTRAINT_BUCKETS)
    constraint_pairs: Int[Array, "C 2"] | None = None
    constraint_lengths: Float[Array, "C"] | None = None  # noqa: UP037
    constraint_mask: Bool[Array, "C"] | None = None  # noqa: UP037
    n_constraints: Int[Array, ""] | None = None

    # Optional per-bundle water geometry overrides (default TIP3P)
    water_r_OH: Float[Array, ""] | None = None
    water_r_HH: Float[Array, ""] | None = None

    # Optional per-atom molecule and cosolvent group IDs (padded to ATOM_BUCKETS)
    molecule_id: Int[Array, "N"] | None = None  # noqa: UP037
    cosolvent_group_id: Int[Array, "N"] | None = None  # noqa: UP037

    @property
    def cmap_map_idx(self) -> Int[Array, "CM"] | None:  # noqa: UP037
        """Alias for ``cmap_indices`` for backward compatibility."""
        return self.cmap_indices

    @property
    def box_size(self) -> Array | None:
        """Alias for box matching PhysicsSystem / PaddedSystem interface."""
        if hasattr(self, "shape_spec") and getattr(self.shape_spec, "has_pbc", False):
            return self.box
        return None

    @property
    def bonds(self) -> Array:
        """Alias for bond_idx matching PhysicsSystem / PaddedSystem interface."""
        return self.bond_idx

    @property
    def angles(self) -> Array:
        """Alias for angle_idx matching PhysicsSystem / PaddedSystem interface."""
        return self.angle_idx

    @property
    def dihedrals(self) -> Array:
        """Alias for dihedral_idx matching PhysicsSystem / PaddedSystem interface."""
        return self.dihedral_idx

    @property
    def impropers(self) -> Array:
        """Alias for improper_idx matching PhysicsSystem / PaddedSystem interface."""
        return self.improper_idx

    @property
    def urey_bradley_bonds(self) -> Array:
        """Alias for urey_bradley_idx matching PhysicsSystem / PaddedSystem interface."""
        return self.urey_bradley_idx

    @property
    def cmap_torsions(self) -> Array:
        """Alias for cmap_torsion_idx matching PhysicsSystem / PaddedSystem interface."""
        return self.cmap_torsion_idx

    @property
    def nonbonded_cutoff(self) -> Array:
        """Alias for cutoff_distance matching PhysicsSystem / PaddedSystem interface."""
        return self.cutoff_distance

    @property
    def dense_excl_scale_vdw(self) -> Array | None:
        """Dense exclusion scale vdw matrix placeholder."""
        return None

    @property
    def dense_excl_scale_elec(self) -> Array | None:
        """Dense exclusion scale elec matrix placeholder."""
        return None

    @classmethod
    def from_pdb(
        cls,
        path: str,
        forcefield: str = "amber14",
    ) -> MolecularBundle:
        """Load a PDB file and build a MolecularBundle with AMBER14 parameters.

        Requires parmed. Positions in Angstrom (AKMA); masses in AKMA mass units.

        Args:
            path: Path to the PDB file.
            forcefield: Forcefield to use for parameterization. Currently only
                "amber14" is supported.

        Returns:
            MolecularBundle with all arrays padded to bucket sizes.

        Raises:
            FileNotFoundError: If path does not exist.
            ValueError: If forcefield is not supported.
            NotImplementedError: If parmed is unavailable.
        """
        from pathlib import Path as PathLib

        if not PathLib(path).exists():
            raise FileNotFoundError(f"PDB not found: {path}")

        SUPPORTED = {"amber14"}
        if forcefield not in SUPPORTED:
            raise ValueError(
                f"Unsupported forcefield '{forcefield}'. Supported: {SUPPORTED}"
            )

        try:
            import parmed
        except ImportError as e:
            raise NotImplementedError(
                "MolecularBundle.from_pdb requires parmed. Install with: uv add parmed"
            ) from e

        # Load PDB and extract structure
        struct = parmed.load_file(path)

        # Convert parmed.Structure to a system-like namespace
        system = _parmed_struct_to_system(struct)

        # Delegate to the standard factory
        from prolix.physics.system import make_bundle_from_system

        return make_bundle_from_system(system, boundary_condition="periodic")

    @classmethod
    def from_system_dict(
        cls,
        d: dict,
        boundary_condition: Literal["free", "periodic"] = "periodic",
    ) -> MolecularBundle:
        """Build MolecularBundle from a legacy system dict.

        Emits DeprecationWarning. Use MolecularBundle.from_pdb for new code.

        Args:
            d: Dict with keys: positions, masses, bonds, bond_params,
               angles, angle_params (optional: dihedrals, dihedral_params,
               water_indices, box).
            boundary_condition: "periodic" or "free".

        Returns:
            MolecularBundle with all arrays padded to bucket sizes.

        Raises:
            KeyError: If required keys are missing.
        """
        import warnings
        from types import SimpleNamespace

        from prolix.physics.system import make_bundle_from_system

        warnings.warn(
            "MolecularBundle.from_system_dict is deprecated. "
            "Use MolecularBundle.from_pdb for new code.",
            DeprecationWarning,
            stacklevel=2,
        )
        ns = SimpleNamespace(**d)
        return make_bundle_from_system(ns, boundary_condition=boundary_condition)


def _parmed_struct_to_system(struct):
    """Convert parmed.Structure to a system-like namespace for make_bundle_from_system.

    Extracts positions (Angstrom), masses, bonds, and topology information from a
    parmed Structure. Note: parmed can infer bonds from PDB connectivity, but
    parameters (k, r0 for bonds, angles, etc.) are empty unless the structure
    was loaded from a parameter file (e.g., .prmtop).

    Args:
        struct: parmed.Structure instance.

    Returns:
        SimpleNamespace with fields: positions, masses, charges, sigmas, epsilons,
        bonds, bond_params, angles, angle_params, dihedrals, dihedral_params,
        impropers, improper_params, water_indices, box_size.
    """
    from types import SimpleNamespace



    # Extract positions (Angstrom)
    positions = jnp.asarray(struct.coordinates, dtype=jnp.float32)

    # Extract masses from atoms
    masses = jnp.asarray([atom.mass for atom in struct.atoms], dtype=jnp.float32)

    # Extract charges (default 0 if not set)
    charges = jnp.asarray(
        [getattr(atom, "charge", 0.0) for atom in struct.atoms], dtype=jnp.float32
    )

    # Extract LJ parameters (sigma, epsilon) — defaults to 0 if not set
    sigmas = jnp.asarray([getattr(atom, "sigma", 0.0) for atom in struct.atoms], dtype=jnp.float32)
    epsilons = jnp.asarray([getattr(atom, "epsilon", 0.0) for atom in struct.atoms], dtype=jnp.float32)

    # Extract bonds (parmed.Bond objects store atom indices and parameters)
    if struct.bonds:
        bond_idx = jnp.asarray(
            [[b.atom1.idx, b.atom2.idx] for b in struct.bonds], dtype=jnp.int32
        )
        # Bond parameters: [k (kcal/mol/Å^2), r0 (Å)]
        # parmed stores as Bond.type.k and Bond.type.req if available
        bond_params = []
        for b in struct.bonds:
            k = getattr(b.type, "k", 0.0) if b.type else 0.0
            req = getattr(b.type, "req", 0.0) if b.type else 0.0
            bond_params.append([k, req])
        bond_params = jnp.asarray(bond_params, dtype=jnp.float32)
    else:
        bond_idx = jnp.zeros((0, 2), dtype=jnp.int32)
        bond_params = jnp.zeros((0, 2), dtype=jnp.float32)

    # Extract angles (parmed.Angle objects)
    if struct.angles:
        angle_idx = jnp.asarray(
            [[a.atom1.idx, a.atom2.idx, a.atom3.idx] for a in struct.angles],
            dtype=jnp.int32,
        )
        # Angle parameters: [k (kcal/mol/rad^2), theta0 (degrees)]
        angle_params = []
        for a in struct.angles:
            k = getattr(a.type, "k", 0.0) if a.type else 0.0
            theteq = getattr(a.type, "theteq", 0.0) if a.type else 0.0
            angle_params.append([k, theteq])
        angle_params = jnp.asarray(angle_params, dtype=jnp.float32)
    else:
        angle_idx = jnp.zeros((0, 3), dtype=jnp.int32)
        angle_params = jnp.zeros((0, 2), dtype=jnp.float32)

    # Extract proper dihedrals (parmed.Dihedral objects)
    # Note: parmed stores multiple terms per dihedral; we flatten them
    if struct.dihedrals:
        proper_dih_list = []
        dih_params_list = []
        for d in struct.dihedrals:
            # Only include proper dihedrals (improper=False or not set)
            if not getattr(d, "improper", False):
                proper_dih_list.append([d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx])
                # Dihedral params: [pk, phase, periodicity] (convert to AMBER convention)
                if d.type:
                    pk = getattr(d.type, "pk", 0.0)
                    phase = getattr(d.type, "phase", 0.0)
                    pn = getattr(d.type, "pn", 0.0)
                    # Pad to 4 params per the MolecularBundle expectation
                    dih_params_list.append([pk, phase, pn, 0.0])
                else:
                    dih_params_list.append([0.0, 0.0, 0.0, 0.0])

        if proper_dih_list:
            dihedrals = jnp.asarray(proper_dih_list, dtype=jnp.int32)
            dihedral_params = jnp.asarray(dih_params_list, dtype=jnp.float32)
        else:
            dihedrals = jnp.zeros((0, 4), dtype=jnp.int32)
            dihedral_params = jnp.zeros((0, 4), dtype=jnp.float32)
    else:
        dihedrals = jnp.zeros((0, 4), dtype=jnp.int32)
        dihedral_params = jnp.zeros((0, 4), dtype=jnp.float32)

    # Extract improper dihedrals (improper=True)
    if struct.dihedrals:
        improper_list = []
        improper_params_list = []
        for d in struct.dihedrals:
            if getattr(d, "improper", False):
                improper_list.append([d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx])
                # Improper params: [k, phase, periodicity] (3 elements)
                if d.type:
                    pk = getattr(d.type, "pk", 0.0)
                    phase = getattr(d.type, "phase", 0.0)
                    pn = getattr(d.type, "pn", 0.0)
                    improper_params_list.append([pk, phase, pn])
                else:
                    improper_params_list.append([0.0, 0.0, 0.0])

        if improper_list:
            impropers = jnp.asarray(improper_list, dtype=jnp.int32)
            improper_params = jnp.asarray(improper_params_list, dtype=jnp.float32)
        else:
            impropers = jnp.zeros((0, 4), dtype=jnp.int32)
            improper_params = jnp.zeros((0, 3), dtype=jnp.float32)
    else:
        impropers = jnp.zeros((0, 4), dtype=jnp.int32)
        improper_params = jnp.zeros((0, 3), dtype=jnp.float32)

    # Box size (PBC): parmed stores as box array [a, b, c]
    box_size = None
    if struct.box is not None and len(struct.box) >= 3:
        box_size = jnp.asarray(struct.box[:3], dtype=jnp.float32)

    # Return as SimpleNamespace (protocol compatible with make_bundle_from_system)
    return SimpleNamespace(
        positions=positions,
        masses=masses,
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        bonds=bond_idx if bond_idx.shape[0] > 0 else None,
        bond_params=bond_params if bond_params.shape[0] > 0 else None,
        angles=angle_idx if angle_idx.shape[0] > 0 else None,
        angle_params=angle_params if angle_params.shape[0] > 0 else None,
        dihedrals=dihedrals if dihedrals.shape[0] > 0 else None,
        dihedral_params=dihedral_params if dihedral_params.shape[0] > 0 else None,
        impropers=impropers if impropers.shape[0] > 0 else None,
        improper_params=improper_params if improper_params.shape[0] > 0 else None,
        box_size=box_size,
    )
