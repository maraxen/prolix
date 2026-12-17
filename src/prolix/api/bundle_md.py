"""MolecularBundle-backed energy and displacement helpers for EnsemblePlan.run().

JIT contract
------------
``bundle.n_atoms``, ``bundle.n_waters``, etc. are **dynamic scalar arrays**. Never
call ``int()`` on them inside ``jax.vmap`` / ``jit`` — that forces concretization
and extra recompiles.

Patterns:
- **Static batch prefix** (``integration_prefix: int``): host-static **atom
  bucket** length when ``can_jit_vmap_n_mols`` holds (same ``shape_spec`` /
  padded shapes; real ``n_atoms`` may differ). Passed as a closure constant
  into vmap so XLA sees a static slice, not a traced length.
- **Bucket size** (``atom_bucket_size``): from ``shape_spec`` only — compile-time
  constant per bucket.
- **Masses on stacked path**: ``masses_with_prefix`` (real ``bundle.masses``),
  never unit masses.
- **Trajectory trim**: ``trim_trajectory_positions`` uses ``int(n_atoms)`` on the
  **host** after integration (or in ``unstack_trajectories``), never mid-trace.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax_md import space

from prolix.batched_energy import (
    _angle_energy_masked,
    _bond_energy_masked,
    _cmap_energy_masked,
    _dihedral_energy_masked,
    _improper_energy_masked,
    single_padded_energy,
    single_padded_force,
    solve_ewald_alpha,
)
from prolix.constants import COULOMB_CONSTANT
from prolix.pallas_kernels import _infer_first_pure_water_block, resolve_pallas_mode
from prolix.physics.pbc import create_periodic_space
from prolix.physics.pme import make_spme_energy_fn
from prolix.types.bundles import MolecularBundle, atom_pad_length, water_pad_length
from prolix.typing import PhysicsSystem

pallas_angles_harmonic: Any = None
pallas_bonded_all_fused: Any = None
pallas_bonds_2body: Any = None
pallas_cmap_torsions: Any = None
pallas_exceptions_14: Any = None
pallas_torsions_4body: Any = None
try:
    from prolix.pallas_kernels import (
        pallas_angles_harmonic as _pallas_angles_harmonic,
    )
    from prolix.pallas_kernels import (
        pallas_bonded_all_fused as _pallas_bonded_all_fused,
    )
    from prolix.pallas_kernels import (
        pallas_bonds_2body as _pallas_bonds_2body,
    )
    from prolix.pallas_kernels import (
        pallas_cmap_torsions as _pallas_cmap_torsions,
    )
    from prolix.pallas_kernels import (
        pallas_exceptions_14 as _pallas_exceptions_14,
    )
    from prolix.pallas_kernels import (
        pallas_torsions_4body as _pallas_torsions_4body,
    )
    pallas_angles_harmonic = _pallas_angles_harmonic
    pallas_bonded_all_fused = _pallas_bonded_all_fused
    pallas_bonds_2body = _pallas_bonds_2body
    pallas_cmap_torsions = _pallas_cmap_torsions
    pallas_exceptions_14 = _pallas_exceptions_14
    pallas_torsions_4body = _pallas_torsions_4body
except ImportError:
    pass

# Match prolix.physics.bonded.make_exception_pair_energy_fn / explicit_corrections default (AKMA).
_EXCEPTION_COULOMB = COULOMB_CONSTANT


def _exception_energy_masked(
    r: jnp.ndarray,
    pairs: jnp.ndarray,
    sigmas: jnp.ndarray,
    epsilons: jnp.ndarray,
    chargeprods: jnp.ndarray,
    mask: jnp.ndarray,
    displacement_fn: space.DisplacementFn,
    *,
    use_pallas: bool | None = None,
    box: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """1-4 exception LJ+Coulomb with per-pair mask (padded EXCEPTION_BUCKETS)."""
    pallas_enabled, interpret = resolve_pallas_mode(use_pallas=use_pallas)
    if pallas_enabled and pallas_exceptions_14 is not None:
        return pallas_exceptions_14(
            r,
            pairs,
            sigmas,
            epsilons,
            chargeprods,
            mask,
            box=box,
            soft_core_lambda=1.0,
            interpret=interpret,
        )
    i = pairs[:, 0].astype(jnp.int32)
    j = pairs[:, 1].astype(jnp.int32)
    n = r.shape[0]
    # Safe gather for pad slots (mask zeros their contribution).
    i_safe = jnp.clip(i, 0, jnp.maximum(n - 1, 0))
    j_safe = jnp.clip(j, 0, jnp.maximum(n - 1, 0))
    ri = r[i_safe]
    rj = r[j_safe]
    dr = jax.vmap(displacement_fn)(ri, rj)
    active = (mask > 0) & (i >= 0) & (j >= 0) & (i < n) & (j < n) & (i != j)
    dist_raw = jnp.sqrt(jnp.sum(dr**2, axis=-1) + jnp.asarray(1e-12, dtype=r.dtype))
    dist = jnp.where(active, dist_raw, jnp.ones_like(dist_raw))
    inv_r = sigmas / dist
    inv_r6 = inv_r**6
    e_lj = jnp.asarray(4.0, dtype=r.dtype) * epsilons * (inv_r6**2 - inv_r6)
    e_coul = jnp.asarray(_EXCEPTION_COULOMB, dtype=r.dtype) * chargeprods / dist
    return jnp.sum(jnp.where(active, (e_lj + e_coul) * mask.astype(r.dtype), 0.0))


def atom_bucket_size(bundle: MolecularBundle) -> int:
    """Static padded atom count from shape_spec (compile-time constant per program).

    Args:
        bundle: MolecularBundle instance.

    Returns:
        Padded atom count for JIT compilation.
    """
    return atom_pad_length(bundle.shape_spec)


def water_bucket_size(bundle: MolecularBundle) -> int:
    """Static padded water slot count from shape_spec.

    Args:
        bundle: MolecularBundle instance.

    Returns:
        Padded water count for JIT compilation.
    """
    return water_pad_length(bundle.shape_spec)


def positions_with_prefix(bundle: MolecularBundle, prefix: int) -> jnp.ndarray:
    """Prefix slice of positions; ``prefix`` must be a host static int (not traced).

    Args:
        bundle: MolecularBundle instance.
        prefix: Host-static atom count (compile-time constant).

    Returns:
        (prefix, 3) position array.
    """
    return bundle.positions[:prefix]


def masses_with_prefix(bundle: MolecularBundle, prefix: int) -> jnp.ndarray:
    """Prefix slice of real ``bundle.masses``; ``prefix`` is host static (atom bucket).

    Args:
        bundle: MolecularBundle instance.
        prefix: Host-static atom count (compile-time constant).

    Returns:
        (prefix,) mass array.
    """
    return bundle.masses[:prefix]


def unit_masses(prefix: int, dtype) -> jnp.ndarray:
    """Unit masses for ``prefix`` atoms; ``prefix`` is host static.

    Prefer ``masses_with_prefix`` on EnsemblePlan stacked paths.
    """
    return jnp.ones(prefix, dtype=dtype)


def trim_trajectory_positions(
    positions: jnp.ndarray, bundle: MolecularBundle, *, n_real: int | None = None
) -> jnp.ndarray:
    """Trim ``(steps, bucket, 3)`` or ``(steps, n, 3)`` to real atoms (host)."""
    if n_real is None:
        raw_n = bundle.n_atoms
        n_real = raw_n if isinstance(raw_n, int) else int(jnp.asarray(raw_n))
    if int(positions.shape[1]) == n_real:
        return positions
    return positions[:, :n_real, ...]


def as_integration_scalars(
    dt: float | jnp.ndarray,
    kT: float | jnp.ndarray,
    *,
    dtype,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Promote host floats to JAX scalars for traced integration (no recompile on change)."""
    return (
        jnp.asarray(dt, dtype=dtype),
        jnp.asarray(kT, dtype=dtype),
    )


def pbc_box_for_bundle(bundle: MolecularBundle) -> jnp.ndarray | None:
    """The box vector a bundle is periodic in, or ``None`` if it is not periodic.

    Single source of truth for "is this bundle periodic, and in what box". Every
    consumer that needs to know must ask here, because the answer has to be the same
    everywhere at once.

    #4971 is what happens when it is not. ``displacement_fn_for_bundle`` below said
    "periodic" and handed back a ``shift_fn`` that wraps every atom independently into
    [0, box), while ``EnsemblePlan`` passed no box to ``settle_langevin`` at all --
    whose ``box`` parameter defaults to ``None``. That silently disabled *every* PBC
    protection in ``settle.py``: the per-atom unwrap against the previous position,
    both minimum-image corrections on the SETTLE displacement, and the post-solve
    re-wrap. Water molecules straddling a box face were split by the wrap and never
    made whole again, so SETTLE fitted a rigid body to an object up to a box across
    and launched it -- exactly the "spurious ~box-sized impulse that detonates the
    integrator at liquid density" that settle.py's own comment warns about.

    Measured on DHFR (23558 atoms, job 21969535): 1011 atoms, exactly 3 x 337 whole
    molecules, displaced 8-9 A in one step from rest with normal forces and the
    thermostat off; water fraction among them 1.0000 against a system baseline of
    0.8943, and nothing at all displaced between 0.01 and 1 A. A binary outcome,
    because being split is itself binary.
    """
    spec = bundle.shape_spec
    if spec.boundary_condition == "periodic" and spec.has_pbc:
        if getattr(spec, "is_triclinic", False):
            return bundle.box
        return jnp.diag(bundle.box)
    return None


def displacement_fn_for_bundle(
    bundle: MolecularBundle,
) -> tuple[space.DisplacementFn, space.ShiftFn]:
    """Reconstruct JAX-MD displacement and shift from bundle shape_spec."""
    box_vec = pbc_box_for_bundle(bundle)
    if box_vec is not None:
        if box_vec.ndim == 2:
            return create_periodic_space(box_vec)
        return space.periodic(box_vec)
    return space.free()


def tip3p_masses(n_waters: int, dtype=jnp.float64) -> jnp.ndarray:
    """TIP3P O-H-H masses for ``n_waters`` molecules (host ``n_waters``)."""
    per = jnp.array([15.999, 1.008, 1.008], dtype=dtype)
    return jnp.tile(per, n_waters)


def masses_for_bundle(bundle: MolecularBundle) -> jnp.ndarray:
    """Real-prefix masses for host-side single-system runs.

    Reads the bundle's own ``masses`` field directly — ``make_bundle_from_system``
    always populates it (real per-atom masses or unit-mass default). Branching on
    array *values* here would raise ``TracerBoolConversionError`` under
    ``energy_fn_from_bundle``'s ``jit`` trace — this function must stay a pure
    slice (XR-A2A3 A1).
    """
    n_atoms = int(jnp.asarray(bundle.n_atoms))
    return bundle.masses[:n_atoms]


def active_positions(bundle: MolecularBundle) -> jnp.ndarray:
    """Real atom positions (host path)."""
    n_atoms = int(jnp.asarray(bundle.n_atoms))
    return bundle.positions[:n_atoms]


def water_indices_for_integration(bundle: MolecularBundle) -> jnp.ndarray | None:
    """Water indices for SETTLE when the bundle carries waters (host check)."""
    if int(jnp.asarray(bundle.n_waters)) == 0:
        return None
    return bundle.water_indices[: int(jnp.asarray(bundle.n_waters))]


def bonded_energy_fn_from_bundle(
    bundle: MolecularBundle,
    *,
    use_pallas: bool | None = None,
) -> Callable[..., jnp.ndarray]:
    """Bonded-only energy callable compatible with settle_langevin."""
    return _bonded_energy_core(bundle, use_pallas=use_pallas)


def _bonded_energy_core(
    bundle: MolecularBundle,
    *,
    use_pallas: bool | None = None,
) -> Callable[..., jnp.ndarray]:
    disp_fn, _ = displacement_fn_for_bundle(bundle)
    pallas_enabled, interpret = resolve_pallas_mode(use_pallas=use_pallas)
    _has_pallas_bonded = (
        pallas_bonds_2body is not None
        and pallas_angles_harmonic is not None
        and pallas_torsions_4body is not None
        and pallas_cmap_torsions is not None
    )

    def energy_fn(positions: jnp.ndarray, **kwargs: object) -> jnp.ndarray:
        del kwargs
        r = positions
        mask_dtype = r.dtype
        e = jnp.array(0.0, dtype=r.dtype)
        imp_is_harm = bundle.improper_params is not None and (
            bundle.improper_params.shape[-1] == 2
            or not bool(getattr(bundle, "improper_is_periodic", True))
        )
        if pallas_enabled and pallas_bonded_all_fused is not None:
            box_vec = pbc_box_for_bundle(bundle)
            ub_idx_2 = (
                bundle.urey_bradley_idx[:, ::2]
                if bundle.urey_bradley_idx.shape[-1] == 3
                else bundle.urey_bradley_idx[:, :2]
            )
            has_cmap = bundle.cmap_coeffs is not None and bundle.cmap_indices is not None
            return pallas_bonded_all_fused(
                r,
                bonds=bundle.bond_idx,
                bond_params=bundle.bond_params,
                bond_mask=bundle.bond_mask.astype(mask_dtype),
                urey_bradley_bonds=ub_idx_2,
                urey_bradley_params=bundle.urey_bradley_params,
                urey_bradley_mask=bundle.urey_bradley_mask.astype(mask_dtype),
                angles=bundle.angle_idx,
                angle_params=bundle.angle_params,
                angle_mask=bundle.angle_mask.astype(mask_dtype),
                dihedrals=bundle.dihedral_idx,
                dihedral_params=bundle.dihedral_params[..., :3],
                dihedral_mask=bundle.dihedral_mask.astype(mask_dtype),
                impropers=bundle.improper_idx,
                improper_params=bundle.improper_params,
                improper_mask=bundle.improper_mask.astype(mask_dtype),
                improper_is_harmonic=imp_is_harm,
                cmap_torsions=bundle.cmap_torsion_idx if has_cmap else None,
                cmap_indices=bundle.cmap_indices if has_cmap else None,
                cmap_mask=bundle.cmap_mask.astype(mask_dtype) if has_cmap else None,
                cmap_coeffs=bundle.cmap_coeffs if has_cmap else None,
                box=box_vec,
                dist_eps=1e-10,
                b0_is_ji=True,
                cmap_first_is_psi=False,
                interpret=interpret,
            ).astype(r.dtype)
        if pallas_enabled and _has_pallas_bonded:
            box_vec = pbc_box_for_bundle(bundle)
            e = e + pallas_bonds_2body(
                r,
                bundle.bond_idx,
                bundle.bond_params,
                bundle.bond_mask.astype(mask_dtype),
                box=box_vec,
                dist_eps=1e-10,
                interpret=interpret,
            )
            e = e + pallas_angles_harmonic(
                r,
                bundle.angle_idx,
                bundle.angle_params,
                bundle.angle_mask.astype(mask_dtype),
                box=box_vec,
                dist_eps=1e-10,
                interpret=interpret,
            )
            dih_params = bundle.dihedral_params[..., :3]
            e = e + pallas_torsions_4body(
                r,
                bundle.dihedral_idx,
                dih_params,
                bundle.dihedral_mask.astype(mask_dtype),
                box=box_vec,
                b0_is_ji=True,
                is_harmonic=False,
                interpret=interpret,
            )
            e = e + pallas_torsions_4body(
                r,
                bundle.improper_idx,
                bundle.improper_params,
                bundle.improper_mask.astype(mask_dtype),
                box=box_vec,
                b0_is_ji=True,
                is_harmonic=imp_is_harm,
                interpret=interpret,
            )
            ub_idx_2 = bundle.urey_bradley_idx[:, ::2] if bundle.urey_bradley_idx.shape[-1] == 3 else bundle.urey_bradley_idx[:, :2]
            e = e + pallas_bonds_2body(
                r,
                ub_idx_2,
                bundle.urey_bradley_params,
                bundle.urey_bradley_mask.astype(mask_dtype),
                box=box_vec,
                dist_eps=1e-10,
                interpret=interpret,
            )
            if bundle.cmap_coeffs is not None and bundle.cmap_indices is not None:
                e = e + pallas_cmap_torsions(
                    r,
                    bundle.cmap_torsion_idx,
                    bundle.cmap_indices,
                    bundle.cmap_mask.astype(mask_dtype),
                    bundle.cmap_coeffs,
                    box=box_vec,
                    first_is_psi=False,
                    interpret=interpret,
                )
            return e
        e = e + _bond_energy_masked(
            r,
            bundle.bond_idx,
            bundle.bond_params,
            bundle.bond_mask.astype(mask_dtype),
            disp_fn,
        )
        ub_idx_2 = bundle.urey_bradley_idx[:, ::2] if bundle.urey_bradley_idx.shape[-1] == 3 else bundle.urey_bradley_idx[:, :2]
        e = e + _bond_energy_masked(
            r,
            ub_idx_2,
            bundle.urey_bradley_params,
            bundle.urey_bradley_mask.astype(mask_dtype),
            disp_fn,
        )
        e = e + _angle_energy_masked(
            r,
            bundle.angle_idx,
            bundle.angle_params,
            bundle.angle_mask.astype(mask_dtype),
            disp_fn,
        )
        dih_params = bundle.dihedral_params[..., :3]
        e = e + _dihedral_energy_masked(
            r,
            bundle.dihedral_idx,
            dih_params,
            bundle.dihedral_mask.astype(mask_dtype),
            disp_fn,
        )
        e = e + _improper_energy_masked(
            r,
            bundle.improper_idx,
            bundle.improper_params,
            bundle.improper_mask.astype(mask_dtype),
            disp_fn,
            is_harmonic=imp_is_harm,
        )
        if bundle.cmap_coeffs is not None and bundle.cmap_indices is not None:
            e = e + _cmap_energy_masked(
                r,
                bundle.cmap_torsion_idx,
                bundle.cmap_indices,
                bundle.cmap_mask.astype(mask_dtype),
                bundle.cmap_coeffs,
                disp_fn,
                first_is_psi=False,
            )
        return e

    return energy_fn


def _host_float(x: object, default: float) -> float:
    """Concrete float for PhysicsSystem static fields; default when traced."""
    try:
        return float(np.asarray(x))
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
        return default


# B1's only periodic shape class today (4-water TIP3P) uses a 30x30x30 Å box
# (scripts/benchmarks/b1_init_exec.py:_four_water_bundle). Matches the same
# scoped-default philosophy as pme_alpha's 0.34 fallback below -- not a
# general solution, but correct for every periodic system this codebase
# currently constructs. See _host_box_size's docstring for why a fallback
# is needed at all.
#
# Plain Python tuple, NOT a module-level jnp.array: a single shared JAX array
# object referenced as a fallback across many different jax.jit trace
# contexts (e.g. repeated EnsemblePlan.run() calls under vmap, as happens in
# _run_stacked_dispatch) can trigger "leaked tracer" errors from a later
# trace picking up a stale reference tied to an earlier, already-exited
# trace. Constructing a fresh jnp.array from this tuple inside
# _host_box_size on every call avoids any possibility of that -- found while
# testing solvate_protein_to_bundle under real stacked dispatch (2+
# heterogeneous solvated proteins), where it reproduces reliably; B1's
# water class never triggered it, likely because its box_size fallback
# path is exercised far less variably (single topology, not a genuine mix).
_DEFAULT_PBC_BOX_SIZE = (30.0, 30.0, 30.0)


def _host_box_size(bundle: MolecularBundle, default: tuple[float, float, float]) -> np.ndarray:
    """Concrete (3,) box size for PhysicsSystem's static box_size field.

    ``MolecularBundle.box`` is deliberately a DYNAMIC field (see
    ``MolecularBundle``'s docstring: "All topology arrays are DYNAMIC ... to
    avoid XLA recompilation per distinct topology") -- but ``PhysicsSystem.
    box_size`` is ``eqx.field(static=True)``, since real FFT grid dimensions
    genuinely depend on its concrete value. Under EnsemblePlan's stacked/
    vmapped N_MOLS dispatch (B1's real production path for any B > 1), the
    per-bundle ``bundle.box`` a caller sees inside the vmapped closure is a
    BatchTracer, not a concrete array, regardless of whether every replica in
    the stack is physically identical (which they are, for a shape-class
    group built by tiling one template -- vmap doesn't know that a priori).

    Before this fix, ``box_size`` was derived unconditionally
    (``jnp.diag(bundle.box)``) with no fallback -- assigning a live tracer
    into a field declared ``static=True`` (silently, no error at
    construction time; Equinox just warns). Downstream, ``jax.grad``'s
    ``jax.eval_shape`` probe caught the resulting ``ConcretizationTypeError``
    correctly (that was the intended, documented case), but the SAME
    exception fires on every REAL evaluation too (not just the probe) once
    box_size is a real tracer -- and ``single_padded_energy``'s except clause
    (necessarily broad, to catch the probe) silently swallowed it every time,
    meaning PME reciprocal-space energy never actually executed for any
    multi-bundle stacked dispatch. Confirmed via 4 independent tests
    (research record 260717_pme_reciprocal_silently_disabled_under_stacked_dispatch):
    real ``EnsemblePlan.run()`` trajectories were bit-identical regardless of
    ``pme_alpha`` whenever dispatched through the stacked (B > 1) path, while
    single-bundle dispatch and hand-wired settle_langevin calls both showed
    genuine PME sensitivity.

    Mirrors the existing ``_host_float`` fallback pattern (already used for
    ``pme_alpha``/``nonbonded_cutoff`` below) rather than introducing a new
    approach -- same accepted tradeoff, same limitation: this is correct for
    every periodic system this codebase currently constructs, not a general
    fix for arbitrarily-varying box sizes within one stacked group.
    """
    if getattr(bundle.shape_spec, "is_triclinic", False):
        try:
            box_arr = np.asarray(bundle.box, dtype=np.float64)
            return np.array(
                [[float(box_arr[i, j]) for j in range(3)] for i in range(3)],
                dtype=np.float64,
            )
        except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
            return np.diag(np.array(default, dtype=np.float64))
    try:
        box_np = np.asarray(bundle.box, dtype=np.float64)
        diag = np.diag(box_np) if box_np.ndim == 2 else box_np
        # jnp.diag itself never raises under tracing (it's a normal traced op)
        # -- force concretization per-element via float(), mirroring
        # _host_float, so a traced bundle.box is actually detected here
        # rather than silently propagating as a "static" tracer.
        #
        # Returns a plain numpy array, NOT jnp.array (debt 770 follow-up):
        # constructing via jnp.array here still produces a DynamicJaxprTracer
        # Python object whenever this runs inside an active trace (e.g. every
        # single MD step, since physics_system_from_bundle -> _host_box_size
        # is called fresh inside lax.while_loop's per-step body) -- even
        # though its inputs (float(diag[i])) are genuinely concrete Python
        # floats by this point. np.asarray()/float() calls downstream (the
        # debt-770 PME-grid-sizing workaround) then fail with
        # TracerArrayConversionError regardless of the underlying value's
        # concreteness. A plain numpy array has no such tracer wrapping --
        # jax arithmetic downstream (dr / sys.box_size etc.) accepts numpy
        # operands transparently, and this matches box_size's actual intent
        # as PhysicsSystem's eqx.field(static=True) value (a static Python/
        # numpy value, not a live jax array -- exactly what equinox's own
        # "A JAX array is being set as static!" warning was flagging).
        return np.array([float(diag[0]), float(diag[1]), float(diag[2])])
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
        return np.array(default)


def _dense_excl_matrices_from_bundle(
    bundle: MolecularBundle,
    n_atoms: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build (N, N) exclusion scale matrices from padded pair lists (JIT-safe).

    ``n_atoms`` must be a host-static int (positions prefix / bucket slice).
    Invalid or masked pairs leave the corresponding entries at 1.0.
    """
    dense_vdw = jnp.ones((n_atoms, n_atoms), dtype=jnp.float32)
    dense_elec = jnp.ones((n_atoms, n_atoms), dtype=jnp.float32)
    pairs = bundle.excl_indices
    i = pairs[:, 0]
    j = pairs[:, 1]
    valid = (
        bundle.excl_mask
        & (i >= 0)
        & (j >= 0)
        & (i < n_atoms)
        & (j < n_atoms)
    )
    i_safe = jnp.clip(i, 0, max(n_atoms - 1, 0))
    j_safe = jnp.clip(j, 0, max(n_atoms - 1, 0))
    sv = jnp.where(valid, bundle.excl_scales_vdw.astype(jnp.float32), 1.0)
    se = jnp.where(valid, bundle.excl_scales_elec.astype(jnp.float32), 1.0)
    # Keep ones for invalid slots: only write when valid.
    dense_vdw = dense_vdw.at[i_safe, j_safe].set(
        jnp.where(valid, sv, dense_vdw[i_safe, j_safe])
    )
    dense_vdw = dense_vdw.at[j_safe, i_safe].set(
        jnp.where(valid, sv, dense_vdw[j_safe, i_safe])
    )
    dense_elec = dense_elec.at[i_safe, j_safe].set(
        jnp.where(valid, se, dense_elec[i_safe, j_safe])
    )
    dense_elec = dense_elec.at[j_safe, i_safe].set(
        jnp.where(valid, se, dense_elec[j_safe, i_safe])
    )
    return dense_vdw, dense_elec


def physics_system_from_bundle(
    bundle: MolecularBundle,
    positions: jnp.ndarray | None = None,
    pme_grid_points: int = 64,
    *,
    build_dense_exclusions: bool = True,
    knob_surface: object | None = None,
) -> PhysicsSystem:
    """Reconstruct a PhysicsSystem view for ``single_padded_energy``.

    ``positions.shape[0]`` must be host-static (integration prefix or host trim).
    Topology uses padded arrays + masks — never ``int(bundle.n_*)`` — so this
    path is safe under ``jax.vmap`` / stacked N_MOLS dispatch.

    ``pme_grid_points`` sets the FFT grid resolution for PME electrostatics
    (default 64; override for comparisons against simulations run with different grids).

    ``build_dense_exclusions`` controls whether to build (N, N) exclusion scale
    matrices. These cost O(N²) memory (~4.4 GB at N=23,558) and are rebuilt on
    every force call inside the jitted MD loop. Only the dense direct-space path
    in ``batched_energy`` reads them; the flash and neighbor-list direct-space
    kernels use the sparse ``excl_indices`` pair list instead. Set to False to
    avoid the allocation when using flash or neighbor-list paths. Default is True
    to preserve existing behavior for all callers.
    """
    bundle_pos = bundle.positions
    if positions is None:
        positions = bundle_pos
    n = int(positions.shape[0])
    n_real = jnp.asarray(bundle.n_atoms, dtype=jnp.int32)

    def _slice1(arr):
        return arr[:n]

    dih_params = bundle.dihedral_params
    if dih_params.ndim == 3:
        flat_dih = dih_params.reshape(-1, dih_params.shape[-1])
    else:
        flat_dih = dih_params[..., :3]

    imp_params = bundle.improper_params
    if imp_params.ndim == 3:
        flat_imp = imp_params.reshape(-1, imp_params.shape[-1])
    else:
        flat_imp = imp_params[..., :3]

    is_periodic = (
        bundle.shape_spec.boundary_condition == "periodic"
        and bundle.shape_spec.has_pbc
    )
    box_size = None
    if is_periodic:
        box_size = _host_box_size(bundle, _DEFAULT_PBC_BOX_SIZE)
        # _host_box_size now returns plain numpy (debt 770 follow-up), so
        # this dtype check/cast is host-side numpy, not a jax op -- it never
        # re-taints box_size into a per-step tracer the way an unconditional
        # jnp .astype() call used to (see _host_box_size's docstring). Kept
        # only as a safety net for a bundle whose positions/box precision
        # genuinely differ (bench_dhfr_parity.py's _build_bundle_from_sys_data
        # now keeps them consistent, making this a no-op in practice).
        if box_size.dtype != positions.dtype:
            box_size = box_size.astype(positions.dtype)

    # Build O(N²) exclusion matrices only if requested. Flash and NL kernels
    # use sparse excl_indices; only dense direct-space path needs these.
    if build_dense_exclusions:
        dense_vdw, dense_elec = _dense_excl_matrices_from_bundle(bundle, n)
    else:
        dense_vdw, dense_elec = None, None

    # Padding-safe pair-list exclusions for the PME reciprocal-space correction
    # (_pme_reciprocal_and_corrections in batched_energy.py) -- the dense direct-
    # space path above doesn't need this (it already has dense_vdw/dense_elec),
    # but the PME correction requires a per-pair (i, j) list, and MUST be
    # precomputed here (bundle-construction time, always concrete/host-side) --
    # unlike box_size/pme_alpha above, there's no viable trace-time fallback:
    # the natural way to derive per-pair exclusions from raw bonds
    # (topology.find_bonded_exclusions) is pure Python/numpy graph traversal,
    # fundamentally unable to run under jax.vmap/jit tracing at all. Reusing
    # bundle.excl_indices/excl_scales_elec here (already correctly populated
    # host-side at bundle construction, already vmap-safe) avoids needing that
    # traversal a second time. Padding rows are redirected to index `n`
    # (guaranteed out-of-bounds, safely excluded by any `< n_atoms` bounds
    # check) rather than left as whatever sentinel bundle.excl_mask marks --
    # same defensive pattern as _scatter_water_target's padding-row redirect
    # for SETTLE (B1-SETTLE-STACK, .praxia/docs/specs/260715_b1-settle-stack.md).
    excl_pair_indices = jnp.where(
        bundle.excl_mask[:, None], bundle.excl_indices, n
    )

    # Per-atom-row exclusions (debt 765) for NL/flash kernels -- distinct from
    # the pair-list excl_pair_indices above, which only the PME exclusion
    # correction reads. Populated at bundle-construction time
    # (make_bundle_from_system, host-side, debt 765) -- None if the bundle
    # was built without an exclusion_spec (no NL/flash kernel support for
    # that bundle yet; matches every existing None-check consumer).
    excl_dense_indices = (
        _slice1(bundle.excl_dense_indices)
        if bundle.excl_dense_indices is not None
        else None
    )
    excl_dense_scales_vdw = (
        _slice1(bundle.excl_dense_scales_vdw)
        if bundle.excl_dense_scales_vdw is not None
        else None
    )
    excl_dense_scales_elec = (
        _slice1(bundle.excl_dense_scales_elec)
        if bundle.excl_dense_scales_elec is not None
        else None
    )

    # Static PhysicsSystem floats: concrete on host; defaults when traced under vmap.
    # Free-space (no PBC) never takes the PME branch; cutoff default matches AKMA tip3p.
    # PBC fallback is 0.34, matching prolix.physics.system.make_energy_fn's canonical
    # default_pme_alpha (system.py:123) -- NOT an arbitrary choice. bundle.pme_alpha is
    # a per-bundle scalar that becomes a traced value under vmap (e.g. B1's stacked/
    # N_MOLS dispatch, replicas batched via vmap), so _host_float's exception-based
    # fallback fires on every such call, silently discarding whatever concrete alpha
    # the bundle was actually constructed with. Before this fix the fallback was 0.3,
    # which silently disagreed with the 0.34 callers (e.g. scripts/benchmarks/
    # b1_init_exec.py's _four_water_bundle) explicitly configure -- found via
    # B1-NONBONDED-PARITY code review (.praxia/docs/specs/260715_b1-nonbonded-parity.md):
    # a parity test validated 0.34 through a non-vmapped single-bundle call, which does
    # not exercise this fallback at all, so it did not catch that the real vmapped B1
    # dispatch would silently use a different (and disagreeing-with-OpenMM) alpha.
    pme_alpha = _host_float(bundle.pme_alpha, 0.0 if not is_periodic else 0.34)
    nonbonded_cutoff = _host_float(bundle.cutoff_distance, 0.0 if not is_periodic else 9.0)
    ub_idx_2 = (
        bundle.urey_bradley_idx[:, ::2]
        if bundle.urey_bradley_idx.shape[-1] == 3
        else bundle.urey_bradley_idx[:, :2]
    )
    water_r_oh = _host_float(bundle.water_r_OH, 0.9572) if bundle.water_r_OH is not None else 0.9572
    water_r_hh = _host_float(bundle.water_r_HH, 1.5139) if bundle.water_r_HH is not None else 1.5139

    extra_kwargs: dict[str, Any] = {}
    if knob_surface is not None:
        lowered = lower_knob_surface(knob_surface)
        if lowered.get("cutoff_angstrom") is not None:
            nonbonded_cutoff = float(lowered["cutoff_angstrom"])
        ks_nb_attr = getattr(knob_surface, "nonbonded", knob_surface)
        if getattr(ks_nb_attr, "pme_alpha", None) is not None or (
            getattr(bundle, "pme_alpha", None) is None and is_periodic
        ):
            pme_alpha = float(lowered.get("pme_alpha", pme_alpha))
        extra_kwargs.update(
            {
                "lj_switch_width": float(lowered.get("switch_width_angstrom", 0.0)),
                "use_dispersion_correction": bool(lowered.get("dispersion_correction", True)),
                "electrostatic_method": str(lowered.get("nonbonded_method", "pme")),
                "reaction_field_dielectric": float(lowered.get("reaction_field_dielectric", 78.3)),
                "dsf_alpha": float(lowered.get("dsf_alpha") or 0.2),
                "solvent_dielectric": float(lowered.get("solvent_dielectric", 78.5)),
                "solute_dielectric": float(lowered.get("solute_dielectric", 1.0)),
                "dielectric_offset": float(lowered.get("dielectric_offset_angstrom", 0.09)),
                "surface_tension": float(lowered.get("surface_tension_kcal_mol_a2", 0.005)),
                "softcore_alpha": float(lowered.get("softcore_alpha", 0.5)),
                "softcore_exponent": int(lowered.get("softcore_exponent", 2)),
                "cosolvent_repulsive_eps": float(lowered.get("repulsive_eps_kcal", 0.01)),
                "cosolvent_repulsive_r0": float(lowered.get("repulsive_r0_angstrom", 10.0)),
                "cosolvent_repulsive_cutoff": float(lowered.get("repulsive_cutoff_angstrom", 9.0)),
                "deduplicate_interaction_groups": bool(lowered.get("deduplicate_interaction_groups", False)),
                "pme_grid_dims": lowered.get("pme_grid_dims"),
            }
        )

    return PhysicsSystem(
            positions=positions,
            charges=_slice1(bundle.charges),
            sigmas=_slice1(bundle.sigmas),
            epsilons=_slice1(bundle.epsilons),
            radii=_slice1(bundle.radii),
            scaled_radii=_slice1(bundle.scaled_radii),
            masses=bundle.masses[:n],
            element_ids=jnp.zeros(n, dtype=jnp.int32),
            atom_mask=_slice1(bundle.atom_mask),
            is_hydrogen=jnp.zeros(n, dtype=bool),
            is_backbone=jnp.zeros(n, dtype=bool),
            is_heavy=_slice1(bundle.atom_mask),
            protein_atom_mask=jnp.zeros(n, dtype=bool),
            water_atom_mask=jnp.zeros(n, dtype=bool),
            bonds=bundle.bond_idx,
            bond_params=bundle.bond_params,
            bond_mask=bundle.bond_mask,
            angles=bundle.angle_idx,
            angle_params=bundle.angle_params,
            angle_mask=bundle.angle_mask,
            dihedrals=bundle.dihedral_idx,
            dihedral_params=flat_dih,
            dihedral_mask=bundle.dihedral_mask,
            impropers=bundle.improper_idx,
            improper_params=flat_imp,
            improper_mask=bundle.improper_mask,
            urey_bradley_bonds=ub_idx_2,
            urey_bradley_params=bundle.urey_bradley_params,
            urey_bradley_mask=bundle.urey_bradley_mask,
            water_indices=bundle.water_indices,
            water_mask=bundle.water_mask,
            water_r_OH=water_r_oh,
            water_r_HH=water_r_hh,
            n_real_atoms=jnp.minimum(jnp.asarray(n, dtype=jnp.int32), n_real),
            n_padded_atoms=n,
            box_size=box_size,
            pme_alpha=pme_alpha,
            pme_grid_points=pme_grid_points,
            nonbonded_cutoff=nonbonded_cutoff,
            dense_excl_scale_vdw=dense_vdw,
            dense_excl_scale_elec=dense_elec,
            excl_indices=excl_dense_indices,
            excl_scales_vdw=excl_dense_scales_vdw,
            excl_scales_elec=excl_dense_scales_elec,
            excl_pair_indices=excl_pair_indices,
            excl_pair_scales_vdw=bundle.excl_scales_vdw,
            excl_pair_scales_elec=bundle.excl_scales_elec,
            exception_pairs=bundle.exception_pairs,
            exception_sigmas=bundle.exception_sigmas,
            exception_epsilons=bundle.exception_epsilons,
            exception_chargeprods=bundle.exception_chargeprods,
            exception_mask=bundle.exception_mask,
            cmap_torsions=bundle.cmap_torsion_idx,
            cmap_energy_grids=bundle.cmap_energy_grids,
            cmap_indices=bundle.cmap_indices,
            cmap_mask=bundle.cmap_mask,
            cmap_coeffs=bundle.cmap_coeffs,
            constraint_pairs=bundle.constraint_pairs,
            constraint_lengths=bundle.constraint_lengths,
            constraint_mask=bundle.constraint_mask,
            cosolvent_mol_id=(
                _slice1(bundle.molecule_id)
                if (bool(getattr(bundle.shape_spec, "has_real_cosolvents", False)) and bundle.molecule_id is not None)
                else None
            ),
            cosolvent_group_id=(
                _slice1(bundle.cosolvent_group_id)
                if (bool(getattr(bundle.shape_spec, "has_real_cosolvents", False)) and bundle.cosolvent_group_id is not None)
                else None
            ),
            **extra_kwargs,
        )


def energy_fn_from_bundle(
    bundle: MolecularBundle,
    *,
    include_nonbonded: bool = True,
    lj_switch_width: float = 0.0,
    pme_grid_points: int = 64,
    build_dense_exclusions: bool = True,
    use_dispersion_correction: bool = True,
    use_pallas: bool | None = None,
    use_pallas_pme: bool | None = None,
    excl_mode: str = "table",
    first_pure_water_block: int | None = None,
    return_forces: bool = False,
) -> Callable[..., jnp.ndarray]:
    """Total energy from bundle fields (bonded + optional nonbonded via ``single_padded_energy``).

    Includes AMBER 1-4 ``exception_*`` pair energy when present (XR-PARITY-OMM-PROTEIN).
    ``lj_switch_width`` is closed over (OpenMM LJ switch; 0 disables).
    ``pme_grid_points`` sets the FFT grid resolution for PME electrostatics
    (default 64; override for comparisons against simulations run with different grids).
    ``use_dispersion_correction=False`` omits the isotropic LJ dispersion tail, for
    comparisons against OpenMM systems built with ``setUseDispersionCorrection(False)``.

    ``build_dense_exclusions=False`` skips the two ``(N, N)`` dense exclusion-scale
    matrices (~4.4 GB at N=23,558, rebuilt on every call inside the jitted MD loop).
    Only the dense direct-space branch reads them -- ``single_padded_energy``'s
    ``neighbor is not None`` branch uses the sparse ``excl_indices``/``excl_scales_*``
    instead (see ``batched_energy.py``: the dense reads are confined to the ``else``
    arm). Pass ``False`` whenever this energy function will always be called with a
    bound ``neighbor``; passing it while still using the dense path would silently
    fall back to rebuilding the matrices per step via ``_build_dense_exclusion_scales``.
    """
    _ret_forces = bool(return_forces)
    if not include_nonbonded:
        _b_fn = bonded_energy_fn_from_bundle(bundle, use_pallas=use_pallas)
        if _ret_forces:
            return lambda pos, **_kw: -jax.grad(_b_fn)(pos)
        return _b_fn

    disp_fn, _ = displacement_fn_for_bundle(bundle)
    _lj_sw = float(lj_switch_width)
    _pme_grid = int(pme_grid_points)
    _build_dense = bool(build_dense_exclusions)
    _use_disp = bool(use_dispersion_correction)
    _excl_mode = str(excl_mode)
    _base_sys = (
        physics_system_from_bundle(
            bundle,
            bundle.positions,
            pme_grid_points=_pme_grid,
            build_dense_exclusions=_build_dense,
        )
        if getattr(bundle, "positions", None) is not None
        else None
    )
    if first_pure_water_block is not None:
        _first_pw_blk: int | None = int(first_pure_water_block)
    elif _base_sys is not None:
        _first_pw_blk = _infer_first_pure_water_block(
            int(_base_sys.n_padded_atoms),
            (
                (_base_sys.bonds, _base_sys.bond_mask, 2),
                (_base_sys.urey_bradley_bonds, _base_sys.urey_bradley_mask, 3),
                (_base_sys.angles, _base_sys.angle_mask, 3),
                (_base_sys.dihedrals, _base_sys.dihedral_mask, 4),
                (_base_sys.impropers, _base_sys.improper_mask, 4),
                (getattr(_base_sys, "exception_pairs", None), getattr(_base_sys, "exception_mask", None), 2),
                (_base_sys.cmap_torsions, _base_sys.cmap_mask, 8),
            ),
        )
    else:
        _first_pw_blk = None

    _base_pme_force_fn = None
    _base_sys_f32 = None
    if _base_sys is not None and _ret_forces:
        _rep_kw: dict[str, object] = {}
        if (
            _base_sys.urey_bradley_bonds is not None
            and _base_sys.urey_bradley_params is not None
            and _base_sys.urey_bradley_bonds.shape[-2] > 0
        ):
            _bi = jnp.asarray(_base_sys.bonds[..., :, :2], dtype=jnp.int32)
            _bp = jnp.asarray(_base_sys.bond_params, dtype=_base_sys.positions.dtype)
            _bm = (
                jnp.ones(_bi.shape[:-1], dtype=_base_sys.positions.dtype)
                if _base_sys.bond_mask is None
                else jnp.asarray(_base_sys.bond_mask, dtype=_base_sys.positions.dtype)
            )
            _ui = jnp.asarray(_base_sys.urey_bradley_bonds[..., :, :2], dtype=jnp.int32)
            _up = jnp.asarray(_base_sys.urey_bradley_params, dtype=_base_sys.positions.dtype)
            _um = (
                jnp.ones(_ui.shape[:-1], dtype=_base_sys.positions.dtype)
                if _base_sys.urey_bradley_mask is None
                else jnp.asarray(_base_sys.urey_bradley_mask, dtype=_base_sys.positions.dtype)
            )
            _rep_kw["bonds"] = jnp.concatenate([_bi, _ui], axis=-2) if _bi.shape[-2] > 0 else _ui
            _rep_kw["bond_params"] = jnp.concatenate([_bp, _up], axis=-2) if _bp.shape[-2] > 0 else _up
            _rep_kw["bond_mask"] = jnp.concatenate([_bm, _um], axis=-1) if _bm.shape[-1] > 0 else _um
            _rep_kw["urey_bradley_bonds"] = jnp.zeros((0, 2), dtype=jnp.int32)
            _rep_kw["urey_bradley_params"] = jnp.zeros((0, 2), dtype=_base_sys.positions.dtype)
            _rep_kw["urey_bradley_mask"] = jnp.zeros((0,), dtype=jnp.bool_)
        _imp_harm = _base_sys.improper_params is not None and (
            _base_sys.improper_params.shape[-1] == 2
            or not bool(getattr(_base_sys, "improper_is_periodic", True))
        )
        if (
            not _imp_harm
            and _base_sys.impropers is not None
            and _base_sys.improper_params is not None
            and _base_sys.impropers.shape[-2] > 0
        ):
            _di = jnp.asarray(_base_sys.dihedrals[..., :, :4], dtype=jnp.int32)
            _dp = jnp.asarray(_base_sys.dihedral_params[..., :3], dtype=_base_sys.positions.dtype)
            _dm = (
                jnp.ones(_di.shape[:-1], dtype=_base_sys.positions.dtype)
                if _base_sys.dihedral_mask is None
                else jnp.asarray(_base_sys.dihedral_mask, dtype=_base_sys.positions.dtype)
            )
            _ii = jnp.asarray(_base_sys.impropers[..., :, :4], dtype=jnp.int32)
            _ip = jnp.asarray(_base_sys.improper_params[..., :3], dtype=_base_sys.positions.dtype)
            _im = (
                jnp.ones(_ii.shape[:-1], dtype=_base_sys.positions.dtype)
                if _base_sys.improper_mask is None
                else jnp.asarray(_base_sys.improper_mask, dtype=_base_sys.positions.dtype)
            )
            _rep_kw["dihedrals"] = jnp.concatenate([_di, _ii], axis=-2) if _di.shape[-2] > 0 else _ii
            _rep_kw["dihedral_params"] = jnp.concatenate([_dp, _ip], axis=-2) if _dp.shape[-2] > 0 else _ip
            _rep_kw["dihedral_mask"] = jnp.concatenate([_dm, _im], axis=-1) if _dm.shape[-1] > 0 else _im
            _rep_kw["impropers"] = jnp.zeros((0, 4), dtype=jnp.int32)
            _rep_kw["improper_params"] = jnp.zeros((0, 3), dtype=_base_sys.positions.dtype)
            _rep_kw["improper_mask"] = jnp.zeros((0,), dtype=jnp.bool_)
        if _rep_kw:
            _base_sys = _base_sys.replace(**_rep_kw)
        if _base_sys.positions.dtype == jnp.float64:
            _base_sys_f32 = jax.tree.map(
                lambda x: x.astype(jnp.float32)
                if (hasattr(x, "dtype") and x.dtype == jnp.float64)
                else x,
                _base_sys,
            )
        _elec_m = str(getattr(_base_sys, "electrostatic_method", "pme")).lower()
        if _base_sys.box_size is not None and _base_sys.pme_alpha > 0.0 and _elec_m == "pme":
            try:
                _b_np = np.asarray(_base_sys.box_size, dtype=np.float64)
                _d_np = np.diag(_b_np) if _b_np.ndim == 2 else _b_np
                _mean_l = float(np.mean(_d_np))
                _gp = int(_base_sys.pme_grid_points)
                _gs = _mean_l / float(max(_gp, 1))
                _eff_pme = use_pallas_pme if use_pallas_pme is not None else use_pallas
                _base_pme_force_fn = make_spme_energy_fn(
                    box_size=_base_sys.box_size,
                    alpha=float(_base_sys.pme_alpha),
                    grid_spacing=_gs,
                    use_pallas_pme=_eff_pme,
                    n_atoms=int(_base_sys.n_padded_atoms),
                    return_forces=True,
                )
            except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
                _base_pme_force_fn = None

    def energy_fn(positions: jnp.ndarray, **kwargs: object) -> jnp.ndarray:
        # `neighbor` (debt 760's NL path, see single_padded_energy's docstring)
        # is the only kwarg this energy function understands -- forward it
        # through. Everything else is dropped, matching prior behavior (this
        # closure is called via jax_md's canonicalize_force/eval_shape probing,
        # which may pass conventional extra kwargs like `t`/`box` this function
        # doesn't use).
        neighbor = kwargs.pop("neighbor", None)
        dyn_box = kwargs.pop("box", None)
        pme_cached_force = cast("jax.Array | None", kwargs.pop("pme_cached_force", None))
        return_pme_force = bool(kwargs.pop("return_pme_force", False))
        del kwargs
        use_base_exact = (
            _base_sys is not None
            and int(positions.shape[0]) == _base_sys.n_padded_atoms
            and (_base_sys.box_size is None or _base_sys.box_size.dtype == positions.dtype)
        )
        use_base_f32 = (
            not use_base_exact
            and _base_sys_f32 is not None
            and int(positions.shape[0]) == _base_sys_f32.n_padded_atoms
            and positions.dtype == jnp.float32
        )
        use_base = use_base_exact or use_base_f32
        if use_base_exact and _base_sys is not None:
            sys = _base_sys.replace(positions=positions)
        elif use_base_f32 and _base_sys_f32 is not None:
            sys = _base_sys_f32.replace(positions=positions)
        else:
            sys = physics_system_from_bundle(
                bundle,
                positions,
                pme_grid_points=_pme_grid,
                build_dense_exclusions=_build_dense,
            )
        cur_disp_fn = disp_fn
        if dyn_box is not None:
            dyn_box_arr = jnp.asarray(dyn_box)
            cur_disp_fn, _ = (
                create_periodic_space(dyn_box_arr)
                if dyn_box_arr.ndim == 2
                else space.periodic(dyn_box_arr)
            )
            sys = sys.replace(box_size=dyn_box)
        return single_padded_energy(
            sys,
            cur_disp_fn,
            implicit_solvent=bool(bundle.shape_spec.has_implicit_solvent),
            neighbor=neighbor,
            lj_switch_width=_lj_sw,
            use_dispersion_correction=_use_disp,
            use_pallas=use_pallas,
            use_pallas_pme=use_pallas_pme,
            excl_mode=_excl_mode,
            first_pure_water_block=_first_pw_blk,
            return_forces=_ret_forces,
            pme_force_fn=(_base_pme_force_fn if (use_base and dyn_box is None) else None),
            pme_cached_force=pme_cached_force,
            return_pme_force=return_pme_force,
        )

    return energy_fn


def force_fn_from_bundle(
    bundle: MolecularBundle,
    *,
    flash_tile_size: int = 256,
    flash_remat: bool = True,
    use_pallas: bool | None = None,
    use_pallas_pme: bool | None = None,
    excl_mode: str = "table",
) -> Callable[..., jnp.ndarray]:
    """Analytical/FlashMD forces from bundle fields (debt 761).

    Drop-in force-returning alternative to ``energy_fn_from_bundle`` for
    ``settle_langevin``'s ``energy_or_force_fn`` parameter (auto-detected via
    ``jax.eval_shape``'s output shape in ``_make_settle_compatible_force_fn`` /
    ``make_force_fn_like_canonicalize`` -- a force-shaped ``(N, 3)`` return
    skips the dense-energy autodiff pass entirely). Uses
    ``single_padded_force(..., use_flash=True)`` -- FlashMD's tiled,
    checkpointed direct-space kernel (``flash_explicit_forces``) -- instead
    of ``jax.grad`` through ``single_padded_energy``'s dense O(N^2) energy.
    The AMBER 1-4 exception term is evaluated directly inside
    ``single_padded_force`` via ``sys.exception_*``.

    Verified (2026-07-19) to float32 precision (rel diff ~1.3e-5) against
    ``-jax.grad(energy_fn_from_bundle(bundle))`` on real periodic,
    PME-solvated 1VII/2GB1 bundles (see
    ``tests/physics/test_flash_dense_parity.py`` and
    ``.praxia/docs/decisions/260717_b1-connect-existing-engines-scope.md``).
    Raises for bundle shapes outside that verified scope rather than silently
    using an unvalidated path: implicit-solvent (``flash_explicit_forces``/
    ``flash_nonbonded_forces`` have no GB term at all) and non-periodic/vacuum
    bundles (the ``flash_nonbonded_forces`` branch was never benchmarked or
    parity-tested).
    """
    if bundle.shape_spec.has_implicit_solvent:
        raise ValueError(
            "force_fn_from_bundle (debt 761 FlashMD path) does not support "
            "implicit-solvent (GB) bundles -- flash_explicit_forces/"
            "flash_nonbonded_forces have no GB term. Use energy_fn_from_bundle "
            "(autodiff path) for implicit-solvent systems."
        )
    if not bundle.shape_spec.has_pbc:
        raise ValueError(
            "force_fn_from_bundle (debt 761 FlashMD path) is only verified for "
            "periodic explicit-solvent/PME bundles -- the vacuum "
            "flash_nonbonded_forces branch was not benchmarked or "
            "parity-tested. Use energy_fn_from_bundle (autodiff path) for "
            "vacuum/non-periodic systems."
        )

    disp_fn, _ = displacement_fn_for_bundle(bundle)
    del use_pallas_pme, excl_mode

    def force_fn(positions: jnp.ndarray, **kwargs: object) -> jnp.ndarray:
        # single_padded_force has no neighbor-list branch (debt 761 is scoped
        # to the dense flash path only) -- callers must not combine
        # use_flash_forces with use_neighbor_list (EnsemblePlan.run() raises
        # before this is ever reached with a real NL request), so any
        # incoming kwargs here are jax_md probing artifacts
        # (eval_shape/canonicalize_force), matching energy_fn_from_bundle's
        # own "everything else is dropped" contract.
        del kwargs
        # Avoid per-step O(N²) allocation: flash kernel uses sparse excl_indices.
        sys = physics_system_from_bundle(bundle, positions, build_dense_exclusions=False)
        return single_padded_force(
            sys,
            disp_fn,
            implicit_solvent=False,
            explicit_solvent=True,
            use_flash=True,
            flash_tile_size=flash_tile_size,
            flash_remat=flash_remat,
            use_pallas=use_pallas,
        )

    return force_fn


def lower_knob_surface(
    surface: object,
    *,
    nonbonded_config: object | None = None,
) -> dict[str, Any]:
    """Lower a :class:`~prolix.knob_surface.KnobSurface` into consumer runtime kwargs.

    Reads all 9 sub-surfaces of ``KnobSurface`` (plus optional ``NonbondedConfig`` /
    ``NeighborListConfig`` overrides) and returns a normalized dictionary of
    consumer configuration kwargs for ``PhysicsSystem``, ``EnsemblePlan``,
    barostats, softcore minimizers, cosolvent packers, and collective-variable
    biases. Raises ``NotImplementedError`` if ``barostat.anisotropic`` is ``True``.
    """
    thermostat = getattr(surface, "thermostat", surface)
    barostat = getattr(surface, "barostat", surface)
    nonbonded = getattr(surface, "nonbonded", surface)
    implicit_solvent = getattr(surface, "implicit_solvent", surface)
    constraints = getattr(surface, "constraints", surface)
    cosolvent = getattr(surface, "cosolvent", surface)
    softcore = getattr(surface, "softcore_restraints", surface)
    cv_bias = getattr(surface, "cv_bias", surface)
    pallas = getattr(surface, "pallas", surface)

    if bool(getattr(barostat, "anisotropic", False)):
        raise NotImplementedError(
            "Anisotropic barostat is not supported in Prolix; set anisotropic=False."
        )

    nb_engine = getattr(nonbonded_config, "engine", None)
    nl_cfg = getattr(nonbonded_config, "neighbor_list", None)
    nl_switch = (
        getattr(nl_cfg, "switch_width", None)
        if nl_cfg is not None
        else None
    )
    eff_switch_width = (
        float(nl_switch)
        if nl_switch is not None
        else float(getattr(nonbonded, "switch_width_angstrom", 0.0))
    )
    raw_cmm = getattr(thermostat, "cmm_frequency", 1)
    raw_nb_k_splits = getattr(pallas, "nb_k_splits", None)
    raw_tp_group = getattr(pallas, "tp_group", None)
    pallas_nb_engine = str(getattr(pallas, "nonbonded_engine", "auto"))
    resolved_engine = str(
        nb_engine.value
        if hasattr(nb_engine, "value")
        else (nb_engine or (pallas_nb_engine if pallas_nb_engine != "auto" else "dense"))
    )
    raw_comb_attr = getattr(nonbonded, "lj_combining_rule", None)
    raw_combining = (
        str(raw_comb_attr).strip().lower()
        if raw_comb_attr is not None
        else "lorentz_berthelot"
    )
    if raw_combining not in ("lorentz_berthelot", "geometric"):
        raise ValueError(
            f"Invalid lj_combining_rule: {raw_combining!r}. Allowed: 'lorentz_berthelot', 'geometric'."
        )
    raw_cutoff = getattr(nonbonded, "cutoff_angstrom", None)
    raw_cutoff_elec = getattr(nonbonded, "cutoff_elec_angstrom", None)
    raw_skin = getattr(nonbonded, "skin_angstrom", None)
    eff_cutoff_alpha = (
        float(raw_cutoff_elec)
        if raw_cutoff_elec is not None
        else (9.0 if raw_cutoff is None else float(raw_cutoff))
    )
    eff_ewald_tol = float(getattr(nonbonded, "ewald_error_tolerance", 5e-4))
    raw_pme_alpha = getattr(nonbonded, "pme_alpha", None)
    eff_pme_alpha = (
        solve_ewald_alpha(eff_cutoff_alpha, eff_ewald_tol)
        if raw_pme_alpha is None
        else float(raw_pme_alpha)
    )
    raw_nl_update_every = getattr(pallas, "nl_update_every", None)
    backend = str(getattr(pallas, "backend", "auto"))
    accumulator_mode = str(getattr(pallas, "accumulator_mode", "auto"))
    split_coulomb_only_tiles = bool(getattr(pallas, "split_coulomb_only_tiles", False))
    predictive_skin = bool(getattr(pallas, "predictive_skin", False))
    use_lj_pme_val = bool(getattr(nonbonded, "use_lj_pme", False))
    raw_nb_method = str(getattr(nonbonded, "nonbonded_method", "pme"))
    raw_disp_corr = bool(getattr(nonbonded, "dispersion_correction", True))
    eff_nb_method = (
        "lj_pme"
        if (use_lj_pme_val and raw_nb_method.strip().lower() in ("pme", "spme"))
        else raw_nb_method
    )
    is_lj_pme_out = eff_nb_method.strip().lower() in ("lj_pme", "ljpme")
    pme_order = getattr(nonbonded, "pme_order", 4)
    if isinstance(pme_order, bool) or not isinstance(pme_order, int) or pme_order not in (3, 4):
        raise ValueError(f"pme_order must be 3 or 4, got {pme_order!r}.")

    return {
        # ThermostatControls
        "integrator_method": str(getattr(thermostat, "integrator_method", "settle_langevin")),
        "temperature_k": float(getattr(thermostat, "temperature_k", 300.0)),
        "gamma_inv_ps": float(getattr(thermostat, "gamma_inv_ps", 1.0)),
        "timestep_fs": float(getattr(thermostat, "timestep_fs", 2.0)),
        "n_steps": int(getattr(thermostat, "n_steps", 1000)),
        "save_interval": int(getattr(thermostat, "save_interval", 500)),
        "seed": int(getattr(thermostat, "seed", 0)),
        "cmm_frequency": int(raw_cmm) if raw_cmm is not None else None,
        # BarostatControls
        "pressure_atm": getattr(barostat, "pressure_atm", None),
        "barostat_method": str(getattr(barostat, "barostat_method", "mc")),
        "barostat_interval": int(getattr(barostat, "barostat_interval", 25)),
        "anisotropic": bool(getattr(barostat, "anisotropic", False)),
        "compressibility_inv_bar": float(getattr(barostat, "compressibility_inv_bar", 4.5e-5)),
        "tau_p_ps": float(getattr(barostat, "tau_p_ps", 1.0)),
        # NonbondedControls & NonbondedConfig
        "nonbonded_method": eff_nb_method,
        "engine": resolved_engine,
        "cutoff_angstrom": None if raw_cutoff is None else float(raw_cutoff),
        "cutoff_elec_angstrom": None if raw_cutoff_elec is None else float(raw_cutoff_elec),
        "skin_angstrom": None if raw_skin is None else float(raw_skin),
        "switch_width_angstrom": 0.0 if is_lj_pme_out else eff_switch_width,
        "ewald_error_tolerance": eff_ewald_tol,
        "pme_alpha": eff_pme_alpha,
        "solved_ewald_alpha": solve_ewald_alpha(eff_cutoff_alpha, eff_ewald_tol),
        "pme_grid_dims": getattr(nonbonded, "pme_grid_dims", None),
        "pme_order": int(pme_order),
        "dispersion_correction": False if is_lj_pme_out else raw_disp_corr,
        "reaction_field_dielectric": float(getattr(nonbonded, "reaction_field_dielectric", 78.3)),
        "dsf_alpha": getattr(nonbonded, "dsf_alpha", None),
        "coulomb_constant": float(getattr(nonbonded, "coulomb_constant", COULOMB_CONSTANT)),
        "scale_14_lj": float(getattr(nonbonded, "scale_14_lj", 0.5)),
        "scale_14_elec": float(getattr(nonbonded, "scale_14_elec", 0.8333333333333334)),
        "lj_combining_rule": raw_combining,
        "exceptions_use_pbc": bool(getattr(nonbonded, "exceptions_use_pbc", False)),
        "dispersion_follows_parameters": bool(
            getattr(nonbonded, "dispersion_follows_parameters", True)
        ),
        "use_lj_pme": use_lj_pme_val,
        # ImplicitSolventControls
        "solvent_model": getattr(implicit_solvent, "solvent_model", None),
        "solvent_dielectric": float(getattr(implicit_solvent, "solvent_dielectric", 78.5)),
        "solute_dielectric": float(getattr(implicit_solvent, "solute_dielectric", 1.0)),
        "obc_alpha": float(getattr(implicit_solvent, "obc_alpha", 1.0)),
        "obc_beta": float(getattr(implicit_solvent, "obc_beta", 0.8)),
        "obc_gamma": float(getattr(implicit_solvent, "obc_gamma", 4.85)),
        "surface_tension_kcal_mol_a2": float(
            getattr(implicit_solvent, "surface_tension_kcal_mol_a2", 0.005)
        ),
        "probe_radius_angstrom": float(getattr(implicit_solvent, "probe_radius_angstrom", 1.4)),
        "dielectric_offset_angstrom": float(
            getattr(implicit_solvent, "dielectric_offset_angstrom", 0.09)
        ),
        "salt_concentration_m": float(getattr(implicit_solvent, "salt_concentration_m", 0.0)),
        "kappa_inv_angstrom": float(getattr(implicit_solvent, "kappa_inv_angstrom", 0.0)),
        # ConstraintControls
        "constraint_mode": str(getattr(constraints, "constraint_mode", "hbonds")),
        "rigid_water": bool(getattr(constraints, "rigid_water", True)),
        "r_oh_angstrom": float(getattr(constraints, "r_oh_angstrom", 0.9572)),
        "r_hh_angstrom": float(getattr(constraints, "r_hh_angstrom", 1.5139)),
        "shake_tolerance": float(getattr(constraints, "shake_tolerance", 1e-5)),
        "rattle_tolerance": float(getattr(constraints, "rattle_tolerance", 1e-5)),
        "max_shake_iterations": int(getattr(constraints, "max_shake_iterations", 50)),
        "virtual_site_mode": str(getattr(constraints, "virtual_site_mode", "auto")),
        # CosolventControls
        "cosolvent_entries": tuple(getattr(cosolvent, "cosolvent_entries", ())),
        "protein_radius_angstrom": float(getattr(cosolvent, "protein_radius_angstrom", 5.5)),
        "cosolvent_placement_radius_angstrom": float(
            getattr(cosolvent, "cosolvent_placement_radius_angstrom", 2.5)
        ),
        "repulsive_eps_kcal": float(getattr(cosolvent, "repulsive_eps_kcal", 0.01)),
        "repulsive_r0_angstrom": float(getattr(cosolvent, "repulsive_r0_angstrom", 10.0)),
        "repulsive_cutoff_angstrom": float(getattr(cosolvent, "repulsive_cutoff_angstrom", 9.0)),
        "deduplicate_interaction_groups": bool(
            getattr(cosolvent, "deduplicate_interaction_groups", False)
        ),
        # SoftcoreRestraintControls
        "lambda_schedule": tuple(getattr(softcore, "lambda_schedule", ())),
        "softcore_alpha": float(getattr(softcore, "softcore_alpha", 0.5)),
        "softcore_exponent": int(getattr(softcore, "softcore_exponent", 2)),
        "soft_coulomb": bool(getattr(softcore, "soft_coulomb", False)),
        "restraint_selection": str(getattr(softcore, "restraint_selection", "none")),
        "restraint_k_kcal_mol_a2": float(getattr(softcore, "restraint_k_kcal_mol_a2", 0.0)),
        "flat_bottom_radius_angstrom": float(
            getattr(softcore, "flat_bottom_radius_angstrom", 0.0)
        ),
        "per_stage_max_iterations": int(getattr(softcore, "per_stage_max_iterations", 500)),
        "tolerance_kcal_mol_a": float(getattr(softcore, "tolerance_kcal_mol_a", 2.390057)),
        # CollectiveVariableBiasControls
        "cv_specs": tuple(getattr(cv_bias, "cv_specs", ())),
        "bias_mode": str(getattr(cv_bias, "bias_mode", "none")),
        "umbrella_k": float(getattr(cv_bias, "umbrella_k", 0.0)),
        "umbrella_center": float(getattr(cv_bias, "umbrella_center", 0.0)),
        "smd_velocity": float(getattr(cv_bias, "smd_velocity", 0.0)),
        "metad_height": float(getattr(cv_bias, "metad_height", 0.0)),
        "metad_sigma": float(getattr(cv_bias, "metad_sigma", 0.05)),
        "metad_bias_factor": float(getattr(cv_bias, "metad_bias_factor", 10.0)),
        "metad_pace": int(getattr(cv_bias, "metad_pace", 500)),
        "plumed_min_beta_nm": float(getattr(cv_bias, "plumed_min_beta_nm", 20.0)),
        # PallasControls
        "use_pallas": getattr(pallas, "use_pallas", None),
        "use_pallas_pme": getattr(pallas, "use_pallas_pme", None),
        "gb_use_neighbor_list": bool(getattr(pallas, "gb_use_neighbor_list", False)),
        "precision": str(getattr(pallas, "precision", "single")),
        "nonbonded_engine": pallas_nb_engine,
        "pallas_interpret": bool(getattr(pallas, "pallas_interpret", False)),
        "nb_k_splits": int(raw_nb_k_splits) if raw_nb_k_splits is not None else None,
        "tp_group": int(raw_tp_group) if raw_tp_group is not None else None,
        "deterministic_forces": bool(getattr(pallas, "deterministic_forces", False)),
        "disable_pme_stream": bool(getattr(pallas, "disable_pme_stream", False)),
        "custom_force_mode": str(getattr(pallas, "custom_force_mode", "auto")),
        "custom_nonbonded_chunk_size": int(getattr(pallas, "custom_nonbonded_chunk_size", 128)),
        "use_size_buckets": bool(getattr(pallas, "use_size_buckets", True)),
        "max_steps_per_scan": int(getattr(pallas, "max_steps_per_scan", 1000)),
        "execution_mode": str(getattr(pallas, "execution_mode", "inference")),
        "minimizer_backend": str(getattr(pallas, "minimizer_backend", "lbfgs")),
        "nl_update_every": (
            int(raw_nl_update_every) if raw_nl_update_every is not None else None
        ),
        "backend": backend,
        "accumulator_mode": accumulator_mode,
        "split_coulomb_only_tiles": split_coulomb_only_tiles,
        "predictive_skin": predictive_skin,
    }
