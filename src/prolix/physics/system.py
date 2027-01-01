from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax_md import space
from jaxtyping import Array

from prolix.constants import COULOMB_CONSTANT
from prolix.physics import bonded, cmap, explicit_corrections, generalized_born, neighbor_list, pme
from prolix.physics.bonded import compute_dihedral_angles
from prolix.physics.electrostatic_methods import openmm_reaction_field_coefficients
from prolix.physics.lj_pme import _combine_lj_pair, lj_pme_total_dispersion_energy
from prolix.physics.lj_switching import lj_switch_weight
from prolix.physics.neighbor_list import map_exclusions_to_dense_padded, pair_list_to_dense_padded
from prolix.physics.optimization import (
  chunked_coulomb_energy,
  chunked_coulomb_energy_nl,
  chunked_lj_energy,
  chunked_lj_energy_nl,
)
from prolix.physics.prolate_splitting import prolate_spme_electrostatics
from prolix.types.bundles import (
  ANGLE_BUCKETS,
  ATOM_BUCKETS,
  BOND_BUCKETS,
  CMAP_BUCKETS,
  CMAP_MAP_BUCKETS,
  CONSTRAINT_BUCKETS,
  DIHEDRAL_BUCKETS,
  EXCEPTION_BUCKETS,
  EXCL_BUCKETS,
  WATER_BUCKETS,
  MolecularBundle,
  MolecularShapeSpec,
  _bucket_idx,
)
from prolix.typing import DifferentiableParams, PhysicsSystem

if TYPE_CHECKING:
  from proxide.core.containers import Protein

  from prolix.pallas_kernels import (
    pallas_angles_harmonic,
    pallas_bonded_all_fused,
    pallas_bonds_2body,
    pallas_cmap_torsions,
    pallas_exceptions_14,
    pallas_gb_ace_nl,
    pallas_nonbonded_nl,
    pallas_torsions_4body,
    resolve_pallas_mode,
  )
else:
  try:
    from prolix.pallas_kernels import (
      pallas_angles_harmonic,
      pallas_bonded_all_fused,
      pallas_bonds_2body,
      pallas_cmap_torsions,
      pallas_exceptions_14,
      pallas_gb_ace_nl,
      pallas_nonbonded_nl,
      pallas_torsions_4body,
      resolve_pallas_mode,
    )
  except ImportError:
    pallas_angles_harmonic = None
    pallas_bonded_all_fused = None
    pallas_bonds_2body = None
    pallas_cmap_torsions = None
    pallas_exceptions_14 = None
    pallas_gb_ace_nl = None
    pallas_nonbonded_nl = None
    pallas_torsions_4body = None

    def resolve_pallas_mode(
      use_pallas: bool | None = None,
      env_var: str = "PROLIX_USE_PALLAS",
    ) -> tuple[bool, bool]:
      del use_pallas, env_var
      return False, False


def _has_nonempty_bonds(bonds: Any) -> bool:
  if bonds is None:
    return False
  shape = getattr(bonds, "shape", None)
  if shape is not None:
    return int(shape[0]) > 0 if len(shape) > 0 else False
  return len(bonds) > 0


def _validate_missing_exclusions(fn_name: str, bonds: Any, allow_no_exclusions: bool) -> None:
  if _has_nonempty_bonds(bonds) and not allow_no_exclusions:
    raise ValueError(
      f"{fn_name}: system has non-empty bonds but neither excl_indices nor "
      "exclusion_spec was provided. Pass exclusion_spec, set system.excl_indices, "
      "or pass allow_no_exclusions=True to intentionally disable exclusions."
    )


@overload
def make_energy_fn(
  displacement_fn: space.DisplacementFn,
  system: PhysicsSystem | Protein | Mapping[str, Any],
  cutoff_distance: float = 9.0,
  return_decomposed: Literal[False] = False,
  implicit_solvent: bool = False,
  exclusion_spec: Any = None,
  use_pallas: bool | None = None,
  gb_use_neighbor_list: bool = False,
  allow_no_exclusions: bool = False,
  **kwargs: Any,
) -> Callable[..., Any]: ...


@overload
def make_energy_fn(
  displacement_fn: space.DisplacementFn,
  system: PhysicsSystem | Protein | Mapping[str, Any],
  cutoff_distance: float = 9.0,
  return_decomposed: Literal[True] = True,
  implicit_solvent: bool = False,
  exclusion_spec: Any = None,
  use_pallas: bool | None = None,
  gb_use_neighbor_list: bool = False,
  allow_no_exclusions: bool = False,
  **kwargs: Any,
) -> dict[str, Any]: ...


@overload
def make_energy_fn(
  displacement_fn: space.DisplacementFn,
  system: PhysicsSystem | Protein | Mapping[str, Any],
  cutoff_distance: float = 9.0,
  return_decomposed: bool = False,
  implicit_solvent: bool = False,
  exclusion_spec: Any = None,
  use_pallas: bool | None = None,
  gb_use_neighbor_list: bool = False,
  allow_no_exclusions: bool = False,
  **kwargs: Any,
) -> Callable[..., Any] | dict[str, Any]: ...


def make_energy_fn(
  displacement_fn: space.DisplacementFn,
  system: PhysicsSystem | Protein | Mapping[str, Any],
  cutoff_distance: float = 9.0,
  return_decomposed: bool = False,
  implicit_solvent: bool = False,
  exclusion_spec: Any = None,
  use_pallas: bool | None = None,
  gb_use_neighbor_list: bool = False,
  allow_no_exclusions: bool = False,
  **kwargs: Any,
) -> Callable[..., Any] | dict[str, Any]:
  """Standard factory for non-pure energy functions."""

  if isinstance(system, Mapping):
      sys_map = cast("Mapping[str, Any]", system)
      n_atoms = int(jnp.asarray(sys_map["charges"]).shape[0])
      if n_atoms == 0:
          raise ValueError("make_energy_fn: system['charges'] is empty — cannot infer n_atoms")
      positions = kwargs.get("positions", jnp.zeros((n_atoms, 3)))
      box = kwargs.get("box")
      sys_obj: PhysicsSystem | Protein = PhysicsSystem.from_dict(
          sys_map, positions, box_size=box, cutoff_distance=cutoff_distance
      )
  else:
      sys_obj = system

  system = sys_obj

  box, use_pbc = kwargs.get("box"), kwargs.get("use_pbc", False)
  pallas_box = jnp.asarray(box) if (use_pbc and box is not None) else None

  def _sba(idx, prm, ic, pc):
    idx = jnp.asarray(idx if idx is not None else jnp.zeros((0, ic), dtype=jnp.int32))
    prm = jnp.asarray(prm if prm is not None else jnp.zeros((0, pc), dtype=jnp.float32))
    return idx, prm

  bond_idx, bond_prm = _sba(getattr(system, "bonds", None), getattr(system, "bond_params", None), 2, 2)
  _bond_energy_fn = bonded.make_bond_energy_fn(displacement_fn, bond_idx)
  def bond_energy_fn_bound(r, n=None):
      if resolve_pallas_mode(use_pallas)[0] and pallas_bonds_2body is not None:
          return pallas_bonds_2body(r, bond_idx, bond_prm, box=pallas_box, dist_eps=0.0)
      return _bond_energy_fn(r, bond_prm)

  angle_idx, angle_prm = _sba(getattr(system, "angles", None), getattr(system, "angle_params", None), 3, 2)
  _angle_energy_fn = bonded.make_angle_energy_fn(displacement_fn, angle_idx)
  def angle_energy_fn_bound(r, n=None):
      if resolve_pallas_mode(use_pallas)[0] and pallas_angles_harmonic is not None:
          return pallas_angles_harmonic(r, angle_idx, angle_prm, box=pallas_box, dist_eps=0.0)
      return _angle_energy_fn(r, angle_prm)

  dih_idx = getattr(system, "dihedrals", None)
  if dih_idx is None or dih_idx.size == 0:
      dih_idx = getattr(system, "proper_dihedrals", None)

  dih_prm = getattr(system, "dihedral_params", None)
  if dih_prm is None or dih_prm.size == 0:
      dih_prm = getattr(system, "proper_dihedral_params", None)

  imp_idx = getattr(system, "impropers", None)
  if imp_idx is None or imp_idx.size == 0:
      imp_idx = getattr(system, "improper_dihedrals", None)

  imp_prm = getattr(system, "improper_params", None)
  if imp_prm is None or imp_prm.size == 0:
      imp_prm = getattr(system, "improper_dihedral_params", None)

  _dihedral_energy_fn = None
  if dih_idx is not None and dih_idx.size > 0 and dih_prm is not None:
      _dihedral_energy_fn = bonded.make_dihedral_energy_fn(displacement_fn, dih_idx)

  _improper_energy_fn = None
  _imp_is_harmonic = False
  if imp_idx is not None and imp_idx.size > 0 and imp_prm is not None:
      if imp_prm.shape[-1] == 2:
          _imp_is_harmonic = True
          _improper_energy_fn = bonded.make_harmonic_improper_energy_fn(displacement_fn, imp_idx)
      else:
          _improper_energy_fn = bonded.make_dihedral_energy_fn(displacement_fn, imp_idx)

  if _dihedral_energy_fn is not None and dih_prm is not None:
      _dih_fn_nn = _dihedral_energy_fn
      _dih_prm_nn = dih_prm
      def dihedral_energy_fn_bound(r, n=None):
          if resolve_pallas_mode(use_pallas)[0] and pallas_torsions_4body is not None:
              return pallas_torsions_4body(r, dih_idx, _dih_prm_nn, box=pallas_box, b0_is_ji=False, is_harmonic=False)
          return _dih_fn_nn(r, _dih_prm_nn)
  else:
      def dihedral_energy_fn_bound(r, n=None):
          return 0.0

  if _improper_energy_fn is not None and imp_prm is not None:
      _imp_fn_nn = _improper_energy_fn
      _imp_prm_nn = imp_prm
      def improper_energy_fn_bound(r, n=None):
          if resolve_pallas_mode(use_pallas)[0] and pallas_torsions_4body is not None:
              return pallas_torsions_4body(r, imp_idx, _imp_prm_nn, box=pallas_box, b0_is_ji=False, is_harmonic=_imp_is_harmonic)
          return _imp_fn_nn(r, _imp_prm_nn)
  else:
      def improper_energy_fn_bound(r, n=None):
          return 0.0

  ub_idx, ub_prm = _sba(getattr(system, "urey_bradley_bonds", None), getattr(system, "urey_bradley_params", None), 2, 2)
  _ub_energy_fn = bonded.make_bond_energy_fn(displacement_fn, ub_idx)
  def ub_energy_fn_bound(r, n=None):
      if resolve_pallas_mode(use_pallas)[0] and pallas_bonds_2body is not None:
          return pallas_bonds_2body(r, ub_idx, ub_prm, box=pallas_box, dist_eps=0.0)
      return _ub_energy_fn(r, ub_prm)

  # CMAP
  _cmap_torsions = getattr(system, "cmap_torsions", None)
  if _cmap_torsions is not None and getattr(_cmap_torsions, "size", 0) > 0:
      _cmap_torsions_nn = _cmap_torsions
      def _cmap_fn(r, n=None):
          cmap_coeffs_val = getattr(system, "cmap_coeffs", None)
          cmap_src = (
              cmap_coeffs_val
              if cmap_coeffs_val is not None and getattr(cmap_coeffs_val, "size", 0) > 0
              else getattr(system, "cmap_energy_grids", None)
          )
          cmap_idx_val = getattr(system, "cmap_indices", None)
          if resolve_pallas_mode(use_pallas)[0] and pallas_cmap_torsions is not None:
              return pallas_cmap_torsions(
                  r,
                  _cmap_torsions_nn,
                  cmap_idx_val,
                  getattr(system, "cmap_mask", None),
                  cmap_src,
                  box=pallas_box,
                  first_is_psi=False,
              )
          phi_idx = _cmap_torsions_nn[:, 0:4]
          psi_idx = _cmap_torsions_nn[:, 4:8] if _cmap_torsions_nn.shape[-1] == 8 else _cmap_torsions_nn[:, 1:5]
          phi = compute_dihedral_angles(r, phi_idx, displacement_fn)
          psi = compute_dihedral_angles(r, psi_idx, displacement_fn)
          e_per = cmap.compute_cmap_energies(phi, psi, cmap_idx_val, cmap_src)
          c_mask = getattr(system, "cmap_mask", None)
          if c_mask is not None:
              return jnp.sum(jnp.where(c_mask, e_per, 0.0))
          return jnp.sum(e_per)
      cmap_energy_fn_bound = _cmap_fn
  else:
      def cmap_energy_fn_bound(r, n=None):
          return 0.0

  charges_raw = sys_obj.charges
  sigmas_raw = sys_obj.sigmas
  epsilons_raw = sys_obj.epsilons
  if charges_raw is None or sigmas_raw is None or epsilons_raw is None:
      raise ValueError("make_energy_fn: system must have charges, sigmas, and epsilons")
  charges = jnp.asarray(charges_raw)
  sigmas = jnp.maximum(jnp.asarray(sigmas_raw), 1e-6)
  epsilons = jnp.asarray(epsilons_raw)

  # Radii handling
  radii_raw = getattr(sys_obj, "radii", None)
  scaled_radii_raw = getattr(sys_obj, "scaled_radii", None)

  if radii_raw is None or radii_raw.size == 0:
      from proxide import assign_mbondi2_radii, assign_obc2_scaling_factors
      # Ensure we have atom names available
      atom_names = getattr(sys_obj, "atom_names", None)
      if atom_names is not None:
           radii_raw = jnp.array(assign_mbondi2_radii(list(atom_names), sys_obj.bonds))
           scaled_radii_raw = jnp.array(assign_obc2_scaling_factors(list(atom_names)))

  radii: Array = jnp.asarray(radii_raw) if radii_raw is not None else jnp.ones_like(charges)
  scaled_radii: Array | None = jnp.asarray(scaled_radii_raw) if scaled_radii_raw is not None else None
  default_pme_alpha = 0.34 if use_pbc else 0.0
  pme_alpha = kwargs.get("pme_alpha", default_pme_alpha)
  cutoff = kwargs.get("cutoff", cutoff_distance)
  COULOMB_CONSTANT = 332.0637

  # Sparse Non-bonded Setup
  excl_idx = getattr(sys_obj, "excl_indices", None)
  n_atoms = charges.shape[0]

  # Build exception pair energy fn from ExclusionSpec or PhysicsSystem.exception_*
  _exception_energy_fn = None
  _exc_pairs = None
  _exc_sigmas = None
  _exc_epsilons = None
  _exc_qprods = None
  _exc_mask = None
  sys_exc_pairs = getattr(sys_obj, "exception_pairs", None)
  if exclusion_spec is not None and exclusion_spec.exception_pairs.shape[0] > 0:
      _exc_pairs = exclusion_spec.exception_pairs
      _exc_sigmas = exclusion_spec.exception_sigmas
      _exc_epsilons = exclusion_spec.exception_epsilons
      _exc_qprods = exclusion_spec.exception_chargeprods
  elif sys_exc_pairs is not None and getattr(sys_exc_pairs, "size", 0) > 0:
      _exc_pairs = sys_exc_pairs
      _exc_sigmas = getattr(sys_obj, "exception_sigmas", None)
      _exc_epsilons = getattr(sys_obj, "exception_epsilons", None)
      _exc_qprods = getattr(sys_obj, "exception_chargeprods", None)
      _exc_mask = getattr(sys_obj, "exception_mask", None)
  if _exc_pairs is not None and _exc_sigmas is not None and _exc_epsilons is not None and _exc_qprods is not None:
      _exception_energy_fn = bonded.make_exception_pair_energy_fn(
          displacement_fn,
          _exc_pairs,
          _exc_sigmas,
          _exc_epsilons,
          _exc_qprods,
          mask=_exc_mask,
      )
  if _exception_energy_fn is not None:
      _exc_fn_nn = _exception_energy_fn
      def exception_energy_fn_bound(r, n=None):
          if resolve_pallas_mode(use_pallas)[0] and pallas_exceptions_14 is not None:
              return pallas_exceptions_14(
                  r,
                  _exc_pairs,
                  _exc_sigmas,
                  _exc_epsilons,
                  _exc_qprods,
                  _exc_mask,
                  box=pallas_box,
              )
          return _exc_fn_nn(r)
  else:
      def exception_energy_fn_bound(r, n=None):
          return 0.0

  if exclusion_spec is not None and (excl_idx is None or excl_idx.size == 0):
      excl_idx, excl_sv, excl_se = neighbor_list.map_exclusions_to_dense_padded(exclusion_spec, max_exclusions=32)
  else:
      excl_sv = getattr(system, "excl_scales_vdw", None)
      excl_se = getattr(system, "excl_scales_elec", None)
      if excl_idx is None:
          _validate_missing_exclusions("make_energy_fn", getattr(sys_obj, "bonds", None), allow_no_exclusions)
          excl_idx = jnp.zeros((n_atoms, 0), dtype=jnp.int32)
      if excl_sv is None:
          excl_sv = jnp.zeros_like(excl_idx, dtype=jnp.float32)
      if excl_se is None:
          excl_se = jnp.zeros_like(excl_idx, dtype=jnp.float32)

  # SPME Setup
  _spme = None
  box_arr: Array | None = None
  if use_pbc and box is not None:
    box_arr = jnp.asarray(box)
    box_diag = jnp.diag(box_arr) if box_arr.ndim == 2 else box_arr
    pme_grid = kwargs.get("pme_grid_points", 64)
    pme_order = int(kwargs.get("pme_order", getattr(sys_obj, "pme_order", 4)))
    if pme_order not in (3, 4):
      raise ValueError(f"pme_order must be 3 or 4, got {pme_order!r}")
    gs = kwargs.get("pme_grid_spacing") or float(jnp.mean(box_diag.astype(jnp.float64))) / float(max(int(pme_grid), 1))
    _spme = pme.make_spme_energy_fn(
        box_arr,
        alpha=float(pme_alpha),
        grid_spacing=gs,
        order=pme_order,
        use_pallas_pme=kwargs.get("use_pallas_pme", use_pallas),
    )

  _lj_sw = float(kwargs.get("lj_switch_width") or 0.0)

  def lj_energy_fn_bound(r, neighbor=None):
    if neighbor is not None:
        nb_idx = getattr(neighbor, "idx", neighbor)
        e_lj = chunked_lj_energy_nl(
            r, sigmas, epsilons, excl_idx, excl_sv, nb_idx, displacement_fn, cutoff, 128, _lj_sw
        )
    else:
        e_lj = chunked_lj_energy(r, sigmas, epsilons, excl_idx, excl_sv, displacement_fn, cutoff, 128)

    if use_pbc and box_arr is not None and not implicit_solvent and bool(getattr(sys_obj, "use_dispersion_correction", True)):
        mask = getattr(sys_obj, "atom_mask", jnp.ones(r.shape[0], bool))
        e_lj += explicit_corrections.lj_dispersion_tail_energy(box_arr, sigmas, epsilons, cutoff, mask)
    return e_lj

  def electrostatics_energy_fn_bound(r, neighbor=None):
    if implicit_solvent:
        n_atoms = r.shape[0]
        gb_mask = 1.0 - jnp.eye(n_atoms)

        e_gb, born_radii = generalized_born.compute_gb_energy(
            r, charges, radii,
            mask=gb_mask,
            energy_mask=None,
            scaled_radii=scaled_radii
        )
        if neighbor is not None:
            nb_idx = getattr(neighbor, "idx", neighbor)
            e_direct = chunked_coulomb_energy_nl(r, charges, excl_idx, excl_se, nb_idx, displacement_fn, pme_alpha, COULOMB_CONSTANT, cutoff, 128)
        else:
            e_direct = chunked_coulomb_energy(r, charges, excl_idx, excl_se, displacement_fn, pme_alpha, COULOMB_CONSTANT, cutoff, 128)

        return e_gb, e_direct, born_radii

    if neighbor is not None:
        nb_idx = getattr(neighbor, "idx", neighbor)
        e_direct = chunked_coulomb_energy_nl(r, charges, excl_idx, excl_se, nb_idx, displacement_fn, pme_alpha, COULOMB_CONSTANT, cutoff, 128)
    else:
        e_direct = chunked_coulomb_energy(r, charges, excl_idx, excl_se, displacement_fn, pme_alpha, COULOMB_CONSTANT, cutoff, 128)

    if _spme is not None and box_arr is not None:
      mask = getattr(sys_obj, "atom_mask", jnp.ones(r.shape[0], bool))
      e_direct += _spme(r, charges, mask) + pme.spme_background_energy(charges, mask, pme_alpha, box_arr)
    return e_direct

  def total_energy(r, neighbor=None, **kwargs_run):
    if resolve_pallas_mode(use_pallas)[0] and pallas_bonded_all_fused is not None:
        sys_cmap_torsions = getattr(sys_obj, "cmap_torsions", None)
        has_cmap = (
            sys_cmap_torsions is not None
            and getattr(sys_cmap_torsions, "size", 0) > 0
        )
        sys_cmap_coeffs = getattr(sys_obj, "cmap_coeffs", None)
        cmap_src_tot = (
            (
                sys_cmap_coeffs
                if sys_cmap_coeffs is not None
                and getattr(sys_cmap_coeffs, "size", 0) > 0
                else getattr(sys_obj, "cmap_energy_grids", None)
            )
            if has_cmap
            else None
        )
        e_bonded = pallas_bonded_all_fused(
            r,
            bond_indices=bond_idx,
            bond_params=bond_prm,
            urey_bradley_indices=ub_idx,
            urey_bradley_params=ub_prm,
            angle_indices=angle_idx,
            angle_params=angle_prm,
            dihedral_indices=dih_idx if _dihedral_energy_fn is not None else None,
            dihedral_params=dih_prm if _dihedral_energy_fn is not None else None,
            improper_indices=imp_idx if _improper_energy_fn is not None else None,
            improper_params=imp_prm if _improper_energy_fn is not None else None,
            impropers_are_harmonic=_imp_is_harmonic,
            exception_pairs=_exc_pairs,
            exception_sigmas=_exc_sigmas,
            exception_epsilons=_exc_epsilons,
            exception_chargeprods=_exc_qprods,
            exception_mask=_exc_mask,
            cmap_torsions=sys_cmap_torsions if has_cmap else None,
            cmap_map_indices=getattr(sys_obj, "cmap_indices", None) if has_cmap else None,
            cmap_coeffs=cmap_src_tot,
            cmap_mask=getattr(sys_obj, "cmap_mask", None) if has_cmap else None,
            cmap_first_is_psi=False,
            box=pallas_box,
            dist_eps=0.0,
            b0_is_ji=False,
        )
    else:
        e_bonded = (
            bond_energy_fn_bound(r, neighbor) +
            angle_energy_fn_bound(r, neighbor) +
            ub_energy_fn_bound(r, neighbor) +
            dihedral_energy_fn_bound(r, neighbor) +
            improper_energy_fn_bound(r, neighbor) +
            cmap_energy_fn_bound(r, neighbor) +
            exception_energy_fn_bound(r, neighbor)
        )
    if resolve_pallas_mode(use_pallas)[0] and neighbor is not None and pallas_nonbonded_nl is not None:
        nb_idx = getattr(neighbor, "idx", neighbor)
        mask = getattr(sys_obj, "atom_mask", None)
        if mask is None:
            mask = jnp.ones(r.shape[-2], dtype=jnp.bool_)
        e_nb_dir = pallas_nonbonded_nl(
            r,
            charges,
            sigmas,
            epsilons,
            mask,
            nb_idx,
            excl_idx,
            excl_sv,
            excl_se,
            box=pallas_box,
            pme_alpha=float(pme_alpha),
            cutoff=float(cutoff),
            lj_switch_width=_lj_sw,
            soft_core_lambda=1.0,
            include_pme_excl_erf=True,
        )
        e_tail = (
            explicit_corrections.lj_dispersion_tail_energy(
                box_arr, sigmas, epsilons, cutoff, mask
            )
            if (use_pbc and box_arr is not None and not implicit_solvent and bool(getattr(sys_obj, "use_dispersion_correction", True)))
            else 0.0
        )
        if implicit_solvent:
            if gb_use_neighbor_list and pallas_gb_ace_nl is not None:
                e_solv = pallas_gb_ace_nl(
                    r, charges, radii, nb_idx, atom_mask=mask, scaled_radii=scaled_radii, include_ace=True
                )
            else:
                n_atoms_r = r.shape[-2]
                gb_mask = 1.0 - jnp.eye(n_atoms_r)
                e_gb, born_radii = generalized_born.compute_gb_energy(
                    r, charges, radii, mask=gb_mask, energy_mask=None, scaled_radii=scaled_radii
                )
                e_ace = jnp.sum(
                    jnp.where(
                        mask,
                        generalized_born.compute_ace_nonpolar_energy(radii, born_radii),
                        0.0,
                    )
                )
                e_solv = e_gb + e_ace
            return e_bonded + e_nb_dir + e_tail + e_solv
        e_recip = (
            _spme(r, charges, mask)
            + pme.spme_background_energy(charges, mask, pme_alpha, box_arr)
        ) if (_spme is not None and box_arr is not None) else 0.0
        return e_bonded + e_nb_dir + e_tail + e_recip

    elec = electrostatics_energy_fn_bound(r, neighbor)
    if implicit_solvent:
        e_elec = elec[0] + elec[1]
        born_radii = elec[2]
        e_ace = jnp.sum(jnp.where(getattr(system, "atom_mask", jnp.ones(r.shape[0], bool)), generalized_born.compute_ace_nonpolar_energy(radii, born_radii), 0.0))
        e_elec += e_ace
    else:
        e_elec = elec
    return e_bonded + lj_energy_fn_bound(r, neighbor) + e_elec

  if return_decomposed:
      # Nonpolar energy fn
      def _nonpolar_fn(r, born_radii=None):
          sys_radii = getattr(system, "radii", None)
          if implicit_solvent and sys_radii is not None and born_radii is not None:
              return jnp.sum(generalized_born.compute_ace_nonpolar_energy(sys_radii, born_radii))
          return 0.0

      res = {
          "bond": bond_energy_fn_bound,
          "angle": angle_energy_fn_bound,
          "dihedral": dihedral_energy_fn_bound,
          "improper": improper_energy_fn_bound,
          "urey_bradley": ub_energy_fn_bound,
          "cmap": cmap_energy_fn_bound,
          "lj": lj_energy_fn_bound,
          "exception": exception_energy_fn_bound,
          "electrostatics": electrostatics_energy_fn_bound,
          "nonpolar": _nonpolar_fn,
          "total": total_energy,
      }
      return res
  return total_energy


def make_energy_fn_pure(
  displacement_fn: space.DisplacementFn,
  physics_system: PhysicsSystem,
  cutoff_distance: float = 9.0,
  tile_size: int = 128,
  pme_grid_points: int = 64,
  pme_alpha: float | None = None,
  use_pallas: bool | None = None,
  gb_use_neighbor_list: bool = False,
  implicit_solvent: bool | None = None,
  exclusion_spec: Any = None,
  allow_no_exclusions: bool = False,
  **kwargs
) -> tuple[DifferentiableParams, Callable]:
  """Exportable energy factory with memory-efficient kernels."""
  has_pbc = (physics_system.box_size is not None) and bool(
      kwargs.get("use_pbc", physics_system.box_size is not None)
  )
  is_implicit = (
      bool(implicit_solvent)
      if implicit_solvent is not None
      else bool(getattr(physics_system, "implicit_solvent", False))
  )

  # Use system's pme_alpha if not provided
  if pme_alpha is None:
    pme_alpha = getattr(physics_system, "pme_alpha", 0.34 if has_pbc else 0.0)
  pme_alpha_static = float(pme_alpha)

  pme_order = int(kwargs.get("pme_order", getattr(physics_system, "pme_order", 4)))
  if pme_order not in (3, 4):
    raise ValueError(f"pme_order must be 3 or 4, got {pme_order!r}")
  comb_rule = _normalize_lj_combining_rule(
    kwargs.get(
      "lj_combining_rule",
      getattr(physics_system, "lj_combining_rule", "lorentz_berthelot"),
    )
  )
  elec_method = str(
    kwargs.get(
      "electrostatic_method",
      getattr(physics_system, "electrostatic_method", "pme"),
    )
  ).lower()
  rf_dielectric = float(
    kwargs.get(
      "reaction_field_dielectric",
      getattr(physics_system, "reaction_field_dielectric", 78.3),
    )
  )
  splitting = _normalize_electrostatic_splitting(
    kwargs.get("electrostatic_splitting", kwargs.get("prolate_p1", "ewald"))
  )
  use_lj_pme = bool(kwargs.get("lj_pme", kwargs.get("use_lj_pme", False)))
  exceptions_use_pbc = bool(kwargs.get("exceptions_use_pbc", True))
  cutoff_lj = float(kwargs.get("cutoff", cutoff_distance))
  cutoff_elec_kw = kwargs.get("cutoff_elec")
  cutoff_elec_eff = float(cutoff_lj if cutoff_elec_kw is None else cutoff_elec_kw)
  use_dispersion_correction = bool(
    kwargs.get(
      "use_dispersion_correction",
      getattr(physics_system, "use_dispersion_correction", True),
    )
  )
  lj_pme_alpha = kwargs.get("lj_pme_alpha", kwargs.get("alpha_lj"))
  use_prolate = splitting == "prolate_p1"
  use_rf = elec_method in ("reaction_field", "rf")

  def _sba(idx, ic):
    return jnp.asarray(idx if idx is not None else jnp.zeros((0, ic), dtype=jnp.int32))

  bond_idx = _sba(physics_system.bonds, 2)
  angle_idx = _sba(physics_system.angles, 3)
  dih_idx = _sba(physics_system.dihedrals, 4)
  imp_idx = _sba(physics_system.impropers, 4)
  ub_idx = _sba(physics_system.urey_bradley_bonds, 2)

  bond_energy_fn = bonded.make_bond_energy_fn(displacement_fn, bond_idx)
  angle_energy_fn = bonded.make_angle_energy_fn(displacement_fn, angle_idx)

  _dihedral_energy_fn = None
  if physics_system.dihedrals is not None and dih_idx.size > 0:
      _dihedral_energy_fn = bonded.make_dihedral_energy_fn(displacement_fn, dih_idx)
  def dihedral_energy_fn(r, p):
      return _dihedral_energy_fn(r, p) if _dihedral_energy_fn is not None else 0.0

  _improper_energy_fn = None
  _imp_is_harmonic = False
  if physics_system.impropers is not None and imp_idx.size > 0:
      imp_prm_init = getattr(physics_system, "improper_params", None)
      if imp_prm_init is not None and imp_prm_init.shape[-1] == 2:
          _imp_is_harmonic = True
          _improper_energy_fn = bonded.make_harmonic_improper_energy_fn(displacement_fn, imp_idx)
      else:
          _improper_energy_fn = bonded.make_dihedral_energy_fn(displacement_fn, imp_idx)
  def improper_energy_fn(r, p):
      return _improper_energy_fn(r, p) if _improper_energy_fn is not None else 0.0

  ub_energy_fn = bonded.make_bond_energy_fn(displacement_fn, ub_idx)

  n_atoms = int(physics_system.charges.shape[0])

  excl_idx = getattr(physics_system, "excl_indices", None)
  if exclusion_spec is not None and (excl_idx is None or excl_idx.size == 0):
      excl_idx, excl_sv, excl_se = neighbor_list.map_exclusions_to_dense_padded(
          exclusion_spec, max_exclusions=32
      )
  else:
      excl_sv = getattr(physics_system, "excl_scales_vdw", None)
      excl_se = getattr(physics_system, "excl_scales_elec", None)
      if excl_idx is None:
          _validate_missing_exclusions("make_energy_fn_pure", getattr(physics_system, "bonds", None), allow_no_exclusions)
          excl_idx = jnp.zeros((n_atoms, 0), dtype=jnp.int32)
      if excl_sv is None:
          excl_sv = jnp.zeros_like(excl_idx, dtype=jnp.float32)
      if excl_se is None:
          excl_se = jnp.zeros_like(excl_idx, dtype=jnp.float32)

  excl_pair_idx, excl_pair_mask = _dense_excl_pair_list(excl_idx)
  if getattr(physics_system, "excl_pair_indices", None) is not None:
      pair_idx_sys = physics_system.excl_pair_indices
      if pair_idx_sys is not None and getattr(pair_idx_sys, "size", 0) > 0:
          excl_pair_idx = pair_idx_sys
          excl_pair_mask = jnp.ones((pair_idx_sys.shape[0],), dtype=bool)

  exc_pairs_static = getattr(physics_system, "exception_pairs", None)
  exc_mask_static = getattr(physics_system, "exception_mask", None)
  exc_sig_static = getattr(physics_system, "exception_sigmas", None)
  exc_eps_static = getattr(physics_system, "exception_epsilons", None)
  exc_q_static = getattr(physics_system, "exception_chargeprods", None)
  if (
      exclusion_spec is not None
      and getattr(exclusion_spec, "exception_pairs", None) is not None
      and exclusion_spec.exception_pairs.shape[0] > 0
  ):
      exc_pairs_static = exclusion_spec.exception_pairs
      exc_mask_static = None
      exc_sig_static = exclusion_spec.exception_sigmas
      exc_eps_static = exclusion_spec.exception_epsilons
      exc_q_static = exclusion_spec.exception_chargeprods

  # SPME Setup - Precompute grid dims from initial box when periodic
  grid_dims = None
  if has_pbc and physics_system.box_size is not None:
      initial_box = jnp.asarray(physics_system.box_size)
      diag_box = jnp.diag(initial_box) if initial_box.ndim == 2 else initial_box
      grid_dims = getattr(physics_system, "pme_grid_dims", None) or pme.compute_pme_grid_dims(
          initial_box, float(jnp.mean(diag_box)) / float(max(pme_grid_points, 1))
      )

  _lj_sw_raw = kwargs.get("lj_switch_width", getattr(physics_system, "lj_switch_width", 0.0))
  _lj_sw = float(_lj_sw_raw or 0.0)

  def total_energy_pure_impl(params: DifferentiableParams, r: Array, neighbor: Any = None) -> Array:
    charges_p = params.charges
    sigmas_p, epsilons_p = jnp.maximum(params.sigmas, 1e-6), params.epsilons
    pme_alpha_p = jnp.asarray(params.pme_alpha, dtype=r.dtype)
    box_arr = params.box_size
    pallas_box = box_arr if has_pbc else None
    pallas_enabled, _ = resolve_pallas_mode(use_pallas)

    # Bonded + 1-4 exception terms
    exc_pairs = exc_pairs_static
    exc_sig_src = params.exception_sigmas if params.exception_sigmas is not None else exc_sig_static
    exc_sig = jnp.maximum(exc_sig_src, 1e-6) if exc_sig_src is not None else None
    exc_eps = params.exception_epsilons if params.exception_epsilons is not None else exc_eps_static
    exc_qprod = (
        params.exception_chargeprods if params.exception_chargeprods is not None else exc_q_static
    )
    has_exc = (
        exc_pairs is not None
        and getattr(exc_pairs, "size", 0) > 0
        and exc_sig is not None
        and exc_eps is not None
        and exc_qprod is not None
    )
    exc_mask = exc_mask_static if has_exc else None

    cmap_src = getattr(params, "cmap_coeffs", None)
    if cmap_src is None or cmap_src.size == 0:
        cmap_src = getattr(params, "cmap_energy_grids", None)
    if cmap_src is None or cmap_src.size == 0:
        cmap_src = getattr(physics_system, "cmap_coeffs", None)
    if cmap_src is None or cmap_src.size == 0:
        cmap_src = getattr(physics_system, "cmap_energy_grids", None)
    cmap_torsions_p = getattr(physics_system, "cmap_torsions", None)
    has_cmap_pure = (
        cmap_torsions_p is not None
        and getattr(cmap_torsions_p, "size", 0) > 0
        and cmap_src is not None
    )

    if pallas_enabled and pallas_bonded_all_fused is not None:
        e_total = pallas_bonded_all_fused(
            r,
            bond_indices=bond_idx,
            bond_params=params.bond_params,
            urey_bradley_indices=ub_idx,
            urey_bradley_params=params.urey_bradley_params,
            angle_indices=angle_idx,
            angle_params=params.angle_params,
            dihedral_indices=dih_idx if dih_idx.size > 0 else None,
            dihedral_params=params.dihedral_params if dih_idx.size > 0 else None,
            improper_indices=imp_idx if imp_idx.size > 0 else None,
            improper_params=params.improper_params if imp_idx.size > 0 else None,
            impropers_are_harmonic=(params.improper_params.shape[-1] == 2) if imp_idx.size > 0 else False,
            exception_pairs=exc_pairs if has_exc else None,
            exception_sigmas=exc_sig if has_exc else None,
            exception_epsilons=exc_eps if has_exc else None,
            exception_chargeprods=exc_qprod if has_exc else None,
            exception_mask=exc_mask,
            cmap_torsions=cmap_torsions_p if has_cmap_pure else None,
            cmap_map_indices=physics_system.cmap_indices if has_cmap_pure else None,
            cmap_coeffs=cmap_src if has_cmap_pure else None,
            cmap_mask=getattr(physics_system, "cmap_mask", None) if has_cmap_pure else None,
            cmap_first_is_psi=False,
            box=pallas_box,
            dist_eps=0.0,
            b0_is_ji=False,
            coulomb_constant=COULOMB_CONSTANT,
        )
    else:
        e_exc = jnp.array(0.0, dtype=r.dtype)
        if (
            has_exc
            and exc_pairs is not None
            and exc_sig is not None
            and exc_eps is not None
            and exc_qprod is not None
        ):
            exc_i = jnp.clip(exc_pairs[:, 0].astype(jnp.int32), 0, max(r.shape[0] - 1, 0))
            exc_j = jnp.clip(exc_pairs[:, 1].astype(jnp.int32), 0, max(r.shape[0] - 1, 0))
            if exceptions_use_pbc:
                exc_dr = jax.vmap(displacement_fn)(r[exc_i], r[exc_j])
            else:
                exc_dr = r[exc_j] - r[exc_i]
            exc_dist = jnp.sqrt(jnp.sum(exc_dr ** 2, axis=-1) + jnp.array(1e-12, dtype=r.dtype))
            exc_inv = exc_sig / exc_dist
            exc_inv6 = exc_inv ** 6
            exc_lj = 4.0 * exc_eps * (exc_inv6 ** 2 - exc_inv6)
            exc_coul = COULOMB_CONSTANT * exc_qprod / exc_dist
            eff_exc_mask = (
                jnp.ones(exc_pairs.shape[0], dtype=r.dtype)
                if exc_mask is None
                else exc_mask.astype(r.dtype)
            )
            e_exc = jnp.sum((exc_lj + exc_coul) * eff_exc_mask)

        e_cmap = 0.0
        if (
            cmap_torsions_p is not None
            and getattr(cmap_torsions_p, "size", 0) > 0
            and cmap_src is not None
        ):
            phi_idx = cmap_torsions_p[:, 0:4]
            psi_idx = cmap_torsions_p[:, 4:8] if cmap_torsions_p.shape[-1] == 8 else cmap_torsions_p[:, 1:5]
            phi = compute_dihedral_angles(r, phi_idx, displacement_fn)
            psi = compute_dihedral_angles(r, psi_idx, displacement_fn)
            cmap_coeffs_val = (
                cmap.precompute_cmap_coefficients(cmap_src)
                if cmap_src.shape[-1] != 16
                else cmap_src
            )
            e_cmap_per = cmap.compute_cmap_energies(phi, psi, physics_system.cmap_indices, cmap_coeffs_val)
            cmap_msk = getattr(physics_system, "cmap_mask", None)
            e_cmap = jnp.sum(e_cmap_per * cmap_msk) if cmap_msk is not None else jnp.sum(e_cmap_per)
        e_total = (
            bond_energy_fn(r, params.bond_params) +
            angle_energy_fn(r, params.angle_params) +
            ub_energy_fn(r, params.urey_bradley_params) +
            dihedral_energy_fn(r, params.dihedral_params) +
            improper_energy_fn(r, params.improper_params) +
            e_cmap +
            e_exc
        )

    mask = getattr(physics_system, "atom_mask", None)
    if mask is None:
        mask = jnp.ones(r.shape[-2], dtype=jnp.bool_)

    # Non-bonded terms. Pallas attrs still require a static Python float for
    # pme_alpha; the pure-JAX / export path threads params.pme_alpha so
    # jax.grad sees the differentiable leaf.
    nb_idx = getattr(neighbor, "idx", neighbor) if neighbor is not None else None
    use_pallas_nb = (
        pallas_enabled
        and pallas_nonbonded_nl is not None
        and nb_idx is not None
        and not use_lj_pme
        and not use_prolate
        and not use_rf
        and comb_rule == "lorentz_berthelot"
    )
    if use_lj_pme and has_pbc and not is_implicit:
        lj_nb = nb_idx if nb_idx is not None else _all_pairs_neighbor_idx(int(r.shape[0]))
        e_lj = lj_pme_total_dispersion_energy(
            r,
            sigmas_p,
            epsilons_p,
            box_arr,
            lj_nb,
            cutoff=cutoff_lj,
            alpha_lj=None if lj_pme_alpha is None else float(lj_pme_alpha),
            grid_dims=grid_dims,
            order=int(kwargs.get("lj_pme_order", 5)),
            atom_mask=mask,
            excl_indices=excl_pair_idx,
            excl_mask=excl_pair_mask,
            lj_combining_rule=comb_rule,
            exceptions_use_pbc=exceptions_use_pbc,
        )
    elif use_pallas_nb:
        e_nb = pallas_nonbonded_nl(
            r,
            charges_p,
            sigmas_p,
            epsilons_p,
            mask,
            nb_idx,
            excl_idx,
            excl_sv,
            excl_se,
            box=pallas_box,
            pme_alpha=pme_alpha_static,
            cutoff=float(cutoff_lj),
            coulomb_constant=COULOMB_CONSTANT,
            lj_switch_width=_lj_sw,
            soft_core_lambda=1.0,
            include_pme_excl_erf=True,
            rf_dielectric=rf_dielectric if use_rf else None,
        )
        e_lj = e_nb
    elif nb_idx is not None:
        if comb_rule == "lorentz_berthelot":
            e_lj = chunked_lj_energy_nl(
                r, sigmas_p, epsilons_p, excl_idx, excl_sv, nb_idx,
                displacement_fn, cutoff_lj, tile_size, _lj_sw,
            )
        else:
            e_lj = _pure_lj_nl(
                r, sigmas_p, epsilons_p, excl_idx, excl_sv, nb_idx,
                displacement_fn, cutoff_lj, _lj_sw, comb_rule, mask,
            )
    elif comb_rule == "lorentz_berthelot" and _lj_sw <= 0.0:
        e_lj = chunked_lj_energy(
            r, sigmas_p, epsilons_p, excl_idx, excl_sv, displacement_fn, cutoff_lj, tile_size
        )
    else:
        e_lj = _pure_lj_dense(
            r, sigmas_p, epsilons_p, excl_idx, excl_sv, displacement_fn,
            cutoff_lj, _lj_sw, comb_rule, mask,
        )

    e_direct = jnp.array(0.0, dtype=r.dtype)
    if use_prolate and has_pbc and not is_implicit:
        e_direct = prolate_spme_electrostatics(
            r,
            charges_p,
            box_arr,
            r_c=cutoff_elec_eff,
            cutoff=cutoff_elec_eff,
            grid_dims=grid_dims,
            order=pme_order,
            neighbor_idx=nb_idx,
            atom_mask=mask,
            excl_indices=excl_pair_idx,
            excl_mask=excl_pair_mask,
            exceptions_use_pbc=exceptions_use_pbc,
            include_background=True,
            use_pallas_pme=kwargs.get("use_pallas_pme", use_pallas),
        )
    elif not use_pallas_nb:
        if nb_idx is not None:
            e_direct = _pure_coulomb_nl(
                r, charges_p, excl_idx, excl_se, nb_idx, displacement_fn,
                pme_alpha_p, cutoff_elec_eff, mask, elec_method, rf_dielectric,
            )
        else:
            e_direct = _pure_coulomb_dense(
                r, charges_p, excl_idx, excl_se, displacement_fn,
                pme_alpha_p, cutoff_elec_eff, mask, elec_method, rf_dielectric,
            )

    # PME Reciprocal (only when periodic explicit solvent with pme_alpha > 0)
    e_recip = jnp.array(0.0, dtype=r.dtype)
    if (
        has_pbc
        and not is_implicit
        and not use_prolate
        and not use_rf
        and pme_alpha_static > 0.0
        and grid_dims is not None
    ):
        _pallas_pme = pme.resolve_use_pallas_pme(kwargs.get("use_pallas_pme", use_pallas))
        pme_alpha_arg = cast("Any", pme_alpha_p)
        e_recip = (
            pme.spme_reciprocal_energy(
                r, charges_p, mask, box_arr, grid_dims, pme_alpha_arg, pme_order, _pallas_pme
            )
            + pme.spme_self_energy(charges_p, mask, pme_alpha_arg)
            + pme.spme_background_energy(charges_p, mask, pme_alpha_arg, box_arr)
        )

    e_solv = jnp.array(0.0, dtype=r.dtype)
    if is_implicit:
        radii_p = getattr(params, "radii", None)
        if radii_p is None or radii_p.size == 0:
            radii_p = getattr(physics_system, "radii", None)
        if radii_p is None or radii_p.size == 0:
            radii_p = jnp.ones_like(charges_p)
        sr_p = getattr(params, "scaled_radii", None)
        if sr_p is None or sr_p.size == 0:
            sr_p = getattr(physics_system, "scaled_radii", None)
        if pallas_enabled and gb_use_neighbor_list and neighbor is not None and pallas_gb_ace_nl is not None:
            nb_idx = getattr(neighbor, "idx", neighbor)
            e_solv = pallas_gb_ace_nl(
                r, charges_p, radii_p, nb_idx, atom_mask=mask, scaled_radii=sr_p, include_ace=True
            )
        else:
            gb_mask = 1.0 - jnp.eye(r.shape[-2])
            e_gb, born_r = generalized_born.compute_gb_energy(
                r, charges_p, radii_p, mask=gb_mask, energy_mask=None, scaled_radii=sr_p
            )
            e_ace = jnp.sum(
                jnp.where(mask, generalized_born.compute_ace_nonpolar_energy(radii_p, born_r), 0.0)
            )
            e_solv = e_gb + e_ace

    e_tail = jnp.array(0.0, dtype=r.dtype)
    if (
        has_pbc
        and not is_implicit
        and not use_lj_pme
        and bool(use_dispersion_correction)
    ):
        e_tail = explicit_corrections.lj_dispersion_tail_energy(
            box_arr, sigmas_p, epsilons_p, cutoff_lj, mask
        )
    return e_total + e_lj + e_direct + e_recip + e_tail + e_solv

  params = DifferentiableParams.from_system(physics_system)
  def is_none_leaf(x):
      return x is None
  if pme_alpha is not None:
      params = eqx.tree_at(
          lambda p: p.pme_alpha, params, jnp.asarray(pme_alpha), is_leaf=is_none_leaf
      )
  if exc_sig_static is not None:
      params = eqx.tree_at(
          lambda p: p.exception_sigmas, params, jnp.asarray(exc_sig_static), is_leaf=is_none_leaf
      )
  if exc_eps_static is not None:
      params = eqx.tree_at(
          lambda p: p.exception_epsilons, params, jnp.asarray(exc_eps_static), is_leaf=is_none_leaf
      )
  if exc_q_static is not None:
      params = eqx.tree_at(
          lambda p: p.exception_chargeprods, params, jnp.asarray(exc_q_static), is_leaf=is_none_leaf
      )
  return params, total_energy_pure_impl


def _normalize_lj_combining_rule(rule: str | None) -> str:
  """Canonicalize LJ combining rule names used by the pure energy factory."""
  raw = "lorentz_berthelot" if rule is None else str(rule)
  norm = raw.strip().lower().replace("-", "_")
  if norm not in ("lorentz_berthelot", "geometric"):
    raise ValueError(
      f"Unsupported lj_combining_rule={rule!r}; "
      "expected 'lorentz_berthelot' or 'geometric'."
    )
  return norm


def _normalize_electrostatic_splitting(splitting: str | bool | None) -> str:
  """Canonicalize electrostatic splitting to ``'ewald'`` or ``'prolate_p1'``."""
  if splitting is True:
    return "prolate_p1"
  if splitting in (None, False, "", "ewald", "pme"):
    return "ewald"
  token = str(splitting).strip().lower().replace("-", "_")
  if token in ("prolate_p1", "prolate", "prolate_pme"):
    return "prolate_p1"
  if token in ("ewald", "pme"):
    return "ewald"
  raise ValueError(
    f"Unsupported electrostatic_splitting={splitting!r}; expected 'ewald' or 'prolate_p1'."
  )


def _pair_exclusion_scales(
  n_atoms: int,
  excl_idx: Array,
  excl_scales: Array,
  dtype: Any,
) -> Array:
  """Dense ``(N, N)`` exclusion scales matching the chunked LJ/Coulomb convention."""
  if excl_idx is None or getattr(excl_idx, "size", 0) == 0:
    return jnp.ones((n_atoms, n_atoms), dtype=dtype)
  excl_i = jnp.asarray(excl_idx)
  excl_s = jnp.asarray(excl_scales, dtype=dtype)
  j_idx = jnp.arange(n_atoms)
  matches = (j_idx[None, None, :] == excl_i[:, :, None]) & (excl_i[:, :, None] >= 0)
  pair_scale = jnp.sum(jnp.where(matches, excl_s[:, :, None], 0.0), axis=1)
  return jnp.where(jnp.any(matches, axis=1), pair_scale, 1.0).astype(dtype)


def _dense_pair_displacements(
  r: Array,
  displacement_fn: space.DisplacementFn,
) -> tuple[Array, Array]:
  dr = jax.vmap(lambda ri: jax.vmap(lambda rj: displacement_fn(ri, rj))(r))(r)
  dist = jnp.sqrt(jnp.sum(dr * dr, axis=-1) + jnp.asarray(1e-30, dtype=r.dtype))
  return dr, dist


def _pure_lj_dense(
  r: Array,
  sigmas: Array,
  epsilons: Array,
  excl_idx: Array,
  excl_sv: Array,
  displacement_fn: space.DisplacementFn,
  cutoff: float,
  switch_width: float,
  combining_rule: str,
  atom_mask: Array,
) -> Array:
  """Dense LJ with optional C2 switch and Lorentz-Berthelot / geometric combining."""
  n_atoms = int(r.shape[0])
  _, dist = _dense_pair_displacements(r, displacement_fn)
  pair_scale = _pair_exclusion_scales(n_atoms, excl_idx, excl_sv, r.dtype)
  sig_ij, eps_ij = _combine_lj_pair(
    sigmas[:, None], sigmas[None, :], epsilons[:, None], epsilons[None, :], combining_rule
  )
  idx = jnp.arange(n_atoms)
  mask = (idx[:, None] != idx[None, :]) & atom_mask[:, None] & atom_mask[None, :]
  if cutoff > 0:
    mask = mask & (dist < cutoff)
  inv_ds = 1.0 / jnp.where(dist > 0.0, dist, 1.0)
  inv_r6 = jnp.where(mask & (dist > 0.0), (sig_ij * inv_ds) ** 6, 0.0)
  switch = lj_switch_weight(dist, cutoff, None if switch_width <= 0.0 else switch_width)
  energy = jnp.where(mask & (dist > 0.0), 4.0 * eps_ij * (inv_r6 ** 2 - inv_r6) * switch, 0.0)
  return 0.5 * jnp.sum(energy * pair_scale)


def _pure_lj_nl(
  r: Array,
  sigmas: Array,
  epsilons: Array,
  excl_idx: Array,
  excl_sv: Array,
  neighbor_idx: Array,
  displacement_fn: space.DisplacementFn,
  cutoff: float,
  switch_width: float,
  combining_rule: str,
  atom_mask: Array,
) -> Array:
  """Neighbor-list LJ with combining-rule support (used when the rule is geometric)."""
  n_atoms = int(r.shape[0])
  i_idx = jnp.arange(n_atoms, dtype=jnp.int32)[:, None]
  nb_clean = jnp.where(neighbor_idx < 0, n_atoms, neighbor_idx)
  valid = (nb_clean >= 0) & (nb_clean < n_atoms) & (nb_clean != i_idx)
  j_safe = jnp.clip(nb_clean, 0, max(n_atoms - 1, 0))
  valid = valid & atom_mask[:, None] & atom_mask[j_safe]
  dr = jax.vmap(jax.vmap(displacement_fn, (None, 0)), (0, 0))(r, r[j_safe])
  dist = jnp.sqrt(jnp.sum(dr * dr, axis=-1) + jnp.asarray(1e-30, dtype=r.dtype))
  if cutoff > 0:
    valid = valid & (dist < cutoff)
  pair_scale = _pair_exclusion_scales(n_atoms, excl_idx, excl_sv, r.dtype)
  scale_ij = jnp.take_along_axis(pair_scale, j_safe, axis=1)
  sig_ij, eps_ij = _combine_lj_pair(
    sigmas[:, None], sigmas[j_safe], epsilons[:, None], epsilons[j_safe], combining_rule
  )
  inv_ds = 1.0 / jnp.where(dist > 0.0, dist, 1.0)
  inv_r6 = jnp.where(valid & (dist > 0.0), (sig_ij * inv_ds) ** 6, 0.0)
  switch = lj_switch_weight(dist, cutoff, None if switch_width <= 0.0 else switch_width)
  energy = jnp.where(
    valid & (dist > 0.0), 4.0 * eps_ij * (inv_r6 ** 2 - inv_r6) * switch * scale_ij, 0.0
  )
  return 0.5 * jnp.sum(energy)


def _pure_coulomb_pair_energy(
  dist: Array,
  q_ij: Array,
  pair_scale: Array,
  mask: Array,
  pme_alpha: Array,
  cutoff: float,
  electrostatic_method: str,
  reaction_field_dielectric: float,
) -> Array:
  """Direct-space Coulomb pair energies for PME/Ewald, cutoff, or reaction field."""
  dist_safe = jnp.where(dist > 0.0, dist, 1.0)
  method = str(electrostatic_method).lower()
  if method in ("reaction_field", "rf") and cutoff > 0.0:
    k_rf, c_rf = openmm_reaction_field_coefficients(cutoff, reaction_field_dielectric)
    e_pair = COULOMB_CONSTANT * q_ij * (1.0 / dist_safe + k_rf * (dist_safe ** 2) - c_rf)
  else:
    erf_term = jax.scipy.special.erf(pme_alpha * dist_safe)
    e_pair = COULOMB_CONSTANT * q_ij * (pair_scale - erf_term) / dist_safe
    pair_scale = jnp.ones_like(pair_scale)
  if cutoff > 0:
    mask = mask & (dist < cutoff)
  return jnp.where(mask & (dist > 0.0), e_pair * pair_scale, 0.0)


def _pure_coulomb_dense(
  r: Array,
  charges: Array,
  excl_idx: Array,
  excl_se: Array,
  displacement_fn: space.DisplacementFn,
  pme_alpha: Array,
  cutoff: float,
  atom_mask: Array,
  electrostatic_method: str,
  reaction_field_dielectric: float,
) -> Array:
  n_atoms = int(r.shape[0])
  _, dist = _dense_pair_displacements(r, displacement_fn)
  pair_scale = _pair_exclusion_scales(n_atoms, excl_idx, excl_se, r.dtype)
  q_ij = charges[:, None] * charges[None, :]
  idx = jnp.arange(n_atoms)
  mask = (idx[:, None] != idx[None, :]) & atom_mask[:, None] & atom_mask[None, :]
  e_pair = _pure_coulomb_pair_energy(
    dist,
    q_ij,
    pair_scale,
    mask,
    pme_alpha,
    cutoff,
    electrostatic_method,
    reaction_field_dielectric,
  )
  return 0.5 * jnp.sum(e_pair)


def _pure_coulomb_nl(
  r: Array,
  charges: Array,
  excl_idx: Array,
  excl_se: Array,
  neighbor_idx: Array,
  displacement_fn: space.DisplacementFn,
  pme_alpha: Array,
  cutoff: float,
  atom_mask: Array,
  electrostatic_method: str,
  reaction_field_dielectric: float,
) -> Array:
  n_atoms = int(r.shape[0])
  i_idx = jnp.arange(n_atoms, dtype=jnp.int32)[:, None]
  nb_clean = jnp.where(neighbor_idx < 0, n_atoms, neighbor_idx)
  valid = (nb_clean >= 0) & (nb_clean < n_atoms) & (nb_clean != i_idx)
  j_safe = jnp.clip(nb_clean, 0, max(n_atoms - 1, 0))
  valid = valid & atom_mask[:, None] & atom_mask[j_safe]
  dr = jax.vmap(jax.vmap(displacement_fn, (None, 0)), (0, 0))(r, r[j_safe])
  dist = jnp.sqrt(jnp.sum(dr * dr, axis=-1) + jnp.asarray(1e-30, dtype=r.dtype))
  pair_scale = _pair_exclusion_scales(n_atoms, excl_idx, excl_se, r.dtype)
  scale_ij = jnp.take_along_axis(pair_scale, j_safe, axis=1)
  q_ij = charges[:, None] * charges[j_safe]
  e_pair = _pure_coulomb_pair_energy(
    dist,
    q_ij,
    scale_ij,
    valid,
    pme_alpha,
    cutoff,
    electrostatic_method,
    reaction_field_dielectric,
  )
  return 0.5 * jnp.sum(e_pair)


def _dense_excl_pair_list(excl_idx: Array | None) -> tuple[Array | None, Array | None]:
  """Convert per-atom ``(N, M)`` exclusions to a unique undirected pair list."""
  if excl_idx is None or getattr(excl_idx, "size", 0) == 0:
    return None, None
  idx = np.asarray(excl_idx)
  if idx.ndim != 2:
    return None, None
  pairs: list[list[int]] = []
  seen: set[tuple[int, int]] = set()
  n_atoms, n_slots = idx.shape
  for i in range(n_atoms):
    for k in range(n_slots):
      j = int(idx[i, k])
      if j < 0:
        continue
      a, b = (i, j) if i < j else (j, i)
      if (a, b) in seen:
        continue
      seen.add((a, b))
      pairs.append([a, b])
  if not pairs:
    return None, None
  pair_arr = jnp.asarray(pairs, dtype=jnp.int32)
  return pair_arr, jnp.ones((pair_arr.shape[0],), dtype=bool)


def _all_pairs_neighbor_idx(n_atoms: int) -> Array:
  return jnp.broadcast_to(jnp.arange(n_atoms, dtype=jnp.int32), (n_atoms, n_atoms))


# ---------------------------------------------------------------------------
# Phase 1 migration: PhysicsSystem -> MolecularBundle factory
# ---------------------------------------------------------------------------


def _next_bucket(n: int, buckets: tuple, *, use_size_buckets: bool = True) -> int:
    """Return the smallest bucket >= n, or n itself when size-bucketing is off."""
    if not use_size_buckets:
        return int(n)
    for b in buckets:
        if n <= b:
            return b
    return buckets[-1]


def _effective_bucket_count(real_n: int, target_n: int | None, axis_name: str) -> int:
    """Return the count to select a bucket against: the real count, or an
    explicit override that must be >= the real count.

    An explicit target can only pad UP, never truncate real topology data --
    mirrors the same safety check in the deprecated prolix.padding.pad_array.
    """
    if target_n is None:
        return real_n
    if target_n < real_n:
        raise ValueError(
            f"target_bucket_counts['{axis_name}']={target_n} is smaller than "
            f"the real count ({real_n}); an explicit target can only pad up, "
            f"never truncate real data."
        )
    return target_n


_AXIS_LADDERS = {
    "atom": ATOM_BUCKETS,
    "bond": BOND_BUCKETS,
    "angle": ANGLE_BUCKETS,
    "dihedral": DIHEDRAL_BUCKETS,
    "water": WATER_BUCKETS,
    "excl": EXCL_BUCKETS,
    "cmap": CMAP_BUCKETS,
    "exception": EXCEPTION_BUCKETS,
}


def _validate_target_bucket_counts(target_bucket_counts: dict[str, int]) -> None:
    """Reject unknown axis keys and out-of-range targets before any bucket
    arithmetic runs, rather than letting a typo silently no-op or an
    overflow surface as an unrelated internal assertion later."""
    unknown = set(target_bucket_counts) - set(_AXIS_LADDERS)
    if unknown:
        raise ValueError(
            f"target_bucket_counts has unknown key(s) {sorted(unknown)}; "
            f"valid keys are {sorted(_AXIS_LADDERS)}"
        )
    for axis, target in target_bucket_counts.items():
        ladder = _AXIS_LADDERS[axis]
        if target > ladder[-1]:
            raise ValueError(
                f"target_bucket_counts['{axis}']={target} exceeds the largest "
                f"{axis} bucket ({ladder[-1]}); valid buckets are {ladder}"
            )


def _pad_1d(arr, bucket: int, dtype=None):
    """Pad a 1D array to bucket length; return zeros if arr is None or empty."""
    import jax.numpy as jnp

    if arr is None or (hasattr(arr, "size") and arr.size == 0):
        return jnp.zeros(bucket, dtype=dtype or jnp.float32)
    pad = bucket - arr.shape[0]
    return jnp.pad(arr, (0, pad))


def _pad_2d(arr, bucket: int, cols: int, dtype=None):
    """Pad a 2D array to (bucket, cols); return zeros if arr is None or empty.

    ``dtype`` is enforced unconditionally (real-data branch included) --
    every call site passes an explicit ``dtype`` expecting it to be a hard
    guarantee (index arrays as int32, param arrays as float32), not merely
    a fallback for the empty case. Previously this branch silently trusted
    whatever dtype the upstream merged-topology data happened to arrive in
    via ``jnp.pad`` (which preserves input dtype) -- under
    ``jax_enable_x64``, upstream int index arrays (e.g. bond/angle/dihedral
    indices) could arrive as float64, silently producing a float-typed
    ``bond_idx``/etc. on the bundle. Harmless for plain indexing (JAX
    truncates during gather), but fatal for any consumer that partitions
    dynamic/static or differentiable/non-differentiable fields by dtype --
    e.g. ``eqx.filter_grad`` (used internally by
    ``flash_explicit.py::flash_explicit_forces``) then treats the
    index array as a differentiable leaf, producing a tracer where
    downstream code (``topology.find_bonded_exclusions``) expects a
    concrete array, crashing with ``TracerArrayConversionError``. Found via
    ``tests/physics/test_flash_dense_parity.py`` (debt 761).
    """
    import jax.numpy as jnp

    if arr is None or (hasattr(arr, "size") and arr.size == 0):
        return jnp.zeros((bucket, cols), dtype=dtype or jnp.int32)
    pad = bucket - arr.shape[0]
    padded = jnp.pad(arr, ((0, pad), (0, 0)))
    return padded.astype(dtype) if dtype is not None else padded


def _mask(n_real: int, bucket: int):
    """Bool mask: True for first n_real entries, False for padding."""
    import jax.numpy as jnp

    return jnp.concatenate(
        [jnp.ones(n_real, dtype=bool), jnp.zeros(bucket - n_real, dtype=bool)]
    )


def _pad_positions_with_ghost_lattice(pos, bucket: int, box_size, dtype=None):
    """Pad positions to ``bucket`` rows, placing padding (ghost) rows on a
    uniform sub-lattice filling the periodic box instead of the coordinate
    origin (debt 772).

    Zero-filling ghost positions (the previous behavior, matching
    ``_pad_2d``'s general convention) puts every ghost atom exactly at the
    box origin under periodic boundary conditions. For a bundle with a large
    padding fraction (e.g. a 1963-real-atom protein padded to 5000), this
    means hundreds of real atoms near the origin see hundreds of ghost
    "neighbors" once a fixed-capacity neighbor list is built on these
    positions — evicting real neighbor-list entries and silently corrupting
    energy/forces. This is invisible in the current dense O(N^2) energy path
    (every ghost-involving pair is exactly zeroed via ``atom_mask``,
    regardless of position — see ``_lj_energy_masked``/``_coulomb_energy_masked``
    in batched_energy.py — so where ghosts sit has never mattered before now),
    but is a hard blocker for any neighbor-list-based dispatch (debt 760).

    Ghost atoms carry zero force everywhere in the energy path already, so
    their position is otherwise physically irrelevant — a deterministic,
    non-overlapping uniform lattice is the correct, cheap choice: no bias,
    bounded and predictable neighbor-list occupancy (measured: ~1.75x
    direct-space overhead for the 5000/32A-box/9A-cutoff class, vs ~10x and
    silently wrong when ghosts pile up at the origin).

    Note: this only fixes the *initial* placement. Ghost atoms have nonzero
    mass (see ``masses_padded`` below, ``constant_values=1.0``) and the
    Langevin O-step (``settle.py``) is not atom_mask-aware, so ghosts still
    receive stochastic momentum kicks and will drift from this lattice over
    a trajectory. Not fixed here — deferred to debt 760's dispatch-carry
    implementation (the first place a live, running trajectory with a real
    neighbor list actually exists to test against); see debt 772.

    Args:
        pos: (n, 3) real positions, or None/empty.
        bucket: total padded row count.
        box_size: (3,) box edge lengths, or None/non-positive for
            non-periodic systems — falls back to zero-fill (no periodic
            wraparound to place ghosts sensibly against, and non-periodic
            dispatch has no neighbor-list capacity concern to protect).
        dtype: output dtype.

    Returns:
        (bucket, 3) array.
    """
    import jax.numpy as jnp
    import numpy as np

    # Preserve pos's own dtype (matching _pad_2d's actual behavior, which
    # pads via jnp.pad and never touches dtype for the non-empty case --
    # under jax_enable_x64=True with a float64 pos, that means output stays
    # float64 despite the dtype=jnp.float32 call-site argument). Forcing
    # out_dtype unconditionally here broke that under x64
    # (tests/physics/test_b1_water_pme_parity.py enables x64 explicitly) --
    # a real regression caught by the existing test suite, not just a
    # theoretical risk. `dtype` is only a fallback for the all-empty case.
    if pos is None or (hasattr(pos, "size") and pos.size == 0):
        out_dtype = dtype or jnp.float32
        real = np.zeros((0, 3), dtype=np.float64)
    else:
        out_dtype = pos.dtype if hasattr(pos, "dtype") else (dtype or jnp.float32)
        real = np.asarray(pos, dtype=np.float64)

    n = real.shape[0]
    n_ghost = bucket - n
    if n_ghost <= 0:
        return jnp.asarray(real, dtype=out_dtype)

    box_np = None if box_size is None else np.asarray(box_size, dtype=np.float64)
    if box_np is not None and box_np.shape == (3, 3):
        box_np = np.diag(box_np)
    if box_np is None or box_np.shape != (3,) or np.any(box_np <= 0):
        ghost = np.zeros((n_ghost, 3), dtype=np.float64)
        return jnp.asarray(np.concatenate([real, ghost], axis=0), dtype=out_dtype)

    m = max(int(np.ceil(n_ghost ** (1.0 / 3.0))), 1)
    axes = [np.linspace(0.0, box_np[d], num=m, endpoint=False) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    ghost = grid[:n_ghost]

    return jnp.asarray(np.concatenate([real, ghost], axis=0), dtype=out_dtype)


def _pad_3d(arr, bucket: int, d1: int, d2: int, dtype=None):
    """Pad a 3D array to (bucket, d1, d2); return zeros if arr is None or empty."""
    import jax.numpy as jnp

    if arr is None or (hasattr(arr, "size") and arr.size == 0):
        return jnp.zeros((bucket, d1, d2), dtype=dtype or jnp.float32)
    arr = jnp.asarray(arr)
    if arr.ndim != 3:
        msg = f"expected 3D cmap grid, got ndim={arr.ndim}"
        raise ValueError(msg)
    if arr.shape[0] >= bucket:
        out = arr[:bucket]
        return out.astype(dtype) if dtype is not None else out
    pad = bucket - arr.shape[0]
    out = jnp.pad(arr, ((0, pad), (0, 0), (0, 0)))
    return out.astype(dtype) if dtype is not None else out


def _dense_excl_to_pair_list(
    excl_indices,
    excl_scales_vdw,
    excl_scales_elec,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Convert PhysicsSystem dense ``(N, M)`` excl layout to bundle ``(E, 2)`` pairs."""

    if excl_indices is None or getattr(excl_indices, "size", 0) == 0:
        return None, None, None, 0

    idx = np.asarray(excl_indices)
    if idx.ndim == 2 and idx.shape[1] == 2 and not np.any(idx < 0):
        n = int(idx.shape[0])
        sv = np.asarray(excl_scales_vdw) if excl_scales_vdw is not None else np.ones(n)
        se = np.asarray(excl_scales_elec) if excl_scales_elec is not None else np.ones(n)
        return idx.astype(np.int32), sv.astype(np.float32), se.astype(np.float32), n

    if idx.ndim != 2:
        msg = f"excl_indices must be 2D, got ndim={idx.ndim}"
        raise ValueError(msg)

    sv = np.asarray(excl_scales_vdw, dtype=np.float32)
    se = np.asarray(excl_scales_elec, dtype=np.float32)
    pairs: list[list[int]] = []
    vdw: list[float] = []
    elec: list[float] = []
    seen: set[tuple[int, int]] = set()
    n_atoms, n_slots = idx.shape
    for i in range(n_atoms):
        for k in range(n_slots):
            j = int(idx[i, k])
            if j < 0:
                continue
            a, b = (i, j) if i < j else (j, i)
            key = (a, b)
            if key in seen:
                continue
            seen.add(key)
            pairs.append([a, b])
            vdw.append(float(sv[i, k] if sv.size else 1.0))
            elec.append(float(se[i, k] if se.size else 1.0))
    n = len(pairs)
    if n == 0:
        return None, None, None, 0
    return (
        np.array(pairs, dtype=np.int32),
        np.array(vdw, dtype=np.float32),
        np.array(elec, dtype=np.float32),
        n,
    )


def _flatten_multi_term_torsions(
    indices,
    params,
) -> tuple[object, object, int]:
    """Flatten PhysicsSystem (N, T, P) torsion params to bundle (N*T, P) layout.

    PhysicsSystem stores ``dihedral_params`` / ``improper_params`` as
    ``(N_torsions, N_terms, P)``. MolecularBundle stores one row per term.
    """
    import jax.numpy as jnp

    if indices is None or (hasattr(indices, "size") and indices.size == 0):
        return indices, params, 0
    indices = jnp.asarray(indices)
    params = jnp.asarray(params)
    if params.ndim == 2:
        return indices, params, int(indices.shape[0])
    if params.ndim == 3:
        n_terms = int(params.shape[1])
        flat_idx = jnp.repeat(indices, n_terms, axis=0)
        flat_params = params.reshape(-1, params.shape[-1])
        return flat_idx, flat_params, int(flat_idx.shape[0])
    msg = f"expected params ndim 2 or 3, got {params.ndim}"
    raise ValueError(msg)


def make_bundle_from_system(
    system,
    boundary_condition: Literal["free", "periodic"] = "periodic",
    exclusion_spec: Any = None,
    target_bucket_counts: dict[str, int] | None = None,
    use_size_buckets: bool = True,
    *,
    has_implicit_solvent: bool | None = None,
) -> MolecularBundle:
    """Convert a PhysicsSystem to a MolecularBundle with bucketed padding.

    All Optional fields are resolved; None becomes zeros. This factory is
    the entry point for the Phase 2a OpenMM parity harness.

    Args:
        system: PhysicsSystem (or compatible object with getattr access).
        boundary_condition: "periodic" or "free".
        exclusion_spec: Optional ``ExclusionSpec``; when provided, populates
            ``excl_*`` pair lists and ``exception_*`` fields on the bundle.
        target_bucket_counts: Optional per-axis overrides (keys: "atom",
            "bond", "angle", "dihedral", "water", "excl", "cmap",
            "exception") forcing that axis to pad up to an explicit count
            instead of the smallest bucket that fits the real data. Lets
            two systems with different real topology be forced into the
            same MolecularShapeSpec bucket (debt 756). Raises ValueError if
            an override is smaller than the real count for that axis.
        use_size_buckets: If True (default), pad to ATOM_BUCKETS / bonded
            ladders so heterogeneous systems share a JIT key. If False, pad
            each axis to its exact count — one long homogeneous run pays no
            ghost-atom pair work.

    Returns:
        MolecularBundle with all arrays padded to bucket sizes.

    Notes:
        Multi-term ``dihedral_params`` / ``improper_params`` ``(N, T, P)`` are
        flattened to one bundle row per term via ``_flatten_multi_term_torsions``.
        Dense ``excl_indices`` ``(N, M)`` are converted to ``(E, 2)`` pair lists.
    """
    import jax.numpy as jnp

    def _get(attr, default=None):
        return getattr(system, attr, default)

    pos = system.positions
    n = pos.shape[0]
    _tbc = target_bucket_counts or {}
    _validate_target_bucket_counts(_tbc)
    n_eff = _effective_bucket_count(n, _tbc.get("atom"), "atom")

    def _nb(count, ladder):
        return _next_bucket(count, ladder, use_size_buckets=use_size_buckets)
    a = _nb(n_eff, ATOM_BUCKETS)

    # --- bonded topology -------------------------------------------------
    bonds = _get("bonds")
    bp = _get("bond_params")
    nb = 0 if bonds is None or bonds.size == 0 else bonds.shape[0]
    nb_eff = _effective_bucket_count(nb, _tbc.get("bond"), "bond")
    bb = _nb(max(nb_eff, 1), BOND_BUCKETS)

    angles = _get("angles")
    ap = _get("angle_params")
    na = 0 if angles is None or angles.size == 0 else angles.shape[0]
    na_eff = _effective_bucket_count(na, _tbc.get("angle"), "angle")
    ab = _nb(max(na_eff, 1), ANGLE_BUCKETS)

    dihs = _get("dihedrals")
    if dihs is None:
        # MergedTopology (topology_merger.py) names this field proper_dihedrals,
        # not dihedrals -- same fallback convention already used a few lines up
        # in this file's make_energy_fn (system.py:61-63) for the same mismatch.
        dihs = _get("proper_dihedrals")
    dp = _get("dihedral_params")
    dihs, dp, nd = _flatten_multi_term_torsions(dihs, dp)
    nd_eff = _effective_bucket_count(nd, _tbc.get("dihedral"), "dihedral")
    db = _nb(max(nd_eff, 1), DIHEDRAL_BUCKETS)

    imps = _get("impropers")
    imp_p = _get("improper_params")
    imps, imp_p, ni = _flatten_multi_term_torsions(imps, imp_p)

    ub = _get("urey_bradley_bonds")
    ub_p = _get("urey_bradley_params")
    nub = 0 if ub is None or ub.size == 0 else ub.shape[0]

    # --- water -----------------------------------------------------------
    wi = _get("water_indices")
    nw = 0 if wi is None or wi.size == 0 else wi.shape[0]
    nw_eff = _effective_bucket_count(nw, _tbc.get("water"), "water")
    wb = _nb(max(nw_eff, 1), WATER_BUCKETS)

    # --- exclusions -------------------------------------------------------
    # PhysicsSystem: dense (N, max_excl) or pair list (E, 2). Bundle: (E, 2).
    excl = _get("excl_indices")
    excl_sv = _get("excl_scales_vdw")
    excl_se = _get("excl_scales_elec")
    if exclusion_spec is not None:

        dense_i, dense_sv, dense_se = map_exclusions_to_dense_padded(exclusion_spec)
        excl, excl_sv, excl_se, ne = _dense_excl_to_pair_list(
            dense_i, dense_sv, dense_se
        )
    else:
        excl, excl_sv, excl_se, ne = _dense_excl_to_pair_list(excl, excl_sv, excl_se)
    ne_eff = _effective_bucket_count(ne, _tbc.get("excl"), "excl")
    eb = _nb(max(ne_eff, 1), EXCL_BUCKETS)

    # --- exclusions (per-atom-row form, for NL/flash kernels; debt 765) ---
    # Every neighbor-list/flash consumer (this file's own make_energy_fn NL
    # branch, optimization.py's chunked_*_nl, flash_explicit.py,
    # flash_nonbonded.py) needs excl_indices/excl_scales_vdw/excl_scales_elec
    # in the documented (N, max_excl) per-atom-row shape (typing.py:300-302)
    # -- NOT the (E, 2) pair-list MolecularBundle stores above (excl/excl_sv/
    # excl_se). Computed once here, host-side, construction-time-only -- NEVER
    # inside bundle_md.physics_system_from_bundle, which runs per-replica
    # under jax.vmap/jit during real dispatch (this session's heterogeneous-
    # batching confirmation requires per-replica-varying bundle fields, so
    # bundle.excl_indices is a genuine tracer there, not a host array; a
    # numpy-loop reconstruction is only safe at true bundle-construction time,
    # same rationale as map_exclusions_to_dense_padded / _dense_excl_to_pair_list
    # above). exclusion_spec path uses map_exclusions_to_dense_padded directly
    # (same source data _dense_excl_to_pair_list above converts to pairs);
    # the no-exclusion_spec fallback instead converts the just-computed
    # pair-list excl/excl_sv/excl_se (ne real pairs, all valid) via
    # pair_list_to_dense_padded.
    _EXCL_DENSE_MAX = 32
    excl_dense_indices = excl_dense_scales_vdw = excl_dense_scales_elec = None
    if exclusion_spec is not None:

        dense_idx, dense_sv, dense_se = map_exclusions_to_dense_padded(
            exclusion_spec, max_exclusions=_EXCL_DENSE_MAX
        )
        pad_rows = a - dense_idx.shape[0]
        excl_dense_indices = jnp.pad(
            dense_idx, ((0, pad_rows), (0, 0)), constant_values=-1
        )
        excl_dense_scales_vdw = jnp.pad(
            dense_sv, ((0, pad_rows), (0, 0)), constant_values=1.0
        )
        excl_dense_scales_elec = jnp.pad(
            dense_se, ((0, pad_rows), (0, 0)), constant_values=1.0
        )
    elif ne > 0 and excl is not None and excl_sv is not None and excl_se is not None:

        dense_idx, dense_sv, dense_se = pair_list_to_dense_padded(
            excl, excl_sv, excl_se, jnp.ones(ne, dtype=bool), a,
            max_exclusions=_EXCL_DENSE_MAX,
        )
        excl_dense_indices = dense_idx
        excl_dense_scales_vdw = dense_sv
        excl_dense_scales_elec = dense_se

    # --- exceptions (1-4 pairs) -------------------------------------------
    exc_pairs = _get("exception_pairs")
    exc_sig = _get("exception_sigmas")
    exc_eps = _get("exception_epsilons")
    exc_q = _get("exception_chargeprods")
    if exclusion_spec is not None and exclusion_spec.exception_pairs.shape[0] > 0:
        exc_pairs = exclusion_spec.exception_pairs
        exc_sig = exclusion_spec.exception_sigmas
        exc_eps = exclusion_spec.exception_epsilons
        exc_q = exclusion_spec.exception_chargeprods
    nx = 0 if exc_pairs is None or exc_pairs.size == 0 else int(exc_pairs.shape[0])
    nx_eff = _effective_bucket_count(nx, _tbc.get("exception"), "exception")
    xb = _nb(max(nx_eff, 1), EXCEPTION_BUCKETS)

    # --- CMAP -------------------------------------------------------------
    cmap_t = _get("cmap_torsions")
    cmap_g = _get("cmap_energy_grids")
    if cmap_g is None:
        cmap_g = _get("cmap_energy")
    cmap_idx_raw = _get("cmap_indices")
    nc = 0 if cmap_t is None or cmap_t.size == 0 else int(cmap_t.shape[0])
    nc_eff = _effective_bucket_count(nc, _tbc.get("cmap"), "cmap")
    cb = _nb(max(nc_eff, 1), CMAP_BUCKETS)

    cmap_coeffs_in = _get("cmap_coeffs")
    if cmap_coeffs_in is not None and getattr(cmap_coeffs_in, "size", 0) > 0:
        raw_coeffs = jnp.asarray(cmap_coeffs_in, dtype=jnp.float32)
    elif cmap_g is not None and getattr(cmap_g, "size", 0) > 0:
        raw_coeffs = cmap.precompute_cmap_coefficients(jnp.asarray(cmap_g, dtype=jnp.float32))
    else:
        raw_coeffs = jnp.zeros((1, 24, 24, 16), dtype=jnp.float32)

    cmap_g_n = (
        int(cmap_g.shape[0])
        if cmap_g is not None and getattr(cmap_g, "size", 0) > 0
        else 0
    )
    n_maps = int(raw_coeffs.shape[0])
    # Unique map tables are indexed by cmap_indices and can outnumber torsion
    # rows (1UAO + ff19SB: nc=8, n_maps=16). Per-torsion expanded grids have
    # axis-0 == nc; do not treat that length as a unique-map count.
    if cmap_g_n > n_maps and (nc == 0 or cmap_g_n != nc):
        n_maps = cmap_g_n
    mb = _nb(max(n_maps, 1), CMAP_MAP_BUCKETS)
    grid_dim_1 = int(raw_coeffs.shape[1]) if raw_coeffs.ndim == 4 else 24
    grid_dim_2 = int(raw_coeffs.shape[2]) if raw_coeffs.ndim == 4 else 24
    if raw_coeffs.shape[0] < mb:
        cmap_coeffs_padded = jnp.pad(
            raw_coeffs,
            ((0, mb - raw_coeffs.shape[0]), (0, 0), (0, 0), (0, 0)),
        )
    else:
        cmap_coeffs_padded = raw_coeffs[:mb]

    def _bidx(count: int, ladder: tuple[int, ...]) -> int:
        return _bucket_idx(min(count, ladder[-1]) if not use_size_buckets else count, ladder)

    # --- Solute constraints -----------------------------------------------
    c_pairs_in = _get("constraint_pairs")
    c_lens_in = _get("constraint_lengths")
    c_mask_in = _get("constraint_mask")
    n_cons = 0 if c_pairs_in is None or getattr(c_pairs_in, "size", 0) == 0 else int(jnp.asarray(c_pairs_in).shape[0])
    cons_b = _nb(n_cons, CONSTRAINT_BUCKETS)
    constraint_bucket_idx = _bidx(n_cons, CONSTRAINT_BUCKETS)
    if cons_b == 0:
        c_pairs_padded = jnp.zeros((0, 2), dtype=jnp.int32)
        c_lens_padded = jnp.zeros((0,), dtype=jnp.float32)
        c_mask_padded = jnp.zeros((0,), dtype=bool)
    else:
        c_pairs_padded = _pad_2d(c_pairs_in, cons_b, 2, dtype=jnp.int32)
        c_lens_padded = _pad_1d(c_lens_in, cons_b, dtype=jnp.float32)
        c_mask_padded = (
            _pad_1d(c_mask_in, cons_b, dtype=bool)
            if c_mask_in is not None and getattr(c_mask_in, "size", 0) > 0
            else _mask(n_cons, cons_b)
        )
    has_real_constraints = bool(jnp.any(c_mask_padded).item()) if cons_b > 0 else False

    # --- box / PBC -------------------------------------------------------
    box_size = _get("box_size")
    if box_size is None:
        box_size = _get("box")
    has_pbc = (
        boundary_condition == "periodic"
        and box_size is not None
        and bool(jnp.any(jnp.asarray(box_size) != 0).item())
    )
    is_triclinic = False
    if box_size is not None and has_pbc:
        box_arr = jnp.asarray(box_size, dtype=jnp.float32)
        if box_arr.ndim == 2:
            box_mat = box_arr
            off_diag = box_arr - jnp.diag(jnp.diag(box_arr))
            is_triclinic = bool(jnp.max(jnp.abs(off_diag)).item() > 1e-6)
        else:
            box_mat = jnp.diag(box_arr)
    else:
        box_mat = jnp.zeros((3, 3), dtype=jnp.float32)

    if has_implicit_solvent is None:
        has_implicit_solvent = bool(_get("has_implicit_solvent", _get("implicit_solvent", False)))

    # --- shape spec -------------------------------------------------------
    atom_bucket_idx = _bidx(n_eff, ATOM_BUCKETS)
    bond_bucket_idx = _bidx(max(nb_eff, 1), BOND_BUCKETS)
    angle_bucket_idx = _bidx(max(na_eff, 1), ANGLE_BUCKETS)
    dihedral_bucket_idx = _bidx(max(nd_eff, 1), DIHEDRAL_BUCKETS)
    water_bucket_idx = _bidx(max(nw_eff, 1), WATER_BUCKETS)
    excl_bucket_idx = _bidx(max(ne_eff, 1), EXCL_BUCKETS)
    cmap_bucket_idx = _bidx(max(nc_eff, 1), CMAP_BUCKETS)
    cmap_map_bucket_idx = _bidx(max(n_maps, 1), CMAP_MAP_BUCKETS)
    exception_bucket_idx = _bidx(max(nx_eff, 1), EXCEPTION_BUCKETS)

    cosolv_gid_in = _get("cosolvent_group_id")
    has_real_cosolvents = (
        cosolv_gid_in is not None
        and getattr(cosolv_gid_in, "size", 0) > 0
        and bool(np.any(np.asarray(cosolv_gid_in) > 0))
    )

    spec = MolecularShapeSpec(
        atom_bucket_idx=atom_bucket_idx,
        bond_bucket_idx=bond_bucket_idx,
        angle_bucket_idx=angle_bucket_idx,
        dihedral_bucket_idx=dihedral_bucket_idx,
        water_bucket_idx=water_bucket_idx,
        excl_bucket_idx=excl_bucket_idx,
        cmap_bucket_idx=cmap_bucket_idx,
        exception_bucket_idx=exception_bucket_idx,
        has_pbc=has_pbc,
        has_implicit_solvent=bool(has_implicit_solvent),
        boundary_condition=boundary_condition,
        has_real_water=nw > 0,
        use_size_buckets=use_size_buckets,
        exact_n_atoms=0 if use_size_buckets else int(a),
        exact_n_waters=0 if use_size_buckets else int(wb),
        cmap_map_bucket_idx=cmap_map_bucket_idx,
        constraint_bucket_idx=constraint_bucket_idx,
        has_real_constraints=has_real_constraints,
        is_triclinic=is_triclinic,
        has_real_cosolvents=has_real_cosolvents,
    )

    # --- per-atom helpers -------------------------------------------------
    def _pad_atom(attr):
        arr = _get(attr)
        return _pad_1d(arr, a)

    masses_in = _get("masses")
    if masses_in is None or (hasattr(masses_in, "size") and masses_in.size == 0):
        masses_padded = jnp.ones(a, dtype=jnp.float32)
    else:
        masses_in = jnp.asarray(masses_in, dtype=jnp.float32)
        masses_padded = jnp.pad(masses_in, (0, a - masses_in.shape[0]), constant_values=1.0)

    mol_id_in = _get("molecule_id")
    if mol_id_in is None:
        mol_id_in = _get("cosolvent_mol_id")
    if mol_id_in is None or getattr(mol_id_in, "size", 0) == 0:
        molecule_id_padded = jnp.arange(a, dtype=jnp.int32)
    else:
        molecule_id_padded = _pad_1d(jnp.asarray(mol_id_in, dtype=jnp.int32), a, dtype=jnp.int32)

    cosolv_gid_in = _get("cosolvent_group_id")
    if cosolv_gid_in is None or getattr(cosolv_gid_in, "size", 0) == 0:
        cosolvent_group_id_padded = jnp.zeros(a, dtype=jnp.int32)
    else:
        cosolvent_group_id_padded = _pad_1d(jnp.asarray(cosolv_gid_in, dtype=jnp.int32), a, dtype=jnp.int32)

    water_r_oh = float(_get("water_r_OH") or 0.9572)
    water_r_hh = float(_get("water_r_HH") or 1.5139)

    return MolecularBundle(
        positions=_pad_positions_with_ghost_lattice(pos, a, box_size, dtype=jnp.float32),
        masses=masses_padded,
        charges=_pad_atom("charges"),
        sigmas=_pad_atom("sigmas"),
        epsilons=_pad_atom("epsilons"),
        radii=_pad_atom("radii"),
        scaled_radii=_pad_atom("scaled_radii"),
        atom_mask=_mask(n, a),
        n_atoms=jnp.array(n, dtype=jnp.int32),
        box=box_mat,
        # bonds
        bond_idx=_pad_2d(bonds, bb, 2, dtype=jnp.int32),
        bond_params=_pad_2d(bp, bb, 2, dtype=jnp.float32),
        bond_mask=_mask(nb, bb),
        n_bonds=jnp.array(nb, dtype=jnp.int32),
        # angles
        angle_idx=_pad_2d(angles, ab, 3, dtype=jnp.int32),
        angle_params=_pad_2d(ap, ab, 2, dtype=jnp.float32),
        angle_mask=_mask(na, ab),
        n_angles=jnp.array(na, dtype=jnp.int32),
        # proper dihedrals (flattened multi-term)
        dihedral_idx=_pad_2d(dihs, db, 4, dtype=jnp.int32),
        dihedral_params=_pad_2d(dp, db, 3, dtype=jnp.float32),
        dihedral_mask=_mask(nd, db),
        n_dihedrals=jnp.array(nd, dtype=jnp.int32),
        # impropers (flattened multi-term)
        improper_idx=_pad_2d(imps, db, 4, dtype=jnp.int32),
        improper_params=_pad_2d(imp_p, db, 3, dtype=jnp.float32),
        improper_mask=_mask(ni, db),
        improper_is_periodic=jnp.array(
            imp_p is not None
            and getattr(imp_p, "size", 0) > 0
            and int(jnp.asarray(imp_p).shape[-1]) == 3,
            dtype=bool,
        ),
        n_impropers=jnp.array(ni, dtype=jnp.int32),
        # Urey-Bradley
        urey_bradley_idx=_pad_2d(ub, ab, 2, dtype=jnp.int32),
        urey_bradley_params=_pad_2d(ub_p, ab, 2, dtype=jnp.float32),
        urey_bradley_mask=_mask(nub, ab),
        n_urey_bradley=jnp.array(nub, dtype=jnp.int32),
        # CMAP
        cmap_torsion_idx=_pad_2d(cmap_t, cb, 8 if (cmap_t is not None and getattr(cmap_t, "ndim", 0) == 2 and cmap_t.shape[-1] == 8) else 5, dtype=jnp.int32),
        cmap_energy_grids=_pad_3d(
            cmap_g,
            mb,
            int(cmap_g.shape[1]) if cmap_g is not None and getattr(cmap_g, "size", 0) else grid_dim_1,
            int(cmap_g.shape[2]) if cmap_g is not None and getattr(cmap_g, "size", 0) else grid_dim_2,
            dtype=jnp.float32,
        ),
        cmap_mask=_mask(nc, cb),
        n_cmap=jnp.array(nc, dtype=jnp.int32),
        cmap_indices=_pad_1d(cmap_idx_raw, cb, dtype=jnp.int32),
        cmap_coeffs=cmap_coeffs_padded,
        # SETTLE water
        water_indices=_pad_2d(wi, wb, 3, dtype=jnp.int32),
        water_mask=_mask(nw, wb),
        n_waters=jnp.array(nw, dtype=jnp.int32),
        water_r_OH=jnp.array(water_r_oh, dtype=jnp.float32),
        water_r_HH=jnp.array(water_r_hh, dtype=jnp.float32),
        # Solute constraints
        constraint_pairs=c_pairs_padded,
        constraint_lengths=c_lens_padded,
        constraint_mask=c_mask_padded,
        n_constraints=jnp.array(n_cons, dtype=jnp.int32),
        # nonbonded exclusions
        excl_indices=_pad_2d(excl, eb, 2, dtype=jnp.int32),
        excl_scales_vdw=_pad_1d(excl_sv, eb, dtype=jnp.float32),
        excl_scales_elec=_pad_1d(excl_se, eb, dtype=jnp.float32),
        excl_mask=_mask(ne, eb),
        n_excl=jnp.array(ne, dtype=jnp.int32),
        # nonbonded exclusions, per-atom-row form (debt 765)
        excl_dense_indices=excl_dense_indices,
        excl_dense_scales_vdw=excl_dense_scales_vdw,
        excl_dense_scales_elec=excl_dense_scales_elec,
        # 1-4 exception pairs
        exception_pairs=_pad_2d(exc_pairs, xb, 2, dtype=jnp.int32),
        exception_sigmas=_pad_1d(exc_sig, xb, dtype=jnp.float32),
        exception_epsilons=_pad_1d(exc_eps, xb, dtype=jnp.float32),
        exception_chargeprods=_pad_1d(exc_q, xb, dtype=jnp.float32),
        exception_mask=_mask(nx, xb),
        n_exception_pairs=jnp.array(nx, dtype=jnp.int32),
        # nonbonded parameters
        pme_alpha=jnp.array(float(_get("pme_alpha") or (0.34 if has_pbc else 0.0)), dtype=jnp.float32),
        cutoff_distance=jnp.array(float(_get("nonbonded_cutoff") or 9.0), dtype=jnp.float32),
        molecule_id=molecule_id_padded,
        cosolvent_group_id=cosolvent_group_id_padded,
        shape_spec=spec,
    )
