"""Pure-Python lowering of composite :class:`~prolix.knob_surface.KnobSurface` schemas.

Separated into an excluded declaration-bridge module so static U1 reachability
scans (`prolix.governance.redsox_adapter`) measure genuine runtime consumption
in physics, API, and OpenMM execution modules rather than dict-lowering shims.
"""

from __future__ import annotations

from typing import Any

from prolix.batched_energy import solve_ewald_alpha
from prolix.constants import COULOMB_CONSTANT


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
    if isinstance(pme_order, bool) or not isinstance(pme_order, int) or pme_order not in (3, 4, 5):
        raise ValueError(f"pme_order must be 3, 4 or 5, got {pme_order!r}.")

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
        "water_position_solver": str(getattr(constraints, "water_position_solver", "horn")),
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


__all__ = ["lower_knob_surface"]
