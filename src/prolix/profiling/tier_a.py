"""Tier A 2-context OpenMM per-term force decomposition, stratified A0/A1 bounds, and controls."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from prolix.profiling.parity import compute_subgroup_force_parity

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

TIER_A_TERM_NAMES: tuple[str, ...] = (
    "bonded",
    "lj",
    "coulomb_direct",
    "coulomb_recip",
    "exceptions_14",
)


@dataclass(frozen=True, slots=True)
class OpenMMDecomposedForces:
    """Exact 2-context OpenMM per-term force and energy isolation result."""

    total: np.ndarray
    bonded: np.ndarray
    lj: np.ndarray
    coulomb_direct: np.ndarray
    coulomb_recip: np.ndarray
    exceptions_14: np.ndarray
    other: np.ndarray
    energies_kcal_mol: dict[str, float]
    provenance: dict[str, Any] = field(default_factory=dict)

    def term_dict(self) -> dict[str, np.ndarray]:
        """Return isolated OpenMM force arrays keyed by canonical Tier A term names."""
        terms: dict[str, np.ndarray] = {
            "bonded": self.bonded,
            "lj": self.lj,
            "coulomb_direct": self.coulomb_direct,
            "coulomb_recip": self.coulomb_recip,
            "exceptions_14": self.exceptions_14,
        }
        if self.other.size > 0 and float(np.max(np.abs(self.other))) > 0.0:
            terms["other"] = self.other
        return terms

    def reconstruction_max_abs_err(self) -> float:
        """Return max absolute residual between ``total`` and the sum of isolated terms."""
        reconstructed = (
            self.bonded
            + self.lj
            + self.coulomb_direct
            + self.coulomb_recip
            + self.exceptions_14
            + self.other
        )
        if self.total.size == 0:
            return 0.0
        return float(np.max(np.abs(self.total - reconstructed)))


def _create_openmm_context(
    system: Any,
    *,
    platform_name: str,
    precision: str,
    open_context_fn: Callable[[Any, Any], tuple[Any, dict[str, Any]]] | None,
) -> tuple[Any, Any, dict[str, Any]]:
    import openmm as mm

    integ = mm.VerletIntegrator(0.001)
    if open_context_fn is not None:
        ctx, prov = open_context_fn(system, integ)
        return ctx, integ, dict(prov)

    plat = mm.Platform.getPlatformByName(platform_name)
    props = {"Precision": precision} if platform_name in ("CUDA", "OpenCL") else {}
    ctx = mm.Context(system, integ, plat, props)
    prov: dict[str, Any] = {
        "platform_name": ctx.getPlatform().getName(),
        "requested_precision": precision,
    }
    return ctx, integ, prov


def _extract_group_state(ctx: Any, groups: set[int] | None = None) -> tuple[float, np.ndarray]:
    from openmm import unit as _omm_unit

    unit = cast("Any", _omm_unit)
    st = (
        ctx.getState(getEnergy=True, getForces=True)
        if groups is None
        else ctx.getState(getEnergy=True, getForces=True, groups=groups)
    )
    energy = float(st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
    forces = np.asarray(
        st.getForces(asNumpy=True).value_in_unit(unit.kilocalories_per_mole / unit.angstrom),
        dtype=np.float64,
    )
    return energy, forces


def _zero_non_14_exceptions(nb_force: Any) -> None:
    """Set 1-4/exception Coulomb and LJ interaction strengths to zero while retaining exclusions."""
    for idx in range(nb_force.getNumExceptions()):
        p1, p2, _q_prod, sigma_ex, _eps_ex = nb_force.getExceptionParameters(idx)
        nb_force.setExceptionParameters(idx, p1, p2, 0.0, sigma_ex, 0.0)


def _eval_single_nonbonded_auxiliary_system(
    base_xml: str,
    pos_nm: Any,
    *,
    mode: Literal["lj", "coulomb"],
    platform_name: str,
    precision: str,
    open_context_fn: Callable[[Any, Any], tuple[Any, dict[str, Any]]] | None,
) -> tuple[float, np.ndarray, float | None]:
    import openmm as mm

    sys_aux = mm.XmlSerializer.deserialize(base_xml)
    for idx in range(sys_aux.getNumForces() - 1, -1, -1):
        if not isinstance(sys_aux.getForce(idx), mm.NonbondedForce):
            sys_aux.removeForce(idx)

    has_recip = False
    for idx in range(sys_aux.getNumForces()):
        nb = sys_aux.getForce(idx)
        if not isinstance(nb, mm.NonbondedForce):
            continue
        nb.setForceGroup(5)
        nb.setUseDispersionCorrection(False)
        if nb.getNonbondedMethod() in (mm.NonbondedForce.PME, mm.NonbondedForce.Ewald):
            nb.setReciprocalSpaceForceGroup(6)
            has_recip = True
        for p_idx in range(nb.getNumParticles()):
            charge, sigma, epsilon = nb.getParticleParameters(p_idx)
            if mode == "lj":
                nb.setParticleParameters(p_idx, 0.0, sigma, epsilon)
            else:
                nb.setParticleParameters(p_idx, charge, sigma, 0.0)
        _zero_non_14_exceptions(nb)

    ctx, integ, _ = _create_openmm_context(
        sys_aux,
        platform_name=platform_name,
        precision=precision,
        open_context_fn=open_context_fn,
    )
    try:
        ctx.setPositions(pos_nm)
        e_dir, f_dir = _extract_group_state(ctx, {5})
        e_rec = None
        if has_recip:
            e_rec, _ = _extract_group_state(ctx, {6})
        return e_dir, f_dir, e_rec
    finally:
        del ctx, integ


def decompose_openmm_system_forces(
    omm_system: Any,
    positions_angstrom: Any,
    *,
    platform_name: str = "Reference",
    precision: str = "double",
    open_context_fn: Callable[[Any, Any], tuple[Any, dict[str, Any]]] | None = None,
) -> OpenMMDecomposedForces:
    """Decompose OpenMM forces via 2 auxiliary contexts into bonded, LJ, direct/recip Coulomb, and 1-4."""
    import openmm as mm
    from openmm import unit as _omm_unit

    unit = cast("Any", _omm_unit)
    pos_arr = np.asarray(positions_angstrom, dtype=np.float64)
    if pos_arr.ndim != 2 or pos_arr.shape[1] != 3:
        raise ValueError(f"positions_angstrom must have shape (N, 3), got {pos_arr.shape}")
    pos_nm = (pos_arr * 0.1) * unit.nanometer

    base_xml = mm.XmlSerializer.serialize(omm_system)
    sys0 = mm.XmlSerializer.deserialize(base_xml)
    has_bonded = False
    has_nb = False
    has_recip = False
    has_other = False
    for idx in range(sys0.getNumForces()):
        force = sys0.getForce(idx)
        if isinstance(
            force,
            (
                mm.HarmonicBondForce,
                mm.HarmonicAngleForce,
                mm.PeriodicTorsionForce,
                mm.CMAPTorsionForce,
                mm.CustomBondForce,
                mm.CustomAngleForce,
                mm.CustomTorsionForce,
            ),
        ):
            grp = (
                0
                if isinstance(force, mm.HarmonicBondForce)
                else (
                    1
                    if isinstance(force, mm.HarmonicAngleForce)
                    else (
                        2
                        if isinstance(force, mm.PeriodicTorsionForce)
                        else (3 if isinstance(force, mm.CMAPTorsionForce) else 4)
                    )
                )
            )
            force.setForceGroup(grp)
            has_bonded = True
        elif isinstance(force, mm.NonbondedForce):
            force.setForceGroup(5)
            force.setUseDispersionCorrection(False)
            if force.getNonbondedMethod() in (mm.NonbondedForce.PME, mm.NonbondedForce.Ewald):
                force.setReciprocalSpaceForceGroup(6)
                has_recip = True
            has_nb = True
        else:
            force.setForceGroup(7)
            has_other = True

    ctx0, integ0, prov = _create_openmm_context(
        sys0,
        platform_name=platform_name,
        precision=precision,
        open_context_fn=open_context_fn,
    )
    try:
        ctx0.setPositions(pos_nm)
        e_total, f_total = _extract_group_state(ctx0)
        zeros = np.zeros_like(f_total)
        e_bonded, f_bonded = _extract_group_state(ctx0, {0, 1, 2, 3, 4}) if has_bonded else (0.0, zeros)
        e_nb_dir, f_nb_dir = _extract_group_state(ctx0, {5}) if has_nb else (0.0, zeros)
        e_recip, f_recip = _extract_group_state(ctx0, {6}) if has_recip else (0.0, zeros)
        e_other, f_other = _extract_group_state(ctx0, {7}) if has_other else (0.0, zeros)
    finally:
        del ctx0, integ0

    if has_nb:
        e_lj, f_lj, _ = _eval_single_nonbonded_auxiliary_system(
            base_xml,
            pos_nm,
            mode="lj",
            platform_name=platform_name,
            precision=precision,
            open_context_fn=open_context_fn,
        )
        e_coul_dir, f_coul_dir, _ = _eval_single_nonbonded_auxiliary_system(
            base_xml,
            pos_nm,
            mode="coulomb",
            platform_name=platform_name,
            precision=precision,
            open_context_fn=open_context_fn,
        )
        f_exc14 = f_nb_dir - f_lj - f_coul_dir
        e_exc14 = e_nb_dir - e_lj - e_coul_dir
    else:
        e_lj = 0.0
        e_coul_dir = 0.0
        e_exc14 = 0.0
        f_lj = np.zeros_like(f_total)
        f_coul_dir = np.zeros_like(f_total)
        f_exc14 = np.zeros_like(f_total)

    prov["dispersion_correction_excluded"] = True
    return OpenMMDecomposedForces(
        total=f_total,
        bonded=f_bonded,
        lj=f_lj,
        coulomb_direct=f_coul_dir,
        coulomb_recip=f_recip,
        exceptions_14=f_exc14,
        other=f_other,
        energies_kcal_mol={
            "total": float(e_total),
            "bonded": float(e_bonded),
            "lj": float(e_lj),
            "coulomb_direct": float(e_coul_dir),
            "coulomb_recip": float(e_recip),
            "exceptions_14": float(e_exc14),
            "other": float(e_other),
        },
        provenance=prov,
    )


@dataclass(frozen=True, slots=True)
class TierABounds:
    """Stratified Tier A0/A1 parity and margin-burn bounds for one operating point."""

    tier: Literal["A0", "A1"]
    operating_point: str
    max_force_rel_l2: float
    max_solute_rel_rms_err: float
    max_solute_max_abs_err: float
    max_term_rel_rms_err: Mapping[str, float]
    max_margin_burn: float = 1.0
    target_margin_burn: float = 0.85
    max_margin_burn_increase: float = 0.05


_TIER_A0_TERM_LIMITS: dict[str, float] = dict.fromkeys(TIER_A_TERM_NAMES, 5e-4)


def _tier_a1_term_limits(coulomb_limit: float) -> dict[str, float]:
    return {
        "bonded": 5e-4,
        "lj": 5e-4,
        "coulomb_direct": coulomb_limit,
        "coulomb_recip": coulomb_limit,
        "exceptions_14": 5e-4,
    }


TIER_A_OPERATING_POINTS: dict[str, TierABounds] = {
    "9a_ewald_60": TierABounds(
        tier="A0",
        operating_point="9a_ewald_60",
        max_force_rel_l2=5e-4,
        max_solute_rel_rms_err=5e-4,
        max_solute_max_abs_err=0.15,
        max_term_rel_rms_err=dict(_TIER_A0_TERM_LIMITS),
    ),
    "9a_spme_ord4": TierABounds(
        tier="A0",
        operating_point="9a_spme_ord4",
        max_force_rel_l2=5e-4,
        max_solute_rel_rms_err=5e-4,
        max_solute_max_abs_err=0.15,
        max_term_rel_rms_err=dict(_TIER_A0_TERM_LIMITS),
    ),
    "7a_ord4_64": TierABounds(
        tier="A1",
        operating_point="7a_ord4_64",
        max_force_rel_l2=7.5e-4,
        max_solute_rel_rms_err=1.0e-3,
        max_solute_max_abs_err=0.30,
        max_term_rel_rms_err=_tier_a1_term_limits(1.0e-3),
    ),
    "9a_ord3_60": TierABounds(
        tier="A1",
        operating_point="9a_ord3_60",
        max_force_rel_l2=1.0e-3,
        max_solute_rel_rms_err=1.0e-3,
        max_solute_max_abs_err=0.30,
        max_term_rel_rms_err=_tier_a1_term_limits(1.2e-3),
    ),
    "7a_ord3_64": TierABounds(
        tier="A1",
        operating_point="7a_ord3_64",
        max_force_rel_l2=2.0e-3,
        max_solute_rel_rms_err=2.0e-3,
        max_solute_max_abs_err=0.30,
        max_term_rel_rms_err=_tier_a1_term_limits(2.5e-3),
    ),
    "7a_ord3_54": TierABounds(
        tier="A1",
        operating_point="7a_ord3_54",
        max_force_rel_l2=3.0e-3,
        max_solute_rel_rms_err=3.0e-3,
        max_solute_max_abs_err=0.30,
        max_term_rel_rms_err=_tier_a1_term_limits(3.5e-3),
    ),
}


def get_tier_a_bounds(operating_point: str) -> TierABounds:
    """Return stratified Tier A0/A1 bounds for a named operating point."""
    key = operating_point.strip()
    if key not in TIER_A_OPERATING_POINTS:
        raise ValueError(
            f"Unknown Tier A operating_point={operating_point!r}; "
            f"expected one of {sorted(TIER_A_OPERATING_POINTS)}."
        )
    return TIER_A_OPERATING_POINTS[key]


def validate_tier_a_claim_eligibility(
    bounds: TierABounds,
    *,
    pme_order: int = 4,
    cutoff_elec: float | None = None,
    cutoff_lj: float = 9.0,
) -> None:
    """Reject claims asserting Tier A0 SPME parity from order-3 or reduced-cutoff configurations."""
    if bounds.tier != "A0":
        return
    if int(pme_order) != 4:
        raise ValueError(
            f"Tier A0 ({bounds.operating_point}) requires pme_order=4; "
            f"order-{pme_order} operating points belong to Tier A1."
        )
    if cutoff_elec is not None and float(cutoff_elec) < float(cutoff_lj) - 1e-9:
        raise ValueError(
            f"Tier A0 ({bounds.operating_point}) forbids reduced cutoff_elec={cutoff_elec} "
            f"< cutoff_lj={cutoff_lj}; claim under Tier A1 instead."
        )


@dataclass(frozen=True, slots=True)
class TierAGateResult:
    """Evaluation verdict and fractional margin burns for a Tier A parity check."""

    passed: bool
    tier: str
    operating_point: str
    metrics: dict[str, float]
    margin_burns: dict[str, float]
    max_margin_burn: float
    margin_burn_delta: float | None
    failures: tuple[str, ...]
    warnings: tuple[str, ...]


def evaluate_tier_a_gate(
    candidate_forces: Any,
    reference_forces: Any,
    *,
    bounds: TierABounds,
    solute_mask: Any | None = None,
    term_forces: Mapping[str, tuple[Any, Any]] | None = None,
    baseline_margin_burn: float | None = None,
) -> TierAGateResult:
    """Evaluate total, solute anti-dilution, per-term anti-cancellation, and margin-burn gates."""
    cand = np.asarray(candidate_forces, dtype=np.float64)
    ref = np.asarray(reference_forces, dtype=np.float64)
    sub = compute_subgroup_force_parity(
        cand,
        ref,
        solute_mask=solute_mask,
        term_forces=term_forces,
    )
    diff_norm = float(np.linalg.norm(cand - ref))
    ref_norm = float(np.linalg.norm(ref))
    force_rel_l2 = (
        diff_norm / ref_norm
        if ref_norm > 0.0
        else (0.0 if diff_norm == 0.0 else float("inf"))
    )

    metrics: dict[str, float] = {"force_rel_l2": force_rel_l2, **sub}
    margin_burns: dict[str, float] = {
        "force_rel_l2": max(0.0, force_rel_l2) / bounds.max_force_rel_l2,
    }
    failures: list[str] = []
    warnings: list[str] = []

    if solute_mask is not None and "force_solute_rel_rms_err" in sub:
        margin_burns["force_solute_rel_rms_err"] = (
            max(0.0, sub["force_solute_rel_rms_err"]) / bounds.max_solute_rel_rms_err
        )
        margin_burns["force_solute_max_abs_err"] = (
            max(0.0, sub["force_solute_max_abs_err"]) / bounds.max_solute_max_abs_err
        )

    for term_name, limit in bounds.max_term_rel_rms_err.items():
        key = f"force_term_{term_name}_rel_rms_err"
        if key in sub:
            margin_burns[key] = max(0.0, sub[key]) / limit

    for name, val in metrics.items():
        if not math.isfinite(val):
            failures.append(f"{name} is non-finite ({val!r})")
    for name, burn in margin_burns.items():
        if not math.isfinite(burn):
            failures.append(f"{name} margin burn is non-finite ({burn!r})")
        elif burn > 1.0:
            failures.append(f"{name} exceeded limit (burn={burn:.4f} > 1.0, obs={metrics[name]:.6g})")

    max_margin_burn = max(margin_burns.values(), default=0.0)
    if not math.isfinite(max_margin_burn) or max_margin_burn > bounds.max_margin_burn:
        failures.append(
            f"max_margin_burn {max_margin_burn:.4f} exceeds cap {bounds.max_margin_burn:.4f}"
        )
    elif max_margin_burn > bounds.target_margin_burn:
        warnings.append(
            f"max_margin_burn {max_margin_burn:.4f} exceeds target {bounds.target_margin_burn:.4f}"
        )

    margin_burn_delta: float | None = None
    if baseline_margin_burn is not None:
        margin_burn_delta = max_margin_burn - float(baseline_margin_burn)
        if (
            not math.isfinite(margin_burn_delta)
            or margin_burn_delta > bounds.max_margin_burn_increase
        ):
            failures.append(
                f"margin_burn_delta {margin_burn_delta:+.4f} exceeds ratchet +{bounds.max_margin_burn_increase:.4f}"
            )

    return TierAGateResult(
        passed=not failures,
        tier=bounds.tier,
        operating_point=bounds.operating_point,
        metrics=metrics,
        margin_burns=margin_burns,
        max_margin_burn=float(max_margin_burn),
        margin_burn_delta=margin_burn_delta,
        failures=tuple(failures),
        warnings=tuple(warnings),
    )


def check_solute_solvent_equipartition(
    t_solute_k: float,
    t_solvent_k: float,
    *,
    max_delta_k: float = 1.5,
) -> tuple[bool, float]:
    """Verify NVT solute-vs-solvent kinetic temperature equipartition (control ``C-5``)."""
    ts = float(t_solute_k)
    tw = float(t_solvent_k)
    if not (math.isfinite(ts) and math.isfinite(tw)):
        return False, float("inf")
    delta = abs(ts - tw)
    return delta <= float(max_delta_k), float(delta)


def check_reciprocal_virial_scaling(
    g_scaled_exact: Any,
    g_scaled_candidate: Any,
    *,
    max_rel_err: float = 1e-4,
) -> tuple[bool, float]:
    """Verify NPT reciprocal Green's function box scaling matches exact rescaling (control ``C-6``)."""
    ref = np.asarray(g_scaled_exact, dtype=np.float64)
    cand = np.asarray(g_scaled_candidate, dtype=np.float64)
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        return False, float("inf")
    ref_norm = float(np.linalg.norm(ref))
    diff_norm = float(np.linalg.norm(cand - ref))
    rel_err = diff_norm / ref_norm if ref_norm > 0.0 else (0.0 if diff_norm == 0.0 else float("inf"))
    return rel_err <= float(max_rel_err), float(rel_err)


__all__ = [
    "TIER_A_OPERATING_POINTS",
    "TIER_A_TERM_NAMES",
    "OpenMMDecomposedForces",
    "TierABounds",
    "TierAGateResult",
    "check_reciprocal_virial_scaling",
    "check_solute_solvent_equipartition",
    "decompose_openmm_system_forces",
    "evaluate_tier_a_gate",
    "get_tier_a_bounds",
    "validate_tier_a_claim_eligibility",
]
