"""Restraint anchors are stored float64 outside single precision (decision D-17).

Two conversion routes exist: a per-particle ``k`` is pattern-matched into ``PositionRestraints``; a
global ``k`` (or a flat-bottom form) is compiled by Lepton into ``CompiledCustomExternalForce``.
"""

from __future__ import annotations

import numpy as np
import openmm
import pytest

from prolix.openmm import ProlixOpenMMConfig
from prolix.openmm.converter import from_openmm_system

# Not representable in float32: the nm value and the Angstrom value both round.
ANCHOR_NM = (1.234567891, 2.345678912, 0.456789123)


def _system(global_k: bool) -> openmm.System:
    system = openmm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)
    force = openmm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    if global_k:
        force.addGlobalParameter("k", 4184.0)
    else:
        force.addPerParticleParameter("k")
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    force.addParticle(0, list(ANCHOR_NM) if global_k else [4184.0, *ANCHOR_NM])
    system.addForce(force)
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(4.0, 0, 0), openmm.Vec3(0, 4.0, 0), openmm.Vec3(0, 0, 4.0)
    )
    return system


@pytest.mark.parametrize(("precision", "dtype"), [("mixed", np.float64), ("single", np.float32)])
def test_matched_position_restraint_anchor_dtype(precision: str, dtype: type) -> None:
    conv = from_openmm_system(_system(global_k=False), config=ProlixOpenMMConfig(precision=precision))
    assert len(conv.position_restraints) == 1
    pr = conv.position_restraints[0]
    for anchor, nm in zip((pr.x0, pr.y0, pr.z0), ANCHOR_NM, strict=True):
        assert anchor.dtype == dtype
        assert np.asarray(anchor)[0] == dtype(nm * 10.0)


@pytest.mark.parametrize(("precision", "dtype"), [("mixed", np.float64), ("single", np.float32)])
def test_lepton_external_force_anchor_dtype(precision: str, dtype: type) -> None:
    conv = from_openmm_system(_system(global_k=True), config=ProlixOpenMMConfig(precision=precision))
    assert len(conv.position_restraints) == 0
    assert len(conv.custom_forces) == 1
    params = conv.custom_forces[0].per_particle_params
    for name, nm in zip(("x0", "y0", "z0"), ANCHOR_NM, strict=True):
        assert params[name].dtype == dtype
        assert np.asarray(params[name])[0] == dtype(nm)
